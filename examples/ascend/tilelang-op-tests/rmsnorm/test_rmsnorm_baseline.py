# -*- coding: utf-8 -*-
"""RMSNorm (fwd + bwd) 性能基准: tilelang vs CANN ACLNN (torch_npu 融合算子).

对标算子 (PR #46 提供的 CANN 对比方式):
    fwd: torch_npu.npu_rms_norm(x, gamma, epsilon) → (y, rstd)
    bwd: torch.ops.npu.npu_rms_norm_backward(dy, x, gamma, rstd) → (dx, dg)
    (Ascend CANN ACLNN 融合算子, 950PR 56 AIV 实测: PR #46 表格)

对标口径 (用户规格): BF16, dim ∈ [64, 8192] %64, batch ∈ [1, 1048576],
has_gamma=True, eps=1e-7 (kernel 一致)。

基准点 (PR #46 性能表核心点, 全部与主测试 perf 用例镜像):
    2/64/1024/16384/131072/1048576 × 1792, 1048576 × {64, 8192},
    65536 × 4096, 242144 × 1792 (gamma=True)

计时口径: 双侧 do_bench(msprof_detail, 10/50) 同口径; A/B 交替 +
PERF_ROUNDS 多轮中位数; bwd 共享同一份 forward RSTD (PR #46 方式)。

精度交叉校验: TileLang vs CANN (双侧同 seed 同输入); DG 如有分歧,
    用分块 CPU FP64 参考 (gamma_grad_ref) 逐侧仲裁 (PR #46 方式)。

用法:
    pytest rmsnorm/test_rmsnorm_baseline.py -v -s
    PERF_ROUNDS=3 pytest rmsnorm/test_rmsnorm_baseline.py -v -s
    PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest rmsnorm/test_rmsnorm_baseline.py -v -s
    RMSNORM_ATB_BASELINE=0 强制跳过
"""

import os
import statistics
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import pytest

try:
    import torch
    import torch_npu  # noqa: F401
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

from test_rmsnorm import (
    _aiv_cores,
    _case_id,
    make_inputs,
)
from reference import gamma_grad_ref

EPSILON = 1e-7
TL_WARMUP = 10
TL_REPEAT = 50
OPS_WARMUP = 10
OPS_REPEAT = 50

BASELINE_CASES = [
    dict(rows=2, dim=1792),
    dict(rows=64, dim=1792),
    dict(rows=1024, dim=1792),
    dict(rows=16384, dim=1792),
    dict(rows=131072, dim=1792),
    dict(rows=1048576, dim=1792),
    dict(rows=1048576, dim=64),
    dict(rows=1048576, dim=8192),
    dict(rows=65536, dim=4096),
    dict(rows=242144, dim=1792),
]


def _case_id_bl(cfg) -> str:
    return _case_id(cfg)


def _bench_us(fn, warmup, repeat):
    from tilelang.profiler import do_bench

    backend = os.environ.get("RMSNORM_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, _n_warmup=warmup, _n_repeat=repeat, backend=backend,
                    device=torch.device("npu"), early_stop_baseline=None)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


@pytest.fixture(scope="module")
def npu_device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=[_case_id_bl(c) for c in BASELINE_CASES])
def test_rmsnorm_fwd_perf_vs_cann(cfg, npu_device):
    """RMSNorm fwd: tilelang vs CANN ACLNN (torch_npu.npu_rms_norm)."""
    if os.environ.get("RMSNORM_ATB_BASELINE", "1") == "0":
        pytest.skip("RMSNORM_ATB_BASELINE=0")

    rows, dim = cfg["rows"], cfg["dim"]
    tag = _case_id_bl(cfg)
    cores = _aiv_cores()

    x, _, gamma, _ = make_inputs(rows, dim, True, npu_device, seed=20260808)

    print(f"\n[baseline] {tag} fwd: rows={rows}, dim={dim}, BF16, gamma=True")

    from rmsnorm_op import rms_norm_fwd
    tl_fn = lambda: rms_norm_fwd(x, dim, gamma, aiv_cores=cores)
    ops_fn = lambda: torch_npu.npu_rms_norm(x, gamma, EPSILON)

    # 精度交叉: TileLang vs CANN
    tl_y, tl_rstd = tl_fn()
    ops_y, ops_rstd = ops_fn()
    torch.npu.synchronize()
    torch.testing.assert_close(tl_y.cpu(), ops_y.cpu(), rtol=1e-2, atol=1e-2,
                               msg="TileLang Y vs CANN Y")
    torch.testing.assert_close(tl_rstd.cpu(), ops_rstd.reshape(rows).cpu(), rtol=1e-2, atol=1e-2,
                               msg="TileLang RSTD vs CANN RSTD")
    print(f"[correctness] {tag} fwd: TileLang vs CANN PASS")

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
            ops_us = _bench_us(ops_fn, OPS_WARMUP, OPS_REPEAT)
        else:
            ops_us = _bench_us(ops_fn, OPS_WARMUP, OPS_REPEAT)
            tl_us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | CANN {ops_us:.3f} us | "
                  f"ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    print(f"[perf][tilelang] {tag} fwd: {tl:.3f} us")
    print(f"[perf][ops]      {tag} fwd: {ops:.3f} us")
    print(f"[perf][compare]  {tag} fwd: CANN / tilelang = {ratio:.2f}x "
          f"({'tilelang faster' if ratio >= 1 else 'CANN faster'})")
    del x
    torch.npu.empty_cache()
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang RMSNorm fwd 未优于 CANN: ratio={ratio:.2f}x"


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=[_case_id_bl(c) for c in BASELINE_CASES])
def test_rmsnorm_bwd_perf_vs_cann(cfg, npu_device):
    """RMSNorm bwd: tilelang vs CANN ACLNN (torch.ops.npu.npu_rms_norm_backward).

    双侧共享同一份 forward RSTD (PR #46 方式); DG 用 FP64 参考仲裁。
    """
    if os.environ.get("RMSNORM_ATB_BASELINE", "1") == "0":
        pytest.skip("RMSNORM_ATB_BASELINE=0")

    rows, dim = cfg["rows"], cfg["dim"]
    tag = _case_id_bl(cfg)
    cores = _aiv_cores()

    x, dy, gamma, _ = make_inputs(rows, dim, True, npu_device, seed=20260808)

    # 共享 forward RSTD (PR #46: 双侧用同一份)
    _, rstd = torch_npu.npu_rms_norm(x, gamma, EPSILON)
    rstd = rstd.reshape(rows)
    torch.npu.synchronize()

    print(f"\n[baseline] {tag} bwd: rows={rows}, dim={dim}, BF16, gamma=True, shared RSTD")

    from rmsnorm_op import rms_norm_bwd
    tl_fn = lambda: rms_norm_bwd(dy, x, dim, gamma, rstd, aiv_cores=cores)
    ops_fn = lambda: torch.ops.npu.npu_rms_norm_backward(dy, x, gamma, rstd)

    # 精度交叉: TileLang vs CANN
    tl_dx, tl_dg = tl_fn()
    ops_dx, ops_dg = ops_fn()
    torch.npu.synchronize()

    # DX: 直接对比
    torch.testing.assert_close(tl_dx.cpu(), ops_dx.cpu(), rtol=1e-2, atol=1e-2,
                               msg="TileLang DX vs CANN DX")

    # DG: TileLang (PR46 FP32) vs CANN — 如分歧用 FP64 参考仲裁
    dg_tl = tl_dg.cpu().float()
    dg_cann = ops_dg.reshape(dim).cpu().float()
    if not torch.allclose(dg_tl, dg_cann, rtol=1e-2, atol=1e-2):
        print(f"[correctness] {tag} bwd DG: TileLang vs CANN 有分歧, 用 FP64 参考仲裁...")
        # 分块 FP64 参考 (gamma_grad_ref 用 NPU rstd)
        dg_ref = gamma_grad_ref(dy, x, rstd.cpu(), chunk_rows=1024)
        for name, dg_val in (("TileLang", dg_tl), ("CANN", dg_cann)):
            diff = (dg_val - dg_ref).abs().max().item()
            print(f"  {name} DG vs FP64 ref: max_abs={diff:.4e}")
            assert torch.allclose(dg_val, dg_ref, rtol=1e-2, atol=1e-2), \
                f"{name} DG vs FP64 ref: max_abs={diff:.4e}"
    else:
        torch.testing.assert_close(dg_tl, dg_cann, rtol=1e-2, atol=1e-2)
    print(f"[correctness] {tag} bwd: TileLang vs CANN PASS")

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
            ops_us = _bench_us(ops_fn, OPS_WARMUP, OPS_REPEAT)
        else:
            ops_us = _bench_us(ops_fn, OPS_WARMUP, OPS_REPEAT)
            tl_us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | CANN {ops_us:.3f} us | "
                  f"ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    print(f"[perf][tilelang] {tag} bwd: {tl:.3f} us")
    print(f"[perf][ops]      {tag} bwd: {ops:.3f} us")
    print(f"[perf][compare]  {tag} bwd: CANN / tilelang = {ratio:.2f}x "
          f"({'tilelang faster' if ratio >= 1 else 'CANN faster'})")
    del x, dy
    torch.npu.empty_cache()
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang RMSNorm bwd 未优于 CANN: ratio={ratio:.2f}x"
