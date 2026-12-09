# -*- coding: utf-8 -*-
"""RMSNorm (fwd + bwd) 性能基准: tilelang rms_norm_fwd/bwd vs
ascend-transformer-boost RMSNormForward / RMSNormGrad (CANN)。

对标算子: cann/ascend-transformer-boost src/kernels/kernels/norm/rmsnormforward
与 rmsnormbackward (CANN RMSNorm / RMSNormGrad; PR #40 的对比对象, 950PR
56 AIV 实测: fwd 1.0~1.46x / bwd 1.23~2.12x, msprof op kernel boundary)。

对标口径 (用户规格): BF16, dim ∈ [64, 8192] %64, batch ∈ [1, 1048576],
has_gamma 主口径 True, eps 与 kernel 一致 (1e-7)。

ops 侧 Python 接口适配 (探测式):
    ascend-transformer-boost 的 Python 入口未知 (PR 对比在 msprof op /
    C++ kernel 层)。本脚本按候选入口探测:
      1. torch_npu 融合算子 `torch_npu.npu_rms_norm(x, gamma, eps)` (fwd);
      2. `atb` / `ascend_transformer_boost` Python 包 (若安装);
      3. (bwd) 梯度算子候选较少, 探测失败时输出诊断并 skip。
    首次运行请把 "[ops][probe]" 段诊断发回, 即可完成精确适配
    (同 flashmla bwd baseline 的流程)。

计时口径: 双侧 do_bench(msprof_detail, 10/50) 同口径 (tilelang 侧与主测试
perf 一致, 数字可直接对齐); A/B 交替 + PERF_ROUNDS 多轮中位数。

基准点 (PR #40 性能表核心点, 全部与主测试 perf 用例镜像):
    2x1792 / 64x1792 / 1024x1792 / 16384x1792 / 131072x1792 / 1048576x1792
    / 1048576x64 / 1048576x8192 / 65536x4096 / 242144x1792 (gamma=True)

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
    import torch_npu  # noqa: F401  导入即注册 npu 设备
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

from test_rmsnorm import (
    _aiv_cores,
    _case_id,
    make_inputs,
)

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


def _load_ops_fwd():
    """探测对标前向入口: 返回可调用 fn(x, gamma) -> (y, rstd) 或 None."""
    import torch_npu as tnp

    candidates = []

    # 候选 1: torch_npu 融合算子 npu_rms_norm
    fn = getattr(tnp, "npu_rms_norm", None)
    if fn is not None:
        candidates.append(("torch_npu.npu_rms_norm", lambda x, gamma: fn(x, gamma, 1e-7)))

    # 候选 2/3: atb / ascend_transformer_boost Python 包
    for mod_name in ("atb", "ascend_transformer_boost"):
        try:
            mod = __import__(mod_name)
        except ImportError:
            continue
        print(f"[ops][probe] 发现 Python 包 {mod_name!r}: {mod.__file__}")
        for attr in ("rms_norm", "rmsnorm", "RmsNorm"):
            fn = getattr(mod, attr, None)
            if callable(fn):
                candidates.append((f"{mod_name}.{attr}", fn))

    if not candidates:
        print("[ops][probe] 未找到 torch_npu.npu_rms_norm / atb / ascend_transformer_boost")
        print("[ops][probe] 可用候选: " + ", ".join(
            a for a in dir(torch_npu) if "rms" in a.lower()))
        return None
    return candidates


def _load_ops_bwd():
    """探测对标反向入口 (候选较少): 返回 [(name, fn)] 或 None."""
    candidates = []
    for mod_name in ("atb", "ascend_transformer_boost"):
        try:
            mod = __import__(mod_name)
        except ImportError:
            continue
        for attr in ("rms_norm_grad", "rmsnorm_grad", "RmsNormGrad"):
            fn = getattr(mod, attr, None)
            if callable(fn):
                candidates.append((f"{mod_name}.{attr}", fn))
    return candidates or None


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
def test_rmsnorm_fwd_perf_vs_ops(cfg, npu_device):
    """RMSNorm 前向: tilelang vs CANN (ascend-transformer-boost RMSNormForward)."""
    if os.environ.get("RMSNORM_ATB_BASELINE", "1") == "0":
        pytest.skip("RMSNORM_ATB_BASELINE=0")

    rows, dim = cfg["rows"], cfg["dim"]
    tag = _case_id_bl(cfg)
    cores = _aiv_cores()

    x, _, gamma, _ = make_inputs(rows, dim, True, npu_device, seed=20260808)

    print(f"\n[baseline] {tag} fwd: rows={rows}, dim={dim}, BF16, gamma=True, "
          f"aiv_cores={cores}")

    from rmsnorm_op import rms_norm_fwd
    tl_fn = lambda: rms_norm_fwd(x, dim, gamma, aiv_cores=cores)
    tl_fn()
    torch.npu.synchronize()

    ops_candidates = _load_ops_fwd()
    ops_fn = None
    if ops_candidates:
        for name, cand in ops_candidates:
            try:
                cand(x, gamma)
                torch.npu.synchronize()
                ops_fn = cand
                print(f"[ops][probe] 使用入口: {name}")
                break
            except Exception as exc:
                print(f"[ops][probe] {name} 调用失败: {exc}")

    if ops_fn is None:
        us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
        print(f"[perf][tilelang] {tag} fwd: {us:.3f} us")
        pytest.skip("ops 前向入口未适配 (请回传 [ops][probe] 诊断)")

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
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | "
                  f"ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    print(f"[perf][tilelang] {tag} fwd: {tl:.3f} us")
    print(f"[perf][ops]      {tag} fwd: {ops:.3f} us")
    print(f"[perf][compare]  {tag} fwd: ops / tilelang = {ratio:.2f}x "
          f"({'tilelang faster' if ratio >= 1 else 'ops faster'})")
    del x
    torch.npu.empty_cache()
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang RMSNorm fwd 未优于 CANN: ratio={ratio:.2f}x"


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=[_case_id_bl(c) for c in BASELINE_CASES])
def test_rmsnorm_bwd_perf_vs_ops(cfg, npu_device):
    """RMSNorm 反向: tilelang vs CANN (ascend-transformer-boost RMSNormGrad)."""
    if os.environ.get("RMSNORM_ATB_BASELINE", "1") == "0":
        pytest.skip("RMSNORM_ATB_BASELINE=0")

    rows, dim = cfg["rows"], cfg["dim"]
    tag = _case_id_bl(cfg)
    cores = _aiv_cores()

    x, dy, gamma, _ = make_inputs(rows, dim, True, npu_device, seed=20260808)
    from rmsnorm_op import rms_norm_bwd, rms_norm_fwd
    _, rstd = rms_norm_fwd(x, dim, gamma, aiv_cores=cores)
    torch.npu.synchronize()

    print(f"\n[baseline] {tag} bwd: rows={rows}, dim={dim}, BF16, gamma=True, "
          f"aiv_cores={cores}")

    tl_fn = lambda: rms_norm_bwd(dy, x, dim, gamma, rstd, aiv_cores=cores)
    tl_fn()
    torch.npu.synchronize()

    ops_candidates = _load_ops_bwd()
    ops_fn = None
    if ops_candidates:
        for name, cand in ops_candidates:
            try:
                cand(dy, x, gamma, rstd)
                torch.npu.synchronize()
                ops_fn = cand
                print(f"[ops][probe] 使用入口: {name}")
                break
            except Exception as exc:
                print(f"[ops][probe] {name} 调用失败: {exc}")

    if ops_fn is None:
        print("[ops][probe] bwd 候选入口: atb.rms_norm_grad / ascend_transformer_boost.* 均未找到")
        us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
        print(f"[perf][tilelang] {tag} bwd: {us:.3f} us")
        pytest.skip("ops 反向入口未适配 (请回传 [ops][probe] 诊断)")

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
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | "
                  f"ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    print(f"[perf][tilelang] {tag} bwd: {tl:.3f} us")
    print(f"[perf][ops]      {tag} bwd: {ops:.3f} us")
    print(f"[perf][compare]  {tag} bwd: ops / tilelang = {ratio:.2f}x "
          f"({'tilelang faster' if ratio >= 1 else 'ops faster'})")
    del x, dy
    torch.npu.empty_cache()
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang RMSNorm bwd 未优于 CANN: ratio={ratio:.2f}x"
