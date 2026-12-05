# -*- coding: utf-8 -*-
"""mHC 性能基准: tilelang mHC Pre/Post vs ops-transformer experimental/mhc.

对标算子 (ops-transformer experimental/mhc, 需编译安装 vendor):
    - mhc_pre_ext:   x [B*N,S,D] + h_pre [N] -> [B,S,D]  (N 归 1 加权求和)
    - mhc_post_ext:  x [B,S,D] + h_post [N] -> [B*N,S,D] (1 广播到 N, 带 scale)
    - mhc_res_ext:   x [B*N,S,D] + h_res [N,N] -> [B*N,S,D] (N×N 混合)

对标口径:
    tilelang mHC Pre 一次 launch 完成 [投影/RMS 统计/加权层输入/系数计算],
    ops 侧用 mhc_pre 的"加权求和"子操作对标 layer_input 的加权(最小可比单元);
    tilelang mHC Post 用 comb^T@residual + post*x 混合, ops 侧用 mhc_res 的
    N×N 矩阵混合对标(将 comb 展平为 h_res 的 N=4 特例)。

    由于两侧数学不完全同构, 性能对比以"同 shape 等效计算量的耗时"为口径:
    Pre:  tilelang 完整 Pre vs ops [mhc_pre(N=4) × N 次逐层](展开 4 路),
          以 tilelang Pre 的 N×H 元素量 vs ops mhc_pre 的 N/4×H 元素量折算;
    Post: tilelang 完整 Post vs ops [mhc_res(4,4) + mhc_post 广播],
          同 batch/hidden 的 4×H 元素量。

依赖: 服务器需按 ops-transformer experimental/mhc README 编译安装
      mhc_pre_ext / mhc_post_ext / mhc_res_ext 三个扩展
      (cd experimental/mhc/mhc_pre && cmake .. && make && python setup.py build_ext --inplace)

用法:
    pytest mhc/test_mhc_baseline.py -v -s
    PERF_ROUNDS=3 PERF_ASSERT_FASTER=1 pytest mhc/test_mhc_baseline.py -v -s
    MHC_BASELINE=0 强制跳过
"""

import math
import os
import statistics
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import pytest

try:
    import torch
    import tilelang  # noqa: F401
    from mhc_pre import _select_kernel, bind_mhc_pre, mhc_pre
    from mhc_post import mhc_post
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

from test_mhc import (
    PERF_WARMUP,
    PERF_REPEAT,
    MHC_PRE_CASES,
    MHC_POST_CASES,
    _pre_case_id,
    _post_case_id,
    _pre_inputs,
    _post_inputs,
    validate_pre_case,
    validate_post_case,
)

OPS_WARMUP = 30    # tilelang 侧同口径
OPS_REPEAT = 500   # tilelang 侧同口径
NUM_STREAMS = 4    # mHC 固定 4 流

# 基准 shape: 取主测试 perf 用例(单 shape 独立用例)
BASELINE_PRE_CASES = [c for c in MHC_PRE_CASES if c.get("perf")]
BASELINE_POST_CASES = [c for c in MHC_POST_CASES if c.get("perf")]


def _load_ops_mhc():
    """加载 ops 侧 mhc 扩展 (mhc_pre_ext / mhc_post_ext / mhc_res_ext)."""
    ops = {}
    for name in ("mhc_pre_ext", "mhc_post_ext", "mhc_res_ext"):
        try:
            ops[name] = __import__(name)
        except ImportError:
            continue
    if not ops:
        raise ImportError(
            "未找到 mhc_pre_ext / mhc_post_ext / mhc_res_ext 中的任何一个; "
            "请按 ops-transformer experimental/mhc README 编译安装 "
            "(cd experimental/mhc/<op> && cmake .. && make && "
            "python setup.py build_ext --inplace)"
        )
    return ops


def _bench_us(fn):
    from tilelang.profiler import do_bench

    backend = os.environ.get("MHC_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, backend=backend, _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _rounds_us(fn):
    """PERF_ROUNDS 全局变量控制多轮 do_bench 取中位数 (默认 1 轮 = fork 口径)."""
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for r in range(rounds):
        us = _bench_us(fn)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {r + 1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


def _npu_healthy(device):
    try:
        torch.zeros(8, device=device).add_(1)
        torch.npu.synchronize()
        return True
    except Exception:
        return False


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


# ---------------------------------------------------------------------------
# Pre 基准: tilelang 完整 Pre vs ops mhc_pre (N 归 1 加权)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", BASELINE_PRE_CASES, ids=[_pre_case_id(c) for c in BASELINE_PRE_CASES])
def test_mhc_pre_perf_vs_ops(cfg, npu_device):
    """mHC Pre 性能: tilelang 完整 Pre vs ops mhc_pre 加权求和.

    tilelang Pre: 一次 launch [投影/RMS/加权/系数计算], x [N,4,H] BF16;
    ops mhc_pre:  [B*N,S,D]+h_pre[N] -> [B,S,D] (einsum 'bnsd,n->bsd');
    对齐: S=1, D=H, N=4 -> tilelang x [N,1,H] 的 4 路 weighted sum ≈
          ops x [N,1,H] + h_pre[4] (一次调用).

    ratio = ops_us / tilelang_us, > 1 表示 tilelang 更快.
    """
    if os.environ.get("MHC_BASELINE", "1") == "0":
        pytest.skip("MHC_BASELINE=0")
    try:
        ops = _load_ops_mhc()
    except ImportError as exc:
        pytest.skip(f"ops 侧依赖缺失: {exc}")
    if "mhc_pre_ext" not in ops:
        pytest.skip("mhc_pre_ext 未安装")

    validate_pre_case(cfg)
    n, hidden = cfg["n"], cfg["hidden"]
    tag = _pre_case_id(cfg)
    if not _npu_healthy(npu_device):
        pytest.skip("NPU 设备处于错误状态")

    print(f"\n[baseline] {tag}: N={n}, H={hidden}, tilelang Pre vs ops mhc_pre(N=4,S=1,D={hidden})")

    # tilelang 侧: 完整 Pre (bind 后计时)
    inputs = _pre_inputs(n, hidden, npu_device)
    run = bind_mhc_pre(*inputs)
    with torch.inference_mode():
        run()
    torch.npu.synchronize(npu_device)

    # ops 侧: mhc_pre 的最小可比单元 (N=4, S=1, D=hidden)
    g = torch.Generator().manual_seed(20260808)
    # x [N, 1, H] -> ops 侧 [B*N, S, D] with B=n/4... 不对: 直接用 [n, 1, H] 作为
    # [batch*n_streams, seq, dim], batch=n//4... 但 tilelang N 就是 batch 维.
    # 最小对齐: 把 tilelang 的 N 个 token 视为 ops 的 batch 维,
    # 每个 token 4 流(N=4) → x_ops [N*4, 1, H], h_pre [4]
    x_ops = torch.randn(n * NUM_STREAMS, 1, hidden, dtype=torch.bfloat16, generator=g).to(npu_device)
    h_pre = torch.randn(NUM_STREAMS, dtype=torch.float32, generator=g).to(npu_device)

    ops_pre_fn = lambda: ops["mhc_pre_ext"].forward(x_ops, h_pre)  # noqa: E731
    try:
        ops_pre_fn()
        torch.npu.synchronize(npu_device)
    except Exception as exc:
        pytest.skip(f"ops mhc_pre 运行失败: {exc}")

    tl_fn = lambda: run()  # noqa: E731

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tl_fn)
            ops_us = _bench_us(ops_pre_fn)
        else:
            ops_us = _bench_us(ops_pre_fn)
            tl_us = _bench_us(tl_fn)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops_ms = statistics.median(ops_times)
    ratio = ops_ms / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops faster"

    print(f"[perf][tilelang] {tag}: {tl:.3f} us")
    print(f"[perf][ops]      {tag}: {ops_ms:.3f} us (mhc_pre N=4,S=1,D={hidden})")
    print(f"[perf][compare]  {tag}: ops / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and ops_ms > 0
    if (os.environ.get("PERF_ASSERT_FASTER") or os.environ.get("MHC_ASSERT_FASTER", "0")) == "1":
        assert ratio > 1.0, f"tilelang mHC Pre 未优于 ops mhc_pre: ratio={ratio:.2f}x"


# ---------------------------------------------------------------------------
# Post 基准: tilelang 完整 Post vs ops mhc_res + mhc_post
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", BASELINE_POST_CASES, ids=[_post_case_id(c) for c in BASELINE_POST_CASES])
def test_mhc_post_perf_vs_ops(cfg, npu_device):
    """mHC Post 性能: tilelang 完整 Post vs ops mhc_res (N×N 混合).

    tilelang Post: comb^T @ residual + post * x → [B,4,H] BF16 (纯 Vector);
    ops mhc_res:   [B*N,S,D] + h_res[N,N] -> [B*N,S,D] (矩阵混合);
    对齐: S=1, D=H, N=4, h_res = comb^T 展平 → 同 batch/hidden 的 4×H 元素量.

    ratio = ops_us / tilelang_us, > 1 表示 tilelang 更快.
    """
    if os.environ.get("MHC_BASELINE", "1") == "0":
        pytest.skip("MHC_BASELINE=0")
    try:
        ops = _load_ops_mhc()
    except ImportError as exc:
        pytest.skip(f"ops 侧依赖缺失: {exc}")
    if "mhc_res_ext" not in ops:
        pytest.skip("mhc_res_ext 未安装")

    validate_post_case(cfg)
    batch, hidden = cfg["batch"], cfg["hidden"]
    tag = _post_case_id(cfg)
    if not _npu_healthy(npu_device):
        pytest.skip("NPU 设备处于错误状态")

    b = 1 if len(batch) == 1 else batch[0] * batch[1]
    print(f"\n[baseline] {tag}: B={b}, H={hidden}, tilelang Post vs ops mhc_res(N=4,S=1,D={hidden})")

    # tilelang 侧: 完整 Post
    inputs = _post_inputs(batch, hidden, npu_device)
    with torch.inference_mode():
        mhc_post(*inputs, num_vec_cores=cfg.get("cores", 56))
    torch.npu.synchronize(npu_device)

    tl_fn = lambda: mhc_post(*inputs, num_vec_cores=cfg.get("cores", 56))  # noqa: E731

    # ops 侧: mhc_res 的最小可比单元 (N=4, S=1, D=hidden)
    g = torch.Generator().manual_seed(20260808)
    x_ops = torch.randn(b * NUM_STREAMS, 1, hidden, dtype=torch.bfloat16, generator=g).to(npu_device)
    h_res = torch.randn(NUM_STREAMS, NUM_STREAMS, dtype=torch.float32, generator=g).to(npu_device)

    ops_res_fn = lambda: ops["mhc_res_ext"].forward(x_ops, h_res)  # noqa: E731
    try:
        ops_res_fn()
        torch.npu.synchronize(npu_device)
    except Exception as exc:
        pytest.skip(f"ops mhc_res 运行失败: {exc}")

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tl_fn)
            ops_us = _bench_us(ops_res_fn)
        else:
            ops_us = _bench_us(ops_res_fn)
            tl_us = _bench_us(tl_fn)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops_ms = statistics.median(ops_times)
    ratio = ops_ms / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops faster"

    print(f"[perf][tilelang] {tag}: {tl:.3f} us")
    print(f"[perf][ops]      {tag}: {ops_ms:.3f} us (mhc_res N=4,S=1,D={hidden})")
    print(f"[perf][compare]  {tag}: ops / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and ops_ms > 0
    if (os.environ.get("PERF_ASSERT_FASTER") or os.environ.get("MHC_ASSERT_FASTER", "0")) == "1":
        assert ratio > 1.0, f"tilelang mHC Post 未优于 ops mhc_res: ratio={ratio:.2f}x"
