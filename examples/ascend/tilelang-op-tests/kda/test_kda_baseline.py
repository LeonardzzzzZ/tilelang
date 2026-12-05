# -*- coding: utf-8 -*-
"""KDA 性能基准: tilelang KDAChunkPrefill vs ops-transformer chunk_kda_fwd.

对标算子: cann_ops_transformer (或 cann_ops_transformer_custom).ops.chunk_kda_fwd
调用方式参照上游 bench_kda_ascendc_vs_tilelang.py (shakespearjia fork)。

依赖: 服务器需安装 cann_ops_transformer (或 cann_ops_transformer_custom) 包。

对标口径:
    双侧接收相同的 packed [1, T, H, K] 输入和 cu_seqlens;
    do_bench(msprof, 2 预热 / 5 重复, 上游 bench 脚本口径);
    ratio = ascend_ms / tilelang_ms, > 1 表示 tilelang 更快。

用法:
    pytest kda/test_kda_baseline.py -v -s
    PERF_ROUNDS=3 pytest kda/test_kda_baseline.py -v -s   # 全局多轮 (优先于 KDA_GBSA_ROUNDS)
    PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest kda/test_kda_baseline.py -v -s   # 全局验收
    KDA_GBSA_ROUNDS=3 KDA_GBSA_ASSERT_FASTER=1 pytest kda/test_kda_baseline.py -v -s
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
    from kda_prefill import (
        ATTN_SCALE,
        BLOCK_T,
        DIM_K,
        DT_LOWER_BOUND,
        KDAChunkPrefill,
    )
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

from test_kda import (
    KDA_CASES,
    PERF_WARMUP,
    PERF_REPEAT,
    NUM_SEQS_SET,
    _case_id,
    _randn_inputs,
    _cu_seqlens_from_lengths,
    validate_case,
)

GBSA_WARMUP = 2   # 上游 bench 脚本口径 (ops 侧)
GBSA_REPEAT = 5
TL_WARMUP = 8     # 与主测试 test_kda.py perf 口径一致 (上游 run_prefill.py 8w/20r),
TL_REPEAT = 20    # 保证 baseline 的 [perf][tilelang] 与主测试 perf 数字一致

# 性能基准点 (用户 KDA 泛化规格): T ∈ [2^7, 2^16], H ∈ {96,48,24,12}, N ∈ {16,32,64,128},
# 显式选取覆盖 T 上下界 / H × N 网格 / varlen 路径的代表性子集 (对齐模式 seq 为 64 倍数)。
BASELINE_CASES = [
    # -- T 上下界 --
    dict(total=1024, num_seqs=16, heads=12),          # T=2^10, seq=64
    dict(total=65536, num_seqs=128, heads=96),        # T=2^16 上界, seq=512
    # -- H × N 网格代表点 (镜像 test_kda 泛化网格) --
    dict(total=2048, num_seqs=16, heads=48),
    dict(total=4096, num_seqs=16, heads=24),
    dict(total=4096, num_seqs=32, heads=48),
    dict(total=8192, num_seqs=32, heads=24),
    dict(total=8192, num_seqs=64, heads=96),
    dict(total=16384, num_seqs=64, heads=24),
    dict(total=16384, num_seqs=128, heads=48),
    dict(total=32768, num_seqs=128, heads=24),
    # -- varlen 非对齐路径 --
    dict(total=12288, num_seqs=32, heads=48, varlen=True),
]
BASELINE_IDS = [_case_id(c) for c in BASELINE_CASES]


def _load_chunk_kda_fwd():
    """加载 ops-transformer 的 chunk_kda_fwd (上游 _load_chunk_kda_fwd 同款)."""
    for name in ("cann_ops_transformer", "cann_ops_transformer_custom"):
        try:
            module = __import__(f"{name}.ops", fromlist=["chunk_kda_fwd"])
        except ModuleNotFoundError:
            continue
        fn = getattr(module, "chunk_kda_fwd", None)
        if fn is not None:
            return fn
    raise ImportError("chunk_kda_fwd 未找到 (需安装 cann_ops_transformer 或 cann_ops_transformer_custom)")


def _bench_us(fn, warmup, repeat, backend="msprof"):
    from tilelang.profiler import do_bench

    # msprof 返回 float, msprof_detail 返回 KernelProfile (dur_ns), 两种都兼容
    prof = do_bench(fn, _n_warmup=warmup, _n_repeat=repeat, backend=backend, device=torch.device("npu"), early_stop_baseline=None)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=BASELINE_IDS)
def test_kda_perf_vs_ascendc(cfg, npu_device):
    """KDA 性能: tilelang vs ops-transformer chunk_kda_fwd.

    双侧相同输入、相同 cu_seqlens; ratio > 1 表示 tilelang 更快。
    """
    if os.environ.get("KDA_GBSA_BASELINE", "1") == "0":
        pytest.skip("KDA_GBSA_BASELINE=0")
    try:
        chunk_kda_fwd = _load_chunk_kda_fwd()
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer: {exc}")

    validate_case(cfg)
    total, num_seqs, heads = cfg["total"], cfg["num_seqs"], cfg["heads"]
    seed = 20260808

    print(f"\n[baseline] {_case_id(cfg)}: T={total}, N={num_seqs}, H={heads}")

    inputs = _randn_inputs(npu_device, total, heads, seed)
    q, k, v, raw_g, beta, a_log, dt_bias = inputs
    if cfg.get("varlen"):
        from test_kda import _varlen_lengths
        lengths = _varlen_lengths(total, num_seqs)
    else:
        lengths = [total // num_seqs] * num_seqs
    cu, cu_host = _cu_seqlens_from_lengths(lengths, npu_device)

    op = KDAChunkPrefill(heads)

    def tilelang_fn():
        return op(q, k, v, raw_g, beta, a_log, dt_bias, cu_seqlens=cu)

    def ascendc_fn():
        return chunk_kda_fwd(
            q, k, v, raw_g, beta, float(ATTN_SCALE),
            A_log=a_log, dt_bias=dt_bias,
            cu_seqlens=cu, cu_seqlens_cpu=cu_host,
            layout="BSND", chunk_size=BLOCK_T,
            safe_gate=True, lower_bound=DT_LOWER_BOUND,
            use_gate_in_kernel=True, output_final_state=True,
        )

    tilelang_fn()
    ascendc_fn()
    torch.npu.synchronize()

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or os.environ.get("KDA_GBSA_ROUNDS") or "1"))
    tl_times, ac_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tilelang_fn, TL_WARMUP, TL_REPEAT)
            ac_us = _bench_us(ascendc_fn, GBSA_WARMUP, GBSA_REPEAT)
        else:
            ac_us = _bench_us(ascendc_fn, GBSA_WARMUP, GBSA_REPEAT)
            tl_us = _bench_us(tilelang_fn, TL_WARMUP, TL_REPEAT)
        tl_times.append(tl_us)
        ac_times.append(ac_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ascendc {ac_us:.3f} us | ratio {ac_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ac = statistics.median(ac_times)
    ratio = ac / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ascendc faster"

    print(f"[perf][tilelang] {_case_id(cfg)}: {tl:.3f} us")
    print(f"[perf][ascendc]  {_case_id(cfg)}: {ac:.3f} us")
    print(f"[perf][compare] {_case_id(cfg)}: ascendc / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and ac > 0
    if (os.environ.get("PERF_ASSERT_FASTER") or os.environ.get("KDA_GBSA_ASSERT_FASTER", "0")) == "1":
        assert ratio > 1.0, f"tilelang KDA 未优于 ascendc: ratio={ratio:.2f}x"
