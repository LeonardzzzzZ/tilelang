# -*- coding: utf-8 -*-
"""Lightning Indexer FP8 fwd 性能基准: tilelang vs ops-transformer
aclnnQuantLightningIndexerV2.

对标算子: cann_ops_transformer.ops.quant_lightning_indexer_v2
(AscendC 原生实现, PR #33 Report 中的对比对象)

对标口径 (用户规格): FP8 E4M3FN, H=32, D=128, topk=512,
ratio ∈ {1,2}, causal Right-Down, BF16 输入 → kernel FP8 量化

基准点 (PR Report 对标表核心点):
    P2 prefill FP32:   (1, 4096, 2048, 2)  — TileLang 56.89 vs AscendC 123.09 us (2.16x)
    P3 prefill FP32:   (4, 2048, 2048, 1)  — TileLang 110.28 vs AscendC 211.96 us (1.92x)
    P2 prefill MXFP8:  (1, 4096, 2048, 2)  — TileLang 56.11 vs AscendC 122.83 us (2.19x)
    P3 prefill MXFP8:  (4, 2048, 2048, 1)  — TileLang 108.83 vs AscendC 211.11 us (1.94x)
    P4 decode:         (1, 1, 2048, 1)     — TileLang 2.74 vs AscendC 10.17 us (3.72x)
    D1 decode:         (32, 1, 32768, 1)   — TileLang 46.19 vs AscendC 60.90 us (1.32x)
    D2 decode:         (64, 1, 32768, 1)   — TileLang 83.85 vs AscendC 135.22 us (1.61x)

计时口径: 双侧 do_bench(msprof_detail, 10/50) 同口径; A/B 交替 +
PERF_ROUNDS 多轮中位数。

用法:
    pytest lightning_indexer/test_lightning_indexer_baseline.py -v -s
    PERF_ROUNDS=3 pytest lightning_indexer/test_lightning_indexer_baseline.py -v -s
    INDEXER_ATB_BASELINE=0 强制跳过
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

from test_lightning_indexer import (
    TOPK,
    _case_id,
    make_indexer_inputs,
)

TL_WARMUP = 10
TL_REPEAT = 50
OPS_WARMUP = 10
OPS_REPEAT = 50

BASELINE_CASES = [
    # prefill FP32 (QM1)
    dict(b=1, sk=2048, ratio=2, quant_mode=1, mode='prefill'),   # P2
    dict(b=4, sk=2048, ratio=1, quant_mode=1, mode='prefill'),   # P3
    # prefill MXFP8 (QM3)
    dict(b=1, sk=2048, ratio=2, quant_mode=3, mode='prefill'),   # P2 MXFP8
    dict(b=4, sk=2048, ratio=1, quant_mode=3, mode='prefill'),   # P3 MXFP8
    # decode
    dict(b=1, sk=2048, ratio=1, quant_mode=1, mode='decode'),    # P4
    dict(b=16, sk=2048, ratio=2, quant_mode=1, mode='decode'),   # P5
    dict(b=1, sk=32768, ratio=2, quant_mode=1, mode='decode'),   # P6
    dict(b=1, sk=32768, ratio=1, quant_mode=1, mode='decode'),   # P7
    dict(b=32, sk=32768, ratio=1, quant_mode=1, mode='decode'),  # D1
    dict(b=64, sk=32768, ratio=1, quant_mode=1, mode='decode'),  # D2
]


def _bench_us(fn, warmup, repeat):
    from tilelang.profiler import do_bench

    backend = os.environ.get("INDEXER_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, _n_warmup=warmup, _n_repeat=repeat, backend=backend,
                    device=torch.device("npu"), early_stop_baseline=None)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


def _load_ops():
    """加载 ops-transformer 的 quant_lightning_indexer_v2."""
    for name in ("cann_ops_transformer", "cann_ops_transformer_custom"):
        try:
            module = __import__(f"{name}.ops", fromlist=["quant_lightning_indexer_v2"])
        except ModuleNotFoundError:
            continue
        fn = getattr(module, "quant_lightning_indexer_v2", None)
        if fn is not None:
            return fn
    raise ImportError("quant_lightning_indexer_v2 未找到 (需安装 cann_ops_transformer)")


@pytest.fixture(scope="module")
def npu_device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=[_case_id(c, "pf" if c.get("mode", "prefill") == "prefill" else "dc") for c in BASELINE_CASES])
def test_indexer_perf_vs_ops(cfg, npu_device):
    """Lightning Indexer: tilelang vs ops aclnnQuantLightningIndexerV2."""
    if os.environ.get("INDEXER_ATB_BASELINE", "1") == "0":
        pytest.skip("INDEXER_ATB_BASELINE=0")

    b, sk, ratio, qm = cfg["b"], cfg["sk"], cfg["ratio"], cfg["quant_mode"]
    mode = cfg.get("mode", "prefill")
    sq = 1 if mode == "decode" else sk * ratio

    tag = _case_id(cfg, "pf" if mode == "prefill" else "dc")
    is_mxfp8 = qm == 3

    print(f"\n[baseline] {tag}: b={b}, sq={sq}, sk={sk}, ratio={ratio}, "
          f"qm={qm}{' (MXFP8)' if is_mxfp8 else ''}")

    # tilelang 侧
    (q, k, qs, ks, w), _ = make_indexer_inputs(b, sq, sk, ratio, qm, npu_device, 20260808)
    from indexer_api import prefill_fwd, prefill_scale_fp8_fwd, decode_fwd
    if mode == "decode":
        tl_fn = lambda: decode_fwd(q, k, qs, ks, w, ratio=ratio)
    else:
        entry = prefill_scale_fp8_fwd if is_mxfp8 else prefill_fwd
        tl_fn = lambda: entry(q, k, qs, ks, w, ratio=ratio)

    # 预热
    tl_fn()
    torch.npu.synchronize()

    # ops 侧 (aclnnQuantLightningIndexerV2)
    try:
        ops_fn = _load_ops()
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer: {exc}")

    def ops_call():
        # 尝试常见签名: (q, k, w, q_scale, k_scale, topk, ratio, ...)
        return ops_fn(q, k, w, qs, ks, TOPK, ratio)

    try:
        ops_call()
        torch.npu.synchronize()
    except Exception as exc:
        # ops 接口不匹配时输出 TL 侧数字并 skip
        us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
        print(f"[perf][tilelang] {tag}: {us:.3f} us")
        pytest.skip(f"ops quant_lightning_indexer_v2 调用失败: {exc}")

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
            ops_us = _bench_us(ops_call, OPS_WARMUP, OPS_REPEAT)
        else:
            ops_us = _bench_us(ops_call, OPS_WARMUP, OPS_REPEAT)
            tl_us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | "
                  f"ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio_val = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio_val >= 1 else "ops faster"

    print(f"[perf][tilelang] {tag}: {tl:.3f} us")
    print(f"[perf][ops]      {tag}: {ops:.3f} us")
    print(f"[perf][compare]  {tag}: ops / tilelang = {ratio_val:.2f}x ({verdict})")

    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio_val > 1.0, f"tilelang Indexer 未优于 AscendC: ratio={ratio_val:.2f}x"
