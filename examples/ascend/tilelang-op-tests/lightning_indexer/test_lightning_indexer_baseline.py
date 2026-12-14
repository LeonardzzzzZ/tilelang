# -*- coding: utf-8 -*-
"""Lightning Indexer FP8 fwd 性能基准: tilelang vs CANN ACLNN
(aclnnQuantLightningIndexerV2, 原生 ACL 绑定, 对齐 dangyw18/Private-ascend).

对标方式: 直接加载 libopapi_transformer.so 的 aclnnQuantLightningIndexerV2
(ctypes 绑定, native_acl.py 逐字复制自 dangyw18/Private-ascend/indexer/).

对标口径 (用户规格): FP8 E4M3FN, H=32, D=128, topk=512, ratio ∈ {1,2},
causal Right-Down, BSND 布局, 双侧同 seed 同输入.

基准点 (PR Report 对标表核心点):
    P2 prefill FP32:   (1, 4096, 2048, 2)  — 2.16x vs AscendC
    P3 prefill FP32:   (4, 2048, 2048, 1)  — 1.92x
    P4 decode:         (1, 1, 2048, 1)     — 3.72x
    D1 decode:         (32, 1, 32768, 1)   — 1.32x
    D2 decode:         (64, 1, 32768, 1)   — 1.61x

用法:
    pytest lightning_indexer/test_lightning_indexer_baseline.py -v -s
    PERF_ROUNDS=3 pytest lightning_indexer/test_lightning_indexer_baseline.py -v -s
    INDEXER_ACL_LIB=/path/to/libopapi_transformer.so pytest ...  # 指定 so 路径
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
    HEAD_DIM,
    NUM_HEADS_Q,
    TOPK,
    _case_id,
    make_indexer_inputs,
)

TL_WARMUP = 10
TL_REPEAT = 50
OPS_WARMUP = 10
OPS_REPEAT = 50

BASELINE_CASES = [
    dict(b=1, sk=2048, ratio=2, quant_mode=1, mode="prefill"),   # P2
    dict(b=4, sk=2048, ratio=1, quant_mode=1, mode="prefill"),   # P3
    dict(b=1, sk=2048, ratio=1, quant_mode=1, mode="decode"),    # P4
    dict(b=16, sk=2048, ratio=2, quant_mode=1, mode="decode"),   # P5
    dict(b=1, sk=32768, ratio=2, quant_mode=1, mode="decode"),   # P6
    dict(b=1, sk=32768, ratio=1, quant_mode=1, mode="decode"),   # P7
    dict(b=32, sk=32768, ratio=1, quant_mode=1, mode="decode"),  # D1
    dict(b=64, sk=32768, ratio=1, quant_mode=1, mode="decode"),  # D2
]


def _bench_us(fn, warmup, repeat):
    from tilelang.profiler import do_bench

    backend = os.environ.get("INDEXER_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, _n_warmup=warmup, _n_repeat=repeat, backend=backend,
                    device=torch.device("npu"), early_stop_baseline=None)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


def _load_native_acl():
    """加载 native_acl 的 Baseline (直接 ACLNN 绑定)."""
    try:
        from native_acl import Baseline
        return Baseline
    except ImportError as exc:
        pytest.skip(f"native_acl 加载失败: {exc}")


@pytest.fixture(scope="module")
def npu_device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize(
    "cfg", BASELINE_CASES,
    ids=[_case_id(c, "pf" if c.get("mode") == "prefill" else "dc") for c in BASELINE_CASES],
)
def test_indexer_perf_vs_aclnn(cfg, npu_device):
    """Lightning Indexer: tilelang vs CANN aclnnQuantLightningIndexerV2 (native ACL)."""
    if os.environ.get("INDEXER_ATB_BASELINE", "1") == "0":
        pytest.skip("INDEXER_ATB_BASELINE=0")

    b, sk, ratio, qm = cfg["b"], cfg["sk"], cfg["ratio"], cfg["quant_mode"]
    mode = cfg.get("mode", "prefill")
    sq = 1 if mode == "decode" else sk * ratio
    tag = _case_id(cfg, "pf" if mode == "prefill" else "dc")

    print(f"\n[baseline] {tag}: b={b}, sq={sq}, sk={sk}, ratio={ratio}, mode={mode}")

    # --- 准备输入 (FP8 QM1) ---
    (q, k, qs, ks, w), _ = make_indexer_inputs(b, sq, sk, ratio, 1, npu_device, 20260808)

    # --- tilelang 侧 ---
    from indexer_api import decode_fwd, prefill_fwd

    if mode == "decode":
        tl_fn = lambda: decode_fwd(q, k, qs, ks, w, ratio=ratio)
    else:
        tl_fn = lambda: prefill_fwd(q, k, qs, ks, w, ratio=ratio)

    # --- CANN ACLNN 侧 (native_acl.py 直接绑定) ---
    Baseline = _load_native_acl()
    try:
        baseline = Baseline(
            q, k, qs, ks, w,
            rows=sq, keys=sk, topk=TOPK, ratio=ratio, batch=b,
        )
    except Exception as exc:
        # ACLNN 不可用时输出 TL 数字并 skip
        us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
        print(f"[perf][tilelang] {tag}: {us:.3f} us")
        pytest.skip(f"ACLNN Baseline 初始化失败: {exc}")

    def aclnn_fn():
        return baseline()

    # 预热
    tl_fn()
    aclnn_fn()
    torch.npu.synchronize()

    # A/B 交替多轮
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
            ops_us = _bench_us(aclnn_fn, OPS_WARMUP, OPS_REPEAT)
        else:
            ops_us = _bench_us(aclnn_fn, OPS_WARMUP, OPS_REPEAT)
            tl_us = _bench_us(tl_fn, TL_WARMUP, TL_REPEAT)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ACLNN {ops_us:.3f} us | "
                  f"ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio_val = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio_val >= 1 else "ACLNN faster"

    print(f"[perf][tilelang] {tag}: {tl:.3f} us")
    print(f"[perf][aclnn]     {tag}: {ops:.3f} us")
    print(f"[perf][compare]   {tag}: ACLNN / tilelang = {ratio_val:.2f}x ({verdict})")

    # 清理
    baseline.close()
    del q, k, qs, ks, w
    torch.npu.empty_cache()

    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio_val > 1.0, f"tilelang Indexer 未优于 ACLNN: ratio={ratio_val:.2f}x"
