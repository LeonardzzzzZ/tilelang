# -*- coding: utf-8 -*-
"""QSA 性能基准: tilelang QSA vs ops-transformer GBSA (generic_block_sparse_attention).

对标算子: cann_ops_transformer.ops.generic_block_sparse_attention
调用方式参照上游 compare_gbsa.py (voidLitchi fork)。

依赖: 服务器需安装 cann_ops_transformer 包。

对标口径:
    QSA 侧: 一次动态 kernel 调用 (compile_qsa dynamic_shape=True);
    GBSA 侧: metadata + generic_block_sparse_attention 完整调用链;
    do_bench(msprof, 10 预热 / 20 重复, 上游 compare_gbsa.py 口径);
    ratio = gbsa_us / qsa_us, > 1 表示 tilelang 更快。

用法:
    pytest qsa/test_qsa_baseline.py -v -s
    QSA_GBSA_ROUNDS=3 QSA_GBSA_ASSERT_FASTER=1 pytest qsa/test_qsa_baseline.py -v -s
"""

import math
import os
import random
import statistics
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import pytest

try:
    import torch
    from kernel import NUM_HEADS, NUM_KV_HEADS, HEAD_DIM, PHYSICAL_TOP_K
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

from test_qsa import (
    compile_qsa,
    make_inputs,
    fill_contract_corners,
    ref_sparse_gqa,
    split_indices,
    pad_q_heads,
    run_qsa,
    NUM_KV_HEADS as _NKV,
)

GBSA_WARMUP = 10
GBSA_REPEAT = 20

# (Q, KV) 请求: 上游 compare_gbsa.py CASES 的代表性子集
BASELINE_REQUESTS = [
    ("small", [(16, 2048)]),
    ("decode_32", [(1, 32768)] * 32),
    ("prefill_4k", [(4096, 32768)]),
    ("large_32k", [(32768, 262144)]),
]


def _bench_us(fn):
    from tilelang.profiler import do_bench

    return 1000 * float(do_bench(fn, backend="msprof", device=torch.device("npu"), _n_warmup=GBSA_WARMUP, _n_repeat=GBSA_REPEAT))


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


def _selections(requests, seed, total_kv):
    """从请求中生成 GBSA 所需的 block 索引和计数 (上游 compare_gbsa.selections 简化版)."""
    rng = random.Random(seed)
    total = sum(q for q, _ in requests)
    blocks = torch.full((total, 512), -1, dtype=torch.int32)
    counts = torch.empty(total, dtype=torch.int32)
    row = 0
    for q, kv in requests:
        for visible in range(kv - q + 1, kv + 1):
            n = visible // 4
            count = min(512, n)
            selected = torch.tensor(sorted(rng.sample(range(n), count)), dtype=torch.int32)
            blocks[row, :count] = selected
            counts[row] = count
            row += 1
    return blocks, counts


def _gbsa_call(ops, q, k, v, requests, blocks, counts):
    """构造 GBSA 完整调用 (metadata + attention)."""
    q_lens = [q for q, _ in requests]
    kv_lens = [kv for _, kv in requests]
    device = q.device
    common = dict(
        layout_q="TND",
        layout_kv="TND",
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=1,
        cu_seqlens_q=torch.tensor((0, *q_lens), device=device, dtype=torch.int64).cumsum(0),
        cu_seqlens_kv=torch.tensor((0, *kv_lens), device=device, dtype=torch.int64).cumsum(0),
    )
    lists = blocks.to(device).unsqueeze(0).expand(2, -1, -1).contiguous()
    sizes = counts.to(device).unsqueeze(0).expand(2, -1).contiguous()
    metadata = ops.generic_block_sparse_attention_metadata(
        lists, sizes, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM, [1, 4],
        max_seqlen_q=max(q_lens), max_seqlen_kv=max(kv_lens), **common,
    )

    def call():
        return ops.generic_block_sparse_attention(
            q, k, v, lists, sizes, [1, 4],
            metadata=metadata, softmax_scale=1 / 16, **common,
        )[0]
    return call


@pytest.mark.parametrize("label,requests", BASELINE_REQUESTS, ids=[r[0] for r in BASELINE_REQUESTS])
def test_qsa_perf_vs_gbsa(label, requests, npu_device):
    """QSA 性能: tilelang vs ops-transformer GBSA.

    ratio = gbsa_us / qsa_us, > 1 表示 tilelang 更快。
    """
    if os.environ.get("QSA_GBSA_BASELINE", "1") == "0":
        pytest.skip("QSA_GBSA_BASELINE=0")
    try:
        import cann_ops_transformer
        ops = cann_ops_transformer.ops
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer: {exc}")

    total_q = sum(q for q, _ in requests)
    total_kv = sum(kv for _, kv in requests)
    print(f"\n[baseline] qsa_{label}: Q={total_q}, KV={total_kv}, batch={len(requests)}")

    seed = 7
    torch.manual_seed(seed)
    blocks, counts = _selections(requests, seed, total_kv)

    # tilelang QSA side: 使用动态 kernel
    q = torch.randn(total_q, 24, 256, dtype=torch.bfloat16, device=npu_device)
    k = torch.randn(total_kv, 2, 256, dtype=torch.bfloat16, device=npu_device)
    v = torch.randn_like(k)
    kernel = compile_qsa(16, 2048, dynamic_shape=True, aic_count=28)
    blocks_dev = blocks.to(npu_device)
    counts_dev = counts.to(npu_device)

    def qsa_fn():
        return kernel(q, k, v, blocks_dev.clamp_min(0).contiguous(), (blocks_dev >= 0).to(torch.int32).contiguous())

    # GBSA side
    gbsa_fn = _gbsa_call(ops, q, k, v, requests, blocks, counts)

    qsa_fn()
    gbsa_fn()
    torch.npu.synchronize()

    rounds = max(1, int(os.environ.get("QSA_GBSA_ROUNDS", "1")))
    qsa_times, gbsa_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            qsa_us = _bench_us(qsa_fn)
            gbsa_us = _bench_us(gbsa_fn)
        else:
            gbsa_us = _bench_us(gbsa_fn)
            qsa_us = _bench_us(qsa_fn)
        qsa_times.append(qsa_us)
        gbsa_times.append(gbsa_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: qsa {qsa_us:.1f} us | gbsa {gbsa_us:.1f} us | ratio {gbsa_us/qsa_us:.2f}x")

    qsa_med = statistics.median(qsa_times)
    gbsa_med = statistics.median(gbsa_times)
    ratio = gbsa_med / qsa_med if qsa_med > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "gbsa faster"

    print(f"[perf][tilelang] qsa_{label}: {qsa_med:.1f} us ({qsa_med/1000:.3f} ms)")
    print(f"[perf][gbsa]     qsa_{label}: {gbsa_med:.1f} us ({gbsa_med/1000:.3f} ms)")
    print(f"[perf][compare] qsa_{label}: gbsa / qsa = {ratio:.2f}x ({verdict})")

    assert qsa_med > 0 and gbsa_med > 0
    if os.environ.get("QSA_GBSA_ASSERT_FASTER", "0") == "1":
        assert ratio > 1.0, f"tilelang QSA 未优于 GBSA: ratio={ratio:.2f}x"
