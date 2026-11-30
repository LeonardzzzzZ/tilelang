# -*- coding: utf-8 -*-
"""MLA Prefill 性能基准: tilelang flash_mla_sparse_fwd vs ops-transformer sparse_flash_mla.

对标算子: cann_ops_transformer.ops.sparse_flash_mla
调用方式参照 ops-transformer attention/sparse_flash_mla/torch_extension 的 Python 接口。

依赖: 服务器需安装 cann_ops_transformer 包。

对标口径:
    tilelang 侧: flash_mla_sparse_fwd 一次调用;
    ops 侧: sparse_flash_mla 完整调用 (含 metadata);
    do_bench(msprof_detail, 30 预热 / 100 重复);
    ratio = ops_ms / tilelang_ms, > 1 表示 tilelang 更快。

注意: ops-transformer sparse_flash_mla 的 API 与 tilelang 侧契约差异较大
    (ori/cmp 双 KV cache、多布局参数), 本脚本使用 prefill 场景的对齐方式。
    若调用报参数错, 请贴报错, 按实际版本调整适配层。

用法:
    pytest mla/test_mla_baseline.py -v -s
    MLA_GBSA_ROUNDS=3 MLA_GBSA_ASSERT_FASTER=1 pytest mla/test_mla_baseline.py -v -s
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
    from example_prefill import (
        NUM_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        INDEX_TOPK,
        SM_SCALE,
        make_prefill_inputs,
        make_sink,
        reference_prefill,
        _check_prefill,
    )
    from prefill import flash_mla_sparse_fwd
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

OPS_WARMUP = 30
OPS_REPEAT = 100
TL_WARMUP = OPS_WARMUP
TL_REPEAT = OPS_REPEAT

# 基准 shape (prefill 场景)
BASELINE_CASES = [
    dict(seq_len=16, kv_len=1024, index_width=128, sink=False),
    dict(seq_len=32, kv_len=4096, index_width=512, sink=True),
    dict(seq_len=128, kv_len=8192, index_width=512, sink=True),
]
BASELINE_IDS = [f"mla_baseline_sq{c['seq_len']}_kv{c['kv_len']}_t{c['index_width']}" for c in BASELINE_CASES]


def _bench_ms(fn):
    from tilelang.profiler import do_bench

    backend = os.environ.get("MLA_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, backend=backend, _n_warmup=OPS_WARMUP, _n_repeat=OPS_REPEAT)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e6
    return float(prof)


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu", torch.npu.current_device())


def _make_ops_call(ops, q, kv, indices, sm_scale, *, heads=64, kv_heads=1, head_dim=512):
    """构造 ops-transformer sparse_flash_mla 调用 (适配层, 需按实际版本调整).

    ops-transformer 的 sparse_flash_mla 使用 ori/cmp 双 KV cache 设计:
    - ori_kv: 稠密 KV (全量注意力部分)
    - cmp_kv: 稀疏 KV (top-k 索引部分)
    对应 tilelang 侧的共享 KV + indices 契约, 此处将全部 KV 放入 cmp 侧。
    """
    seq_len = q.shape[0]
    kv_len = kv.shape[0]
    index_width = indices.shape[-1]
    device = q.device

    # TND 布局的 Q 和 KV
    q_tnd = q.reshape(seq_len, heads, head_dim)
    kv_tnd = kv.reshape(kv_len, kv_heads, head_dim)

    # sparse indices: [kv_heads, total_q_blocks, topk]
    # 按 ops-transformer layout_sparse_pattern=4: [kv_heads, total_q_blocks, maxKvBlockCount]
    # 此处用 block_size=[1, index_width] 使每个 query 的 top-k 索引作为一个 block
    # 实际调用时需按 API 文档调整
    raise NotImplementedError(
        "ops-transformer sparse_flash_mla 的调用适配层尚未完成。\n"
        "该算子使用 ori/cmp 双 cache + metadata 前置 + 多布局参数, "
        "与 tilelang 侧共享 KV + indices 契约的映射需进一步调研。\n"
        "请提供你在服务器上的实际调用方式, 或贴出 sparse_flash_mla 的 Python 调用示例。"
    )


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=BASELINE_IDS)
def test_mla_prefill_perf_vs_ops(cfg, npu_device):
    """MLA Prefill 性能: tilelang vs ops-transformer sparse_flash_mla.

    当前 tilelang 侧可正常计时; ops 侧适配层待完成后启用对比。
    """
    if os.environ.get("MLA_GBSA_BASELINE", "1") == "0":
        pytest.skip("MLA_GBSA_BASELINE=0")

    seq_len, kv_len, index_width = cfg["seq_len"], cfg["kv_len"], cfg["index_width"]
    print(f"\n[baseline] sq={seq_len}, kv={kv_len}, T={index_width}")

    # tilelang 侧
    q, kv, indices, _ = make_prefill_inputs(seq_len, kv_len, index_width)
    attn_sink = make_sink(enabled=cfg.get("sink"))
    expected_out, expected_max, expected_lse = reference_prefill(q, kv, indices, attn_sink=attn_sink)
    q, kv, indices = (tensor.to(npu_device) for tensor in (q, kv, indices))
    if attn_sink is not None:
        attn_sink = attn_sink.to(npu_device)

    # 正确性验证
    out, max_logits, lse = flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, attn_sink=attn_sink)
    torch.npu.synchronize()
    _check_prefill(out, max_logits, lse, expected_out, expected_max, expected_lse, seq_len)
    print(f"[correctness] tilelang PASS")

    # tilelang 性能
    def tl_fn():
        return flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, attn_sink=attn_sink, validate_values=False)

    tl_fn()
    torch.npu.synchronize()
    tl_ms = _bench_ms(tl_fn)
    flops = 4.0 * seq_len * NUM_HEADS * index_width * HEAD_DIM
    tflops = flops / (tl_ms * 1e-3) / 1e12
    print(f"[perf][tilelang] sq={seq_len},kv={kv_len},T={index_width}: {tl_ms:.3f} ms | {tflops:.1f} TFLOPS")

    # ops-transformer 侧 (适配层待完成)
    try:
        import cann_ops_transformer
        ops = cann_ops_transformer.ops
    except ImportError:
        pytest.skip("未安装 cann_ops_transformer, 跳过 ops 侧")

    try:
        ops_fn = _make_ops_call(ops, q, kv, indices, SM_SCALE)
    except NotImplementedError as exc:
        print(f"[perf][ops] {exc}")
        pytest.skip("ops-transformer sparse_flash_mla 适配层待完成 (tilelang 侧已正常计时)")

    ops_fn()
    torch.npu.synchronize()
    ops_ms = _bench_ms(ops_fn)
    ratio = ops_ms / tl_ms if tl_ms > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops faster"
    print(f"[perf][ops]     sq={seq_len},kv={kv_len},T={index_width}: {ops_ms:.3f} ms")
    print(f"[perf][compare] sq={seq_len},kv={kv_len},T={index_width}: ops / tilelang = {ratio:.2f}x ({verdict})")

    assert tl_ms > 0
    if os.environ.get("MLA_GBSA_ASSERT_FASTER", "0") == "1":
        assert ratio > 1.0
