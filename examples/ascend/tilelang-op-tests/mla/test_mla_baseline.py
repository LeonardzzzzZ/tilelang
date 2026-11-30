# -*- coding: utf-8 -*-
"""MLA (Sq=1 FP8 paged) 性能基准: tilelang flash_mla_with_kvcache vs ops-transformer sparse_flash_mla.

对标算子: cann_ops_transformer (或 cann_ops_transformer_custom).ops.sparse_flash_mla
          (AscendC SparseFlashMla) + 前置 sparse_flash_mla_metadata
调用方式参照 ops-transformer attention/sparse_flash_mla 的 torch_extension
(BSND 布局 CSA 场景: q + cmp_kv + cmp_sparse_indices + metadata 两段调用)。

依赖: 服务器需安装 cann_ops_transformer (或 cann_ops_transformer_custom) 包
      (Ascend 950PR/950DT; 不支持平台/版本调用报错时统一优雅 skip)。

对标口径 (用户规格, Sq=1):
    num_heads=64, num_kv_heads=1, head_dim=512, softmax_scale=1/sqrt(512),
    causal=False, 无 sink, num_splits=None; B∈[1,128], T∈[2048,8192] T%64==0,
    tokens=Nc*P<1M 且 1M%tokens==0, P=64。
    双侧同源 BF16 输入: 同一份 kv [tokens,512] BF16 ——
      - tilelang 侧: pack 成 FP8 cache [Nc,P,1,528] (is_fp8_kvcache=True 规格);
      - ops 侧: cmp_kv [B, tokens, 1, 512] BF16 (BSND, 每批一份同源 KV);
    同一份 q [B,1,64,512] BF16 与 indices [B,1,T] int32 (ops 侧 view 成
    [B,1,1,T] 的 cmp_sparse_indices); metadata 两段调用且计时外生成。
    do_bench(msprof_detail, 30 预热 / 100 重复);
    ratio = ops_ms / tilelang_ms, > 1 表示 tilelang 更快 (用户要求 > 1.0x)。

用法:
    pytest mla/test_mla_baseline.py -v -s
    MLA_GBSA_ROUNDS=3 MLA_GBSA_ASSERT_FASTER=1 pytest mla/test_mla_baseline.py -v -s
    MLA_GBSA_BASELINE=0 强制跳过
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
    from example_decode import (
        NUM_HEADS,
        HEAD_DIM,
        SM_SCALE,
        pack_fp8_pages,
    )
    from decode import flash_mla_with_kvcache, get_mla_metadata
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

OPS_WARMUP = 30
OPS_REPEAT = 100
TL_WARMUP = OPS_WARMUP
TL_REPEAT = OPS_REPEAT

# 基准 shape (用户泛化规格): B∈[1,128], T∈[2048,8192] T%64==0,
# tokens=Nc*P<1M 且 1M%tokens==0, P=64; ops 侧 cmp_kv 为 BF16 逐批复制,
# 内存 B*tokens*512*2B, 基准点控制峰值 ≤ ~2GB。
BASELINE_CASES = [
    dict(batch=1, index_width=8192, tokens=524288, page_size=64),   # 单请求 T/tokens 上界
    dict(batch=4, index_width=4096, tokens=262144, page_size=64),
    dict(batch=8, index_width=2048, tokens=131072, page_size=64),
    dict(batch=32, index_width=8192, tokens=65536, page_size=64),   # 高并发大 T
    dict(batch=128, index_width=2048, tokens=16384, page_size=64),  # B 上界
]
BASELINE_IDS = [
    f"mla_base_b{c['batch']}_t{c['index_width']}_tok{c['tokens']}_p{c['page_size']}".lower()
    for c in BASELINE_CASES
]


def _load_sparse_flash_mla():
    """加载 ops-transformer 的 sparse_flash_mla / sparse_flash_mla_metadata."""
    for name in ("cann_ops_transformer", "cann_ops_transformer_custom"):
        try:
            module = __import__(f"{name}.ops", fromlist=["sparse_flash_mla", "sparse_flash_mla_metadata"])
        except ModuleNotFoundError:
            continue
        fn = getattr(module, "sparse_flash_mla", None)
        meta = getattr(module, "sparse_flash_mla_metadata", None)
        if fn is not None and meta is not None:
            return fn, meta
    raise ImportError("sparse_flash_mla / sparse_flash_mla_metadata 未找到 (需安装 cann_ops_transformer 或 cann_ops_transformer_custom)")


def _bench_ms(fn):
    from tilelang.profiler import do_bench

    backend = os.environ.get("MLA_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, backend=backend, _n_warmup=OPS_WARMUP, _n_repeat=OPS_REPEAT)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e6
    return float(prof)


def _make_shared_inputs(batch, index_width, tokens, page_size, device, seed=20260808):
    """同一份 BF16 原始 KV: tilelang 侧 FP8 pack cache, ops 侧 BF16 cmp_kv 复制.

    返回 (q_d, cache_u8, idx_d, cmp_kv_bf16): q [B,1,64,512] BF16 与
    indices [B,1,T] int32 双侧共用; cache [Nc,P,1,528] uint8;
    cmp_kv [B,tokens,1,512] BF16 (每批同一份同源 KV)。
    """
    g = torch.Generator().manual_seed(seed)
    kv = torch.randn(tokens, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    cache = pack_fp8_pages(kv, page_size)
    q = torch.randn(batch, 1, NUM_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    indices = torch.randint(0, tokens, (batch, 1, index_width), generator=g, dtype=torch.int32)
    q_d = q.to(device)
    cache_u8 = cache.to(device).view(torch.uint8)
    idx_d = indices.to(device)
    cmp_kv = kv.to(device).view(1, tokens, 1, HEAD_DIM)
    if batch > 1:
        cmp_kv = cmp_kv.expand(batch, tokens, 1, HEAD_DIM).contiguous()
    return q_d, cache_u8, idx_d, cmp_kv


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu", torch.npu.current_device())


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=BASELINE_IDS)
def test_mla_perf_vs_sparse_flash_mla(cfg, npu_device):
    """MLA (Sq=1 FP8 paged) 性能: tilelang vs ops-transformer sparse_flash_mla.

    双侧同源 BF16 KV; ratio = ops_ms / tilelang_ms, > 1 表示 tilelang 更快
    (用户要求 > 1.0x)。ops 侧不可用时优雅 skip。
    """
    if os.environ.get("MLA_GBSA_BASELINE", "1") == "0":
        pytest.skip("MLA_GBSA_BASELINE=0")
    try:
        sparse_flash_mla, sparse_flash_mla_metadata = _load_sparse_flash_mla()
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer: {exc}")

    batch, index_width = cfg["batch"], cfg["index_width"]
    tokens, page_size = cfg["tokens"], cfg["page_size"]
    tag = BASELINE_IDS[BASELINE_CASES.index(cfg)]
    print(f"\n[baseline] {tag}: B={batch}, T={index_width}, tokens={tokens}, P={page_size}, "
          f"H=64, D=512, Sq=1 (spec)")

    # 同源输入: tilelang FP8 cache + ops BF16 cmp_kv
    q_d, cache_u8, idx_d, cmp_kv = _make_shared_inputs(batch, index_width, tokens, page_size, npu_device)

    # tilelang 侧: metadata 一次 + 计时内主算子
    tl_metadata, _ = get_mla_metadata()

    def tl_fn():
        return flash_mla_with_kvcache(
            q_d, cache_u8, None, None, HEAD_DIM, tl_metadata,
            num_splits=None, softmax_scale=SM_SCALE, causal=False, is_fp8_kvcache=True,
            indices=idx_d, validate_values=False,
        )

    # ops 侧: metadata 两段调用 (CSA 场景, BSND 布局, 计时外生成 metadata)
    try:
        ops_metadata = sparse_flash_mla_metadata(
            NUM_HEADS, 1, HEAD_DIM,
            batch_size=batch,
            max_seqlen_q=1,
            max_seqlen_cmp_kv=tokens,
            ori_topk=0,
            cmp_topk=index_width,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="BSND",
            layout_kv="BSND",
            has_ori_kv=False,
            has_cmp_kv=True,
        )
    except Exception as exc:
        pytest.skip(f"sparse_flash_mla_metadata 运行失败 (平台不支持?): {exc}")

    ops_indices = idx_d.view(batch, 1, 1, index_width)

    def ops_fn():
        return sparse_flash_mla(
            q_d,
            cmp_kv=cmp_kv,
            cmp_sparse_indices=ops_indices,
            metadata=ops_metadata,
            softmax_scale=SM_SCALE,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="BSND",
            layout_kv="BSND",
            return_softmax_lse=False,
        )

    try:
        tl_fn()
        ops_fn()
        torch.npu.synchronize()
    except Exception as exc:
        pytest.skip(f"sparse_flash_mla 运行失败 (平台不支持/参数拦截?): {exc}")

    rounds = max(1, int(os.environ.get("MLA_GBSA_ROUNDS", "1")))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_ms = _bench_ms(tl_fn)
            ops_ms = _bench_ms(ops_fn)
        else:
            ops_ms = _bench_ms(ops_fn)
            tl_ms = _bench_ms(tl_fn)
        tl_times.append(tl_ms)
        ops_times.append(ops_ms)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_ms:.3f} ms | ops {ops_ms:.3f} ms | ratio {ops_ms/tl_ms:.2f}x")

    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops faster"
    flops = 4.0 * batch * NUM_HEADS * index_width * HEAD_DIM
    tflops = flops / (tl * 1e-3) / 1e12

    print(f"[perf][tilelang] {tag}: {tl:.3f} ms | {tflops:.1f} useful TFLOPS")
    print(f"[perf][ops]      {tag}: {ops:.3f} ms")
    print(f"[perf][compare]  {tag}: ops / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and ops > 0
    if os.environ.get("MLA_GBSA_ASSERT_FASTER", "0") == "1":
        assert ratio > 1.0, f"tilelang MLA 未优于 ops sparse_flash_mla: ratio={ratio:.2f}x"
