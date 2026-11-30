# -*- coding: utf-8 -*-
"""MLA (Sparse Multi-head Latent Attention) 算子 pytest 测试脚本 (自包含, 不依赖原测试工程).

来源参考 (HelloWorld07-7/tilelang-asc, commit 570722d, examples/ascend/mla):
    - prefill kernel: prefill.py (逐字复制, ~84KB)
    - decode kernel:  decode.py (逐字复制, ~87KB)
    - 输入/参考:      _example_inputs.py / example_prefill.py / example_decode.py
    - 正确性用例:     test_prefill.py / test_decode.py
    仓库地址: https://github.com/HelloWorld07-7/tilelang-asc/tree/570722dbc588f2584ec632b6915cbc57132c69b4/examples/ascend/mla

对标 ops-transformer (cann/ops-transformer, master):
    - 主算子:    attention/sparse_flash_mla
    - 配套参数:  attention/sparse_flash_mla_metadata
    (API 契约差异较大, 基准脚本后续按需补充)

说明
    MLA (Multi-head Latent Attention) 是 DeepSeek 的稀疏注意力,
    每 query 从 KV 索引中选取 top-k 位置。
    Prefill: 共享 KV BF16, Sq/Skv/T 动态, 输出 O + max_logits + lse。
    Decode: FP8 KV cache (E4M3 + E8M0 scale), B/T 动态, query 长度固定 1,
    支持可选 FP8/FP4 extra cache。

MLA prefill 形状泛化规格 (用户提供, 对应 decode kernel 契约 Sq=1 + FP8 paged):
    num_heads=64 (静态), num_kv_heads=1 (静态), head_dim=512, head_dim_v=512;
    softmax_scale = 1/sqrt(512) ≈ 0.04419417; Sq=1 (静态);
    B ∈ [1, 128] (动态); Nc: Nc*P < 1M 且 1M % (Nc*P) == 0; P > 1;
    T ∈ [2048, 8192] 且 T % 64 == 0 (动态); indices [B,1,T] int32;
    attn_sink [64] FP32 可选; topk_length [B] int32 可选;
    causal=False (可见性由 indices 表达); is_fp8_kvcache=True; num_splits=None;
    Q [B,1,64,512] BF16; k_cache [Nc,P,1,528] FP8 字节容器;
    O [B,1,64,512] BF16; lse [B,64,1] FP32。

精度规格 (用户判据, TileLang vs Torch 参考):
    O: rtol = atol = 1.6e-2
    lse: rtol = atol = 1e-5
    (max_logits 判据仅在输出含 max_logits 的 kernel 上适用; Sq=1 的
    flash_mla_with_kvcache 输出契约为 O + lse, 无 max_logits)

运行环境
    - Ascend NPU 服务器: CANN + torch_npu + tilelang (tilelang.ascend)
    - 实际测试卡 28 个 cube 核心

运行方式
    pytest mla/test_mla.py -v -s               # 全部用例
    pytest mla/test_mla.py -v -k "prefill"     # 只跑 prefill (BF16 共享 KV kernel)
    pytest mla/test_mla.py -v -k "decode"      # 只跑 decode (用户泛化规格, Sq=1 FP8)
    pytest mla/test_mla.py -v -k "not perf"    # 跳过性能
"""

import math
import os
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
        HEAD_DIM,
        INDEX_TOPK,
        SM_SCALE,
        _check_prefill,
        make_prefill_inputs,
        make_sink,
        reference_prefill,
    )
    from example_decode import (
        FP8_RECORD_BYTES,
        CACHE_DTYPES,
        _check_decode,
        make_decode_inputs,
        make_extra_inputs,
        reference_decode,
    )
    from prefill import flash_mla_sparse_fwd
    from decode import flash_mla_with_kvcache, get_mla_metadata
except ImportError as exc:  # pragma: no cover
    pytest.skip(f"缺少运行依赖 (tilelang / torch): {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. 用例表
# ---------------------------------------------------------------------------

PERF_WARMUP = 30
PERF_REPEAT = 100

# 精度判据 (用户规格): O@1.6e-2, lse@1e-5; 环境变量可覆盖 (服务器实测调整)
SPEC_OUT_TOL = float(os.environ.get("MLA_OUT_TOL", "1.6e-2"))
SPEC_LSE_TOL = float(os.environ.get("MLA_LSE_TOL", "1e-5"))

# MLA prefill 泛化规格 (用户): Sq=1, H=64, kv_heads=1, D=512, FP8 paged cache
B_MIN, B_MAX = 1, 128          # B (batch_size) 动态范围
T_MIN, T_MAX = 2048, 8192      # T (主索引列宽) 动态范围, T%64==0
KV_TOKENS_MAX = 1024 * 1024    # Nc*P < 1M 且 1M % (Nc*P) == 0

PREFILL_CASES = [
    # (seq_len, kv_len, index_width, sink) — 上游 test_prefill.py 全量 + 补充
    # (BF16 共享 KV kernel, 不在用户泛化规格内, 保留上游契约用例)
    dict(seq_len=16, kv_len=1024, index_width=128, sink=False),
    dict(seq_len=8, kv_len=4096, index_width=512, sink=True),
    dict(seq_len=3, kv_len=512, index_width=192, sink=False),
    dict(seq_len=32, kv_len=4096, index_width=512, sink=True, perf=True),     # 上游默认
    dict(seq_len=1, kv_len=64, index_width=64, sink=False),                   # 最小
    dict(seq_len=128, kv_len=8192, index_width=512, sink=True),              # 大
]

# 用户泛化规格表 (Sq=1 + FP8 paged cache, 即 flash_mla_with_kvcache 契约):
#   B ∈ [1,128]; T ∈ [2048,8192] 且 T%64==0; tokens=Nc*P < 1M 且 1M%tokens==0;
#   P > 1 (由缓存布局配置决定); attn_sink / extra cache 可选。
DECODE_CASES = [
    # -- B / T 下界 --
    dict(batch=1, index_width=2048, tokens=65536, page_size=64, sink=False),
    dict(batch=2, index_width=2048, tokens=131072, page_size=64, sink=True),
    # -- 规格网格代表点 (B × T × tokens) --
    dict(batch=4, index_width=4096, tokens=262144, page_size=64, sink=False, cache_dtype="int8"),
    dict(batch=8, index_width=8192, tokens=524288, page_size=64, sink=True),
    dict(batch=32, index_width=8192, tokens=65536, page_size=64, sink=False),
    # -- B 上界 --
    dict(batch=128, index_width=4096, tokens=65536, page_size=64, sink=False, perf=True),
    # -- T / tokens 上界 (B=1) + dtype 变体 --
    dict(batch=1, index_width=8192, tokens=524288, page_size=64, sink=False, cache_dtype="float8_e4m3fn"),
    # -- P 布局变体 (P>1 由缓存布局决定) --
    dict(batch=2, index_width=2048, tokens=65536, page_size=8, sink=False),
    # -- extra cache (可选输入: FP8 / FP4) --
    dict(batch=2, index_width=2048, tokens=65536, page_size=64, sink=False,
         extra=dict(index_width=512, tokens=4096, page_size=64, cache_format="fp8")),
    dict(batch=2, index_width=2048, tokens=65536, page_size=64, sink=False,
         extra=dict(index_width=512, tokens=4096, page_size=64, cache_format="fp4")),
    # -- 性能 (大 shape) --
    dict(batch=1, index_width=8192, tokens=524288, page_size=64, sink=False, perf=True),
    dict(batch=8, index_width=8192, tokens=524288, page_size=64, sink=False, perf=True),
]


def _prefill_id(cfg):
    parts = [f"sq{cfg['seq_len']}", f"kv{cfg['kv_len']}", f"t{cfg['index_width']}"]
    if cfg.get("sink"):
        parts.append("sink")
    return ("mla_prefill_" + "_".join(parts)).lower()


def _decode_id(cfg):
    parts = [f"b{cfg['batch']}", f"t{cfg['index_width']}", f"tok{cfg['tokens']}", f"p{cfg['page_size']}"]
    if cfg.get("sink"):
        parts.append("sink")
    if cfg.get("cache_dtype", "uint8") != "uint8":
        parts.append(str(cfg.get("cache_dtype", "uint8")).replace("torch.", ""))
    if cfg.get("extra"):
        ex = cfg["extra"]
        parts.append(f"ex{ex['index_width']}_{ex['cache_format']}")
    return ("mla_decode_" + "_".join(parts)).lower()

def validate_prefill_case(cfg):
    tag = _prefill_id(cfg)
    if min(cfg["seq_len"], cfg["kv_len"]) <= 0:
        raise ValueError(f"[{tag}] Sq/Skv 必须为正")
    if cfg["index_width"] <= 0 or cfg["index_width"] % 64:
        raise ValueError(f"[{tag}] T={cfg['index_width']} 必须为 64 的正倍数")


def validate_decode_case(cfg):
    """静态校验 decode (Sq=1 FP8 paged) case 满足用户泛化规格与 kernel 硬约束."""
    tag = _decode_id(cfg)
    batch, tokens = cfg["batch"], cfg["tokens"]
    index_width, page_size = cfg["index_width"], cfg["page_size"]
    if min(batch, tokens) <= 0:
        raise ValueError(f"[{tag}] B/tokens 必须为正")
    if index_width <= 0 or index_width % 64:
        raise ValueError(f"[{tag}] T={index_width} 必须为 64 的正倍数")
    if page_size <= 1:
        raise ValueError(f"[{tag}] P={page_size} 必须 > 1")
    if cfg.get("cache_dtype", "uint8") not in ("uint8", "int8", "float8_e4m3fn"):
        raise ValueError(f"[{tag}] cache_dtype 仅支持 uint8/int8/float8_e4m3fn")
    # -- 用户泛化规格范围 --
    if not B_MIN <= batch <= B_MAX:
        raise ValueError(f"[{tag}] B={batch} 超出规格范围 [{B_MIN}, {B_MAX}]")
    if not T_MIN <= index_width <= T_MAX:
        raise ValueError(f"[{tag}] T={index_width} 超出规格范围 [{T_MIN}, {T_MAX}]")
    if tokens >= KV_TOKENS_MAX:
        raise ValueError(f"[{tag}] Nc*P={tokens} 须 < 1M ({KV_TOKENS_MAX})")
    if KV_TOKENS_MAX % tokens:
        raise ValueError(f"[{tag}] Nc*P={tokens} 须能被 1M 整除 (1M % (Nc*P) == 0)")


PREFILL_IDS = [_prefill_id(c) for c in PREFILL_CASES]
PREFILL_PERF = [c for c in PREFILL_CASES if c.get("perf")]
PREFILL_PERF_IDS = [_prefill_id(c) for c in PREFILL_PERF]
DECODE_IDS = [_decode_id(c) for c in DECODE_CASES]
DECODE_PERF = [c for c in DECODE_CASES if c.get("perf")]
DECODE_PERF_IDS = [_decode_id(c) for c in DECODE_PERF]


# ---------------------------------------------------------------------------
# 2. pytest 用例
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_op_timeout_ms(30000)
    return torch.device("npu", torch.npu.current_device())


def test_case_configs_satisfy_kernel_constraints():
    assert PREFILL_CASES and DECODE_CASES
    for cfg in PREFILL_CASES:
        validate_prefill_case(cfg)
    for cfg in DECODE_CASES:
        validate_decode_case(cfg)


# ---- Prefill 正确性 ----

@pytest.mark.parametrize("cfg", PREFILL_CASES, ids=PREFILL_IDS)
def test_mla_prefill_correctness(cfg, npu_device):
    """Prefill 正确性: flash_mla_sparse_fwd vs CPU FP32 参考."""
    q, kv, indices, _ = make_prefill_inputs(cfg["seq_len"], cfg["kv_len"], cfg["index_width"])
    attn_sink = make_sink(enabled=cfg.get("sink"))
    expected_out, expected_max, expected_lse = reference_prefill(q, kv, indices, attn_sink=attn_sink)
    q, kv, indices = (tensor.to(npu_device) for tensor in (q, kv, indices))
    if attn_sink is not None:
        attn_sink = attn_sink.to(npu_device)
    out, max_logits, lse = flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, attn_sink=attn_sink)
    torch.npu.synchronize()
    _check_prefill(out, max_logits, lse, expected_out, expected_max, expected_lse, cfg["seq_len"])
    print(f"[correctness] {_prefill_id(cfg)} PASS")


def test_mla_prefill_variable_lengths(npu_device):
    """Prefill: 零长度行输出全零 + -inf max_logits + +inf lse (上游同名回归)."""
    seq_len, kv_len, index_width = 4, 1024, 192
    q, kv, indices, _ = make_prefill_inputs(seq_len, kv_len, index_width)
    lengths = torch.tensor([0, 1, 65, 131], dtype=torch.int32)
    expected_out, expected_max, expected_lse = reference_prefill(q, kv, indices, topk_length=lengths)
    q, kv, indices, lengths = (tensor.to(npu_device) for tensor in (q, kv, indices, lengths))
    out, max_logits, lse = flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, topk_length=lengths)
    torch.npu.synchronize()
    _check_prefill(out, max_logits, lse, expected_out, expected_max, expected_lse, seq_len)
    assert torch.count_nonzero(out.float().cpu()[0]) == 0
    assert bool(torch.isneginf(max_logits.cpu()[0]).all())
    assert bool(torch.isposinf(lse.cpu()[0]).all())
    print("[correctness] mla_prefill_variable_lengths PASS")


def test_mla_prefill_all_invalid(npu_device):
    """Prefill: 全部索引无效 → 输出全零 (上游同名回归)."""
    seq_len, kv_len, index_width = 2, 512, 64
    q, kv, indices, lengths = make_prefill_inputs(seq_len, kv_len, index_width)
    indices = torch.full_like(indices, -1)
    indices[:, 0, : index_width // 2] = kv_len
    expected_out, expected_max, expected_lse = reference_prefill(q, kv, indices, topk_length=lengths)
    q, kv, indices, lengths = (tensor.to(npu_device) for tensor in (q, kv, indices, lengths))
    out, max_logits, lse = flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, topk_length=lengths)
    torch.npu.synchronize()
    _check_prefill(out, max_logits, lse, expected_out, expected_max, expected_lse, seq_len)
    assert torch.count_nonzero(out) == 0
    assert bool(torch.isinf(lse).all())
    print("[correctness] mla_prefill_all_invalid PASS")


# ---- Decode 正确性 ----

_CACHE_DTYPE_MAP = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "float8_e4m3fn": torch.float8_e4m3fn,
}


def _check_decode_spec(out, lse, expected_out, expected_lse, batch):
    """用户精度判据: O rtol=atol=1.6e-2, lse rtol=atol=1e-5 (TileLang vs Torch).

    lse 判据较严 (上游口径 3e-2); 若服务器实测因参考/kernel 数值路径差异达不到,
    可用 MLA_LSE_TOL / MLA_OUT_TOL 环境变量放宽。max_logits 判据不适用于本
    kernel (flash_mla_with_kvcache 输出契约为 O + lse, 无 max_logits)。
    """
    assert out.dtype == torch.bfloat16, out.dtype
    assert out.shape == (batch, 1, NUM_HEADS, HEAD_DIM), out.shape
    assert lse.dtype == torch.float32 and lse.shape == (batch, NUM_HEADS, 1), lse.shape
    torch.testing.assert_close(out.float().cpu(), expected_out.float(), rtol=SPEC_OUT_TOL, atol=SPEC_OUT_TOL)
    torch.testing.assert_close(lse.cpu(), expected_lse, rtol=SPEC_LSE_TOL, atol=SPEC_LSE_TOL)


@pytest.mark.parametrize("cfg", DECODE_CASES, ids=DECODE_IDS)
def test_mla_decode_correctness(cfg, npu_device):
    """Decode 正确性: flash_mla_with_kvcache vs CPU FP32 参考 (含 FP8 反量化).

    用户泛化规格 (Sq=1 + FP8 paged cache): B∈[1,128], T∈[2048,8192],
    tokens=Nc*P<1M 且整除 1M; 判据 O@1.6e-2 / lse@1e-5 (_check_decode_spec)。
    """
    batch, index_width = cfg["batch"], cfg["index_width"]
    cache_dtype = _CACHE_DTYPE_MAP[cfg.get("cache_dtype", "uint8")]
    q, cache, indices, _ = make_decode_inputs(batch, index_width, tokens=cfg["tokens"], page_size=cfg["page_size"])
    attn_sink = make_sink(enabled=cfg.get("sink"))

    extra_cfg = cfg.get("extra")
    extra_cache, extra_indices = None, None
    if extra_cfg:
        extra_cache, extra_indices = make_extra_inputs(
            batch, extra_cfg["index_width"],
            tokens=extra_cfg["tokens"], page_size=extra_cfg["page_size"],
            cache_format=extra_cfg["cache_format"], seed=88888890,
        )
    expected_out, expected_lse = reference_decode(
        q, indices, cache, attn_sink=attn_sink,
        extra_records=extra_cache, extra_indices=extra_indices,
    )

    q, cache, indices = (tensor.to(npu_device) for tensor in (q, cache, indices))
    if attn_sink is not None:
        attn_sink = attn_sink.to(npu_device)
    cache = cache.view(cache_dtype)
    if extra_cache is not None:
        extra_cache = extra_cache.to(npu_device).view(torch.uint8)
        extra_indices = extra_indices.to(npu_device)
    metadata, _ = get_mla_metadata()
    out, lse = flash_mla_with_kvcache(
        q, cache, None, None, HEAD_DIM, metadata,
        num_splits=None, softmax_scale=SM_SCALE, causal=False, is_fp8_kvcache=True,
        indices=indices, attn_sink=attn_sink,
        extra_k_cache=extra_cache, extra_indices_in_kvcache=extra_indices,
    )
    torch.npu.synchronize()
    _check_decode_spec(out, lse, expected_out, expected_lse, batch)
    print(
        f"[correctness] {_decode_id(cfg)} PASS "
        f"(O@{SPEC_OUT_TOL:g}, lse@{SPEC_LSE_TOL:g})"
    )


def test_mla_decode_variable_lengths(npu_device):
    """Decode 契约回归 (规格外小 shape): topk_length 限制前缀, 零长度行输出全零 + +inf lse (上游同名回归)."""
    batch, index_width = 3, 128
    q, cache, indices, _ = make_decode_inputs(batch, index_width, tokens=512, page_size=2)
    lengths = torch.tensor([index_width, 0, index_width // 2], dtype=torch.int32)
    expected_out, expected_lse = reference_decode(q, indices, cache.view(-1, FP8_RECORD_BYTES), topk_length=lengths)
    q, cache, indices, lengths = (tensor.to(npu_device) for tensor in (q, cache, indices, lengths))
    metadata, _ = get_mla_metadata()
    out, lse = flash_mla_with_kvcache(q, cache, None, None, HEAD_DIM, metadata, indices=indices, topk_length=lengths)
    torch.npu.synchronize()
    _check_decode(out, lse, expected_out, expected_lse, batch)
    assert torch.count_nonzero(out.float().cpu()[1]) == 0
    assert bool(torch.isposinf(lse.cpu()[1]).all())
    print("[correctness] mla_decode_variable_lengths PASS")


def test_mla_decode_all_invalid(npu_device):
    """Decode 契约回归 (规格外小 shape): 全部 -1 → 输出全零 + +inf lse (上游同名回归)."""
    batch, index_width = 2, 64
    q, cache, indices, lengths = make_decode_inputs(batch, index_width, tokens=256, page_size=2)
    indices = torch.full_like(indices, -1)
    expected_out, expected_lse = reference_decode(q, indices, cache.view(-1, FP8_RECORD_BYTES), topk_length=lengths)
    q, cache, indices, lengths = (tensor.to(npu_device) for tensor in (q, cache, indices, lengths))
    metadata, _ = get_mla_metadata()
    out, lse = flash_mla_with_kvcache(q, cache, None, None, HEAD_DIM, metadata, indices=indices, topk_length=lengths)
    torch.npu.synchronize()
    _check_decode(out, lse, expected_out, expected_lse, batch)
    assert torch.count_nonzero(out) == 0
    assert bool(torch.isinf(lse).all())
    print("[correctness] mla_decode_all_invalid PASS")


# ---- 性能 ----

def _bench_ms(fn):
    from tilelang.profiler import do_bench

    backend = os.environ.get("MLA_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, backend=backend, _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e6
    return float(prof)


@pytest.mark.parametrize("cfg", PREFILL_PERF, ids=PREFILL_PERF_IDS)
def test_mla_prefill_perf(cfg, npu_device):
    """Prefill 性能: tilelang 耗时 (ms, 3 位小数) + TFLOPS."""
    q, kv, indices, _ = make_prefill_inputs(cfg["seq_len"], cfg["kv_len"], cfg["index_width"])
    attn_sink = make_sink(enabled=cfg.get("sink"))
    q, kv, indices = (tensor.to(npu_device) for tensor in (q, kv, indices))
    if attn_sink is not None:
        attn_sink = attn_sink.to(npu_device)
    flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, attn_sink=attn_sink)
    torch.npu.synchronize()

    ms = _bench_ms(lambda: flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, attn_sink=attn_sink, validate_values=False))
    flops = 4.0 * cfg["seq_len"] * NUM_HEADS * cfg["index_width"] * HEAD_DIM
    tflops = flops / (ms * 1e-3) / 1e12
    print(f"[perf][tilelang] {_prefill_id(cfg)}: {ms:.3f} ms | {tflops:.1f} TFLOPS")
    assert ms > 0


@pytest.mark.parametrize("cfg", DECODE_PERF, ids=DECODE_PERF_IDS)
def test_mla_decode_perf(cfg, npu_device):
    """Decode 性能: tilelang 耗时 (ms, 3 位小数) + useful TFLOPS."""
    q, cache, indices, _ = make_decode_inputs(cfg["batch"], cfg["index_width"], tokens=cfg["tokens"], page_size=cfg["page_size"])
    attn_sink = make_sink(enabled=cfg.get("sink"))
    q, cache, indices = (tensor.to(npu_device) for tensor in (q, cache, indices))
    if attn_sink is not None:
        attn_sink = attn_sink.to(npu_device)
    cache = cache.view(_CACHE_DTYPE_MAP[cfg.get("cache_dtype", "uint8")])
    metadata, _ = get_mla_metadata()
    flash_mla_with_kvcache(q, cache, None, None, HEAD_DIM, metadata, indices=indices, attn_sink=attn_sink)
    torch.npu.synchronize()

    def _call():
        return flash_mla_with_kvcache(q, cache, None, None, HEAD_DIM, metadata, indices=indices, attn_sink=attn_sink, validate_values=False)

    ms = _bench_ms(_call)
    flops = 4.0 * cfg["batch"] * NUM_HEADS * cfg["index_width"] * HEAD_DIM
    tflops = flops / (ms * 1e-3) / 1e12
    print(f"[perf][tilelang] {_decode_id(cfg)}: {ms:.3f} ms | {tflops:.1f} useful TFLOPS")
    assert ms > 0
