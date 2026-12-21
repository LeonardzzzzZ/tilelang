# -*- coding: utf-8 -*-
"""MLA (Sparse Multi-head Latent Attention) 算子 pytest 测试脚本 (自包含, 不依赖原测试工程).

来源参考 (HelloWorld07-7/tilelang-asc, commit 570722d, examples/ascend/mla):
    - prefill kernel: mla_prefill.py (原名 prefill.py, 逐字复制, ~84KB; 加 mla_ 前缀
      防与 lightning_indexer/prefill.py 在 sys.modules 同名阴影)
    - decode kernel:  mla_decode.py (原名 decode.py, 逐字复制, ~87KB; 加 mla_ 前缀
      防与 lightning_indexer/decode.py 在 sys.modules 同名阴影)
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

MLA prefill 形状泛化规格 (用户提供, 对应 prefill kernel 共享 BF16 KV 契约):
    num_heads=64 (静态), num_kv_heads=1 (静态), head_dim=512, d_v=512;
    sm_scale 必传, 模型固定 1/sqrt(512) ≈ 0.04419417;
    Sq (Query token 总数) ∈ [1, 64k] (动态); Skv (KV token 总数) ∈ [2048, 1M] (动态);
    index_topk=512 (静态, 不直接等同于索引列宽 T);
    T (索引列宽) ∈ [2048, 8192] 且 T%64==0 (动态); indices [Sq,1,T] int32;
    attn_sink [64] FP32 可选; topk_length [Sq] int32 可选;
    输入 Q [Sq,64,512] BF16 / KV [Skv,1,512] BF16 (K、V 共用);
    输出 O [Sq,64,512] BF16 + max_logits [Sq,64] FP32 + lse [Sq,64] FP32。

MLA decode 形状泛化规格 (用户提供, 对应 decode kernel Sq=1 + FP8 paged 契约):
    num_heads=64, num_kv_heads=1, head_dim=head_dim_v=512;
    softmax_scale=1/sqrt(512); Sq=1 (静态); B ∈ [1,128] (动态);
    Nc: Nc*P < 1M 且 1M % (Nc*P) == 0; P > 1 (缓存布局决定);
    T ∈ [2048, 8192] 且 T%64==0 (动态); indices [B,1,T] int32;
    attn_sink [64] FP32 可选; topk_length [B] int32 可选;
    causal=False (可见性由 indices 表达); is_fp8_kvcache=True; num_splits=None;
    Q [B,1,64,512] BF16; k_cache [Nc,P,1,528] FP8 字节容器;
    可选 extra_k_cache [Ne,Pe,1,Ce] (Ce=528 FP8 / 288 FP4) + extra_indices;
    输出 O [B,1,64,512] BF16 + lse [B,64,1] FP32。

精度规格 (用户判据, TileLang vs Torch 参考):
    prefill: O rtol=atol=1.6e-2; max_logits rtol=atol=1e-5; lse rtol=atol=1e-5
    decode:  O rtol=atol=1.6e-2; lse rtol=atol=1e-5 (输出无 max_logits)
    (MLA_OUT_TOL / MLA_MAXLOG_TOL / MLA_LSE_TOL 环境变量可覆盖)

运行环境
    - Ascend NPU 服务器: CANN + torch_npu + tilelang (tilelang.ascend)
    - 实际测试卡 28 个 cube 核心

运行方式
    pytest mla/test_mla.py -v -s               # 全部用例
    pytest mla/test_mla.py -v -k "prefill"     # 只跑 prefill (BF16 共享 KV)
    pytest mla/test_mla.py -v -k "decode"      # 只跑 decode (Sq=1 FP8 paged)
    pytest mla/test_mla.py -v -k "not perf"    # 跳过性能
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
    from mla_prefill import flash_mla_sparse_fwd
    from mla_decode import flash_mla_with_kvcache, get_mla_metadata
except ImportError as exc:  # pragma: no cover
    pytest.skip(f"缺少运行依赖 (tilelang / torch): {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. 用例表
# ---------------------------------------------------------------------------

PERF_WARMUP = 30
PERF_REPEAT = 100

# 精度判据 (用户规格, 环境变量可覆盖; 服务器实测达不到时放宽):
#   prefill: O@1.6e-2, max_logits@1e-5, lse@1e-5
#   decode:  O@1.6e-2, lse@1e-5
SPEC_OUT_TOL = float(os.environ.get("MLA_OUT_TOL", "1.6e-2"))
SPEC_MAXLOG_TOL = float(os.environ.get("MLA_MAXLOG_TOL", "1e-5"))
SPEC_LSE_TOL = float(os.environ.get("MLA_LSE_TOL", "1e-5"))

# MLA prefill 泛化规格 (用户): Sq∈[1,64k], Skv∈[2048,1M], T∈[2048,8192] T%64==0
PF_SQ_MIN, PF_SQ_MAX = 1, 65536
PF_SKV_MIN, PF_SKV_MAX = 2048, 1024 * 1024
PF_T_MIN, PF_T_MAX = 2048, 8192

# MLA decode 泛化规格 (用户): B∈[1,128], T∈[2048,8192] T%64==0,
# tokens=Nc*P < 1M 且 1M % tokens == 0, P > 1
DC_B_MIN, DC_B_MAX = 1, 128
DC_T_MIN, DC_T_MAX = 2048, 8192
DC_TOKENS_MAX = 1024 * 1024

# prefill 泛化表 (correctness): 参考实现为逐行 Python 循环, sq 控制 ≤ 1024;
# sq 上界 (4096~64k) 归入 PREFILL_PERF_CASES 专用性能表 (不做 CPU 数值对比)。
PREFILL_CASES = [
    # -- Sq 下界 1 + Skv/T 下界 2048 --
    dict(seq_len=1, kv_len=2048, index_width=2048, sink=False, perf=True),
    dict(seq_len=8, kv_len=4096, index_width=2048, sink=True),
    # -- 规格网格代表点 --
    dict(seq_len=64, kv_len=8192, index_width=4096, sink=False),
    dict(seq_len=512, kv_len=65536, index_width=4096, sink=True),
    dict(seq_len=1024, kv_len=8192, index_width=8192, sink=False, perf=True),   # T 上界 (sparse_flash_mla 基准镜像)
    # -- Skv 上界 1M --
    dict(seq_len=128, kv_len=1048576, index_width=2048, sink=False),
    # -- 性能 (correctness 可承受的 sq) --
    dict(seq_len=1024, kv_len=2048, index_width=2048, sink=False, perf=True),
]

# prefill 专用性能表 (大 sq, 参考逐行循环耗时过大, 不做 CPU 数值对比)
PREFILL_PERF_CASES = [
    dict(seq_len=4096, kv_len=65536, index_width=4096, sink=False),
    dict(seq_len=16384, kv_len=262144, index_width=8192, sink=False),
    dict(seq_len=65536, kv_len=1048576, index_width=2048, sink=False),   # 全上界
]

# decode 泛化表 (correctness, Sq=1 + FP8 paged, 即 flash_mla_with_kvcache 契约):
#   B∈[1,128]; T∈[2048,8192] 且 T%64==0; tokens=Nc*P<1M 且 1M%tokens==0;
#   P>1 (由缓存布局配置决定); attn_sink / extra cache 可选。
DECODE_CASES = [
    # -- B / T 下界 --
    dict(batch=1, index_width=2048, tokens=65536, page_size=64, sink=False),
    dict(batch=2, index_width=2048, tokens=131072, page_size=64, sink=True),
    # -- 规格网格代表点 (B × T × tokens) --
    dict(batch=4, index_width=4096, tokens=262144, page_size=64, sink=False, cache_dtype="int8"),
    dict(batch=4, index_width=4096, tokens=262144, page_size=64, sink=False, perf=True),   # 基准镜像 (uint8)
    dict(batch=8, index_width=8192, tokens=524288, page_size=64, sink=True),
    dict(batch=8, index_width=2048, tokens=131072, page_size=64, sink=False, perf=True),   # sparse_flash_mla 基准镜像
    dict(batch=32, index_width=8192, tokens=65536, page_size=64, sink=False, perf=True),
    # -- B 上界 --
    dict(batch=128, index_width=4096, tokens=65536, page_size=64, sink=False, perf=True),
    dict(batch=128, index_width=2048, tokens=16384, page_size=64, sink=False, perf=True),  # sparse_flash_mla 基准镜像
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
    """静态校验 prefill case 满足用户泛化规格与 kernel 硬约束."""
    tag = _prefill_id(cfg)
    seq_len, kv_len = cfg["seq_len"], cfg["kv_len"]
    index_width = cfg["index_width"]
    if min(seq_len, kv_len) <= 0:
        raise ValueError(f"[{tag}] Sq/Skv 必须为正")
    if index_width <= 0 or index_width % 64:
        raise ValueError(f"[{tag}] T={index_width} 必须为 64 的正倍数")
    # -- 用户泛化规格范围 --
    if not PF_SQ_MIN <= seq_len <= PF_SQ_MAX:
        raise ValueError(f"[{tag}] Sq={seq_len} 超出规格范围 [{PF_SQ_MIN}, {PF_SQ_MAX}] (1..64k)")
    if not PF_SKV_MIN <= kv_len <= PF_SKV_MAX:
        raise ValueError(f"[{tag}] Skv={kv_len} 超出规格范围 [{PF_SKV_MIN}, {PF_SKV_MAX}] (2048..1M)")
    if not PF_T_MIN <= index_width <= PF_T_MAX:
        raise ValueError(f"[{tag}] T={index_width} 超出规格范围 [{PF_T_MIN}, {PF_T_MAX}] (2048..8192)")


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
    if not DC_B_MIN <= batch <= DC_B_MAX:
        raise ValueError(f"[{tag}] B={batch} 超出规格范围 [{DC_B_MIN}, {DC_B_MAX}]")
    if not DC_T_MIN <= index_width <= DC_T_MAX:
        raise ValueError(f"[{tag}] T={index_width} 超出规格范围 [{DC_T_MIN}, {DC_T_MAX}] (2048..8192)")
    if tokens >= DC_TOKENS_MAX:
        raise ValueError(f"[{tag}] Nc*P={tokens} 须 < 1M ({DC_TOKENS_MAX})")
    if DC_TOKENS_MAX % tokens:
        raise ValueError(f"[{tag}] Nc*P={tokens} 须能被 1M 整除 (1M % (Nc*P) == 0)")


PREFILL_IDS = [_prefill_id(c) for c in PREFILL_CASES]
PREFILL_PERF = [c for c in PREFILL_CASES if c.get("perf")]
PREFILL_PERF_IDS = [_prefill_id(c) for c in PREFILL_PERF]
PREFILL_PERFONLY_IDS = [_prefill_id(c) for c in PREFILL_PERF_CASES]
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
    for cfg in PREFILL_CASES + PREFILL_PERF_CASES:
        validate_prefill_case(cfg)
    for cfg in DECODE_CASES:
        validate_decode_case(cfg)


# ---- Prefill 正确性 ----

def _check_prefill_spec(out, max_logits, lse, expected_out, expected_max, expected_lse, seq_len):
    """用户 prefill 精度判据: O@1.6e-2, max_logits@1e-5, lse@1e-5 (三项).

    max_logits/lse 判据较严 (上游口径 3e-2); 若服务器实测因参考/kernel 数值
    路径差异达不到, 可用 MLA_MAXLOG_TOL / MLA_LSE_TOL / MLA_OUT_TOL 放宽。
    """
    assert out.dtype == torch.bfloat16 and out.shape == (seq_len, NUM_HEADS, HEAD_DIM), out.shape
    assert max_logits.dtype == torch.float32 and max_logits.shape == (seq_len, NUM_HEADS)
    assert lse.dtype == torch.float32 and lse.shape == (seq_len, NUM_HEADS)
    torch.testing.assert_close(out.float().cpu(), expected_out.float(), rtol=SPEC_OUT_TOL, atol=SPEC_OUT_TOL)
    torch.testing.assert_close(max_logits.cpu(), expected_max, rtol=SPEC_MAXLOG_TOL, atol=SPEC_MAXLOG_TOL)
    torch.testing.assert_close(lse.cpu(), expected_lse, rtol=SPEC_LSE_TOL, atol=SPEC_LSE_TOL)


@pytest.mark.parametrize("cfg", PREFILL_CASES, ids=PREFILL_IDS)
def test_mla_prefill_correctness(cfg, npu_device):
    """Prefill 正确性: flash_mla_sparse_fwd vs CPU FP32 参考 (用户泛化规格).

    判据 (用户): O@1.6e-2, max_logits@1e-5, lse@1e-5 (_check_prefill_spec)。
    """
    q, kv, indices, _ = make_prefill_inputs(cfg["seq_len"], cfg["kv_len"], cfg["index_width"])
    attn_sink = make_sink(enabled=cfg.get("sink"))
    expected_out, expected_max, expected_lse = reference_prefill(q, kv, indices, attn_sink=attn_sink)
    q, kv, indices = (tensor.to(npu_device) for tensor in (q, kv, indices))
    if attn_sink is not None:
        attn_sink = attn_sink.to(npu_device)
    out, max_logits, lse = flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, attn_sink=attn_sink)
    torch.npu.synchronize()
    _check_prefill_spec(out, max_logits, lse, expected_out, expected_max, expected_lse, cfg["seq_len"])
    print(f"[correctness] {_prefill_id(cfg)} PASS (O@{SPEC_OUT_TOL:g}, max@{SPEC_MAXLOG_TOL:g}, lse@{SPEC_LSE_TOL:g})")


def test_mla_prefill_variable_lengths(npu_device):
    """Prefill 契约回归 (规格外小 shape): topk_length 限制前缀, 零长度行全零 + -inf max + +inf lse (上游同名回归)."""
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
    """Prefill 契约回归 (规格外小 shape): 全部索引无效 → 输出全零 (上游同名回归)."""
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
    """用户 decode 精度判据: O rtol=atol=1.6e-2, lse rtol=atol=1e-5 (仅 O/lse 两项).

    flash_mla_with_kvcache 输出契约为 O + lse, 无 max_logits;
    lse 判据较严 (上游口径 3e-2), 服务器实测达不到时可用 MLA_LSE_TOL 放宽。
    """
    assert out.dtype == torch.bfloat16, out.dtype
    assert out.shape == (batch, 1, NUM_HEADS, HEAD_DIM), out.shape
    assert lse.dtype == torch.float32 and lse.shape == (batch, NUM_HEADS, 1), lse.shape
    torch.testing.assert_close(out.float().cpu(), expected_out.float(), rtol=SPEC_OUT_TOL, atol=SPEC_OUT_TOL)
    torch.testing.assert_close(lse.cpu(), expected_lse, rtol=SPEC_LSE_TOL, atol=SPEC_LSE_TOL)


@pytest.mark.parametrize("cfg", DECODE_CASES, ids=DECODE_IDS)
def test_mla_decode_correctness(cfg, npu_device):
    """Decode 正确性: flash_mla_with_kvcache vs CPU FP32 参考 (含 FP8 反量化).

    用户泛化规格 (Sq=1 + FP8 paged): B∈[1,128], T∈[2048,8192],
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
    print(f"[correctness] {_decode_id(cfg)} PASS (O@{SPEC_OUT_TOL:g}, lse@{SPEC_LSE_TOL:g})")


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

def _bench_us(fn):
    from tilelang.profiler import do_bench

    backend = os.environ.get("MLA_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, backend=backend, _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


def _rounds_us(fn):
    """PERF_ROUNDS 全局变量控制多轮 do_bench 取中位数 (默认 1 轮 = 上游口径)。

    中间轮输出 '[perf] round i/N' (不带 [perf][tilelang] 前缀, 不影响汇总解析);
    最终中位数由调用方打印为 [perf][tilelang] 行 —— 汇总表以中位数为准。
    """
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for r in range(rounds):
        us = _bench_us(fn)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {r + 1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


@pytest.mark.parametrize("cfg", PREFILL_PERF + PREFILL_PERF_CASES,
                         ids=PREFILL_PERF_IDS + PREFILL_PERFONLY_IDS)
def test_mla_prefill_perf(cfg, npu_device):
    """Prefill 性能: tilelang 耗时 (us, 3 位小数) + TFLOPS.

    含 PREFILL_PERF_CASES 专用大 sq 表 (sq 上界 64k; 逐行 CPU 参考耗时过大,
    不做数值对比, 仅计时)。
    """
    # perf 输入与 baseline (test_mla_baseline.py) 完全一致: 无 -1 全有效随机
    # indices + 同 seed 20260808 —— ops 的 cmp_topk_length 语义要求有效索引为
    # 前缀, 主测试 perf 换用满载无 -1 口径后 [perf][tilelang] 数字可与 baseline
    # 直接对齐; correctness 的 -1 契约覆盖由 correctness 用例 (make_prefill_inputs)
    # 承担
    g = torch.Generator().manual_seed(20260808)
    q = torch.randn(cfg["seq_len"], NUM_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    kv = torch.randn(cfg["kv_len"], 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    indices = torch.randint(0, cfg["kv_len"], (cfg["seq_len"], 1, cfg["index_width"]), generator=g, dtype=torch.int32)
    q, kv, indices = (tensor.to(npu_device) for tensor in (q, kv, indices))
    # perf 口径统一带 sink (baseline 的 ops 侧强制 sinks 必传, tilelang 侧镜像
    # 同款 sink —— sink 只影响 softmax 分母一项, 但为数字严格对齐统一启用)
    attn_sink = make_sink(enabled=True).to(npu_device)
    flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, attn_sink=attn_sink)
    torch.npu.synchronize()

    us = _rounds_us(lambda: flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, attn_sink=attn_sink, validate_values=False))
    flops = 4.0 * cfg["seq_len"] * NUM_HEADS * cfg["index_width"] * HEAD_DIM
    tflops = flops / (us * 1e-6) / 1e12
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] {_prefill_id(cfg)}: {us:.3f} us | {tflops:.1f} TFLOPS{suffix}")
    assert us > 0


@pytest.mark.parametrize("cfg", DECODE_PERF, ids=DECODE_PERF_IDS)
def test_mla_decode_perf(cfg, npu_device):
    """Decode 性能: tilelang 耗时 (us, 3 位小数) + useful TFLOPS."""
    q, cache, indices, _ = make_decode_inputs(cfg["batch"], cfg["index_width"], tokens=cfg["tokens"], page_size=cfg["page_size"])
    q, cache, indices = (tensor.to(npu_device) for tensor in (q, cache, indices))
    # perf 口径统一带 sink (baseline 的 ops 侧强制 sinks 必传, 镜像同款)
    attn_sink = make_sink(enabled=True).to(npu_device)
    cache = cache.view(_CACHE_DTYPE_MAP[cfg.get("cache_dtype", "uint8")])
    metadata, _ = get_mla_metadata()
    flash_mla_with_kvcache(q, cache, None, None, HEAD_DIM, metadata, indices=indices, attn_sink=attn_sink)
    torch.npu.synchronize()

    def _call():
        return flash_mla_with_kvcache(q, cache, None, None, HEAD_DIM, metadata, indices=indices, attn_sink=attn_sink, validate_values=False)

    us = _rounds_us(_call)
    flops = 4.0 * cfg["batch"] * NUM_HEADS * cfg["index_width"] * HEAD_DIM
    tflops = flops / (us * 1e-6) / 1e12
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] {_decode_id(cfg)}: {us:.3f} us | {tflops:.1f} useful TFLOPS{suffix}")
    assert us > 0
