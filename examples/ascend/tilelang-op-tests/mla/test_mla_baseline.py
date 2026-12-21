# -*- coding: utf-8 -*-
"""MLA 性能基准: tilelang prefill/decode vs ops-transformer sparse_flash_mla.

对标算子: cann_ops_transformer (或 cann_ops_transformer_custom).ops.sparse_flash_mla
          (AscendC SparseFlashMla) + 前置 sparse_flash_mla_metadata
调用方式参照 ops-transformer attention/sparse_flash_mla 的 torch_extension。

依赖: 服务器需安装 cann_ops_transformer (或 cann_ops_transformer_custom) 包
      (Ascend 950PR/950DT; 不支持平台/版本调用报错时统一优雅 skip)。

对标口径 (用户规格):
    [prefill] tilelang flash_mla_sparse_fwd vs ops sparse_flash_mla (同 BF16 输入):
        双侧同一份 Q [Sq,64,512] / KV [Skv,1,512] BF16 / indices [Sq,1,T] int32
        (TND 形态零布局转换); indices 为"无 -1 全有效"随机索引 (双侧共用) ——
        ops 的 cmp_topk_length 语义要求有效索引为前缀 (官方 -1 仅在尾部),
        散布 -1 会触发 ops mask=0 路径 aicore 越界 (mla/ops_probe.py 探测结论);
        ops 侧 CSA 场景要求 has_ori_kv=True: 附 128-token 占位滑窗 KV
        (ori_mask_mode=4 + win, 计算量相对 cmp 侧可忽略), 真实稀疏 KV 走
        cmp 侧 (cmp_kv = 全量 KV, ratio=1, mask=0 全量可见, K=T 对齐计算量);
        metadata 计时外生成; do_bench(msprof_detail, 30/100)。
    [decode] tilelang flash_mla_with_kvcache vs ops sparse_flash_mla
        (ops 侧反量化预处理计入时间, 用户口径: 标杆不支持 FP8 KV):
        tilelang 直接消费 FP8 cache [Nc,P,1,528] (规格 is_fp8_kvcache=True);
        ops 计时内 = FP8 反量化 (dequantize → [tokens,512] BF16)
                    + B>1 的 BSND 布局复制 ([B,tokens,1,512])
                    + sparse_flash_mla 主算子 (BSND + seqused 三件套 + metadata,
                      同样附 128-token ori 占位滑窗 KV; indices 同样无 -1);
        同一份 q [B,1,64,512] BF16 / indices [B,1,T] int32。
    ratio = ops_ms / tilelang_ms, > 1 表示 tilelang 更快 (用户要求 > 1.0x)。
    ops 侧调用失败时打印完整错误后优雅 skip (便于按实际版本调整参数)。

已知现象 (2026-12-05 实测, PERF_ROUNDS=5): prefill 大 shape (sq>=16384) 的
[perf][tilelang] 比主测试 perf 高 27%~42% —— A/B 交替中 ops 侧大 shape 计时
(每轮 20s 级重负载 + 反量化) 使 NPU 进入降频态, 紧随其后的 tl 轮次变慢;
小 shape 与 decode 无此效应 (0~1.3%)。这不是配置不一致 (输入/调用/计时管线
已逐项核对一致), 而是交替测量与连续测量的热状态语义差异; ratio 语义不受
影响 (双侧同热状态分布)。与主测试数字严格对齐需牺牲 A/B 公平性, 暂不调整。

用法:
    pytest mla/test_mla_baseline.py -v -s
    PERF_ROUNDS=3 pytest mla/test_mla_baseline.py -v -s   # 全局多轮 (优先于 MLA_GBSA_ROUNDS)
    PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest mla/test_mla_baseline.py -v -s   # 全局验收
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
    from example_prefill import (
        NUM_HEADS,
        HEAD_DIM,
        SM_SCALE,
        make_sink,
    )
    from example_decode import (
        dequantize_records,
        pack_fp8_pages,
    )
    from mla_prefill import flash_mla_sparse_fwd
    from mla_decode import flash_mla_with_kvcache, get_mla_metadata
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

OPS_WARMUP = 30
OPS_REPEAT = 100

# prefill 基准点 (用户规格: Sq∈[1,64k], Skv∈[2048,1M], T∈[2048,8192]):
# ops 侧 TND 零布局转换; 内存峰值 (q+kv+indices) 上界点 ~5.8GB。
PREFILL_BASELINE_CASES = [
    dict(seq_len=1, kv_len=2048, index_width=2048),          # Sq/Skv/T 下界 smoke
    dict(seq_len=1024, kv_len=8192, index_width=8192),       # 中, T 上界
    dict(seq_len=4096, kv_len=65536, index_width=4096),
    dict(seq_len=16384, kv_len=262144, index_width=8192),
    dict(seq_len=65536, kv_len=1048576, index_width=2048),   # Sq/Skv 上界 (全上界)
]
PREFILL_BASELINE_IDS = [
    f"mla_pf_b{c['seq_len']}_kv{c['kv_len']}_t{c['index_width']}".lower()
    for c in PREFILL_BASELINE_CASES
]

# decode 基准点 (用户规格: B∈[1,128], T∈[2048,8192], tokens=Nc*P<1M 整除 1M):
# ops 侧计时内含 FP8 反量化 + B>1 的 BSND 复制, 峰值内存 ≤ ~2GB。
DECODE_BASELINE_CASES = [
    dict(batch=1, index_width=8192, tokens=524288, page_size=64),   # 单请求 T/tokens 上界
    dict(batch=4, index_width=4096, tokens=262144, page_size=64),
    dict(batch=8, index_width=2048, tokens=131072, page_size=64),
    dict(batch=32, index_width=8192, tokens=65536, page_size=64),   # 高并发大 T
    dict(batch=128, index_width=2048, tokens=16384, page_size=64),  # B 上界
]
DECODE_BASELINE_IDS = [
    f"mla_dc_b{c['batch']}_t{c['index_width']}_tok{c['tokens']}_p{c['page_size']}".lower()
    for c in DECODE_BASELINE_CASES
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


def _bench_us(fn):
    from tilelang.profiler import do_bench

    backend = os.environ.get("MLA_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, backend=backend, _n_warmup=OPS_WARMUP, _n_repeat=OPS_REPEAT)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


def _compare_report(tl_us, ops_us, tag, extra=""):
    ratio = ops_us / tl_us if tl_us > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops faster"
    print(f"[perf][tilelang] {tag}: {tl_us:.3f} us")
    print(f"[perf][ops]      {tag}: {ops_us:.3f} us{extra}")
    print(f"[perf][compare]  {tag}: ops / tilelang = {ratio:.2f}x ({verdict})")
    return ratio


def _run_rounds(tl_fn, ops_fn, tag):
    """多轮 A/B 交替计时 (中位数), 返回 (tl_us, ops_us, ratio)."""
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or os.environ.get("MLA_GBSA_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tl_fn)
            ops_us = _bench_us(ops_fn)
        else:
            ops_us = _bench_us(ops_fn)
            tl_us = _bench_us(tl_fn)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | ratio {ops_us/tl_us:.2f}x")
    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    return tl, ops, ops / tl if tl > 0 else float("inf")


def _npu_healthy(device):
    """轻量 NPU 健康检查 (前序用例 aicore 异常会损坏设备状态, 避免连锁 FAILED)."""
    try:
        torch.zeros(8, device=device).add_(1)
        torch.npu.synchronize()
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu", torch.npu.current_device())


# ---------------------------------------------------------------------------
# Prefill 基准: tilelang flash_mla_sparse_fwd vs ops sparse_flash_mla (同 BF16, TND)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", PREFILL_BASELINE_CASES, ids=PREFILL_BASELINE_IDS)
def test_mla_prefill_perf_vs_ops(cfg, npu_device):
    """MLA prefill 性能: tilelang vs ops sparse_flash_mla (同 BF16 输入, TND).

    ratio = ops_ms / tilelang_ms, > 1 表示 tilelang 更快 (用户要求 > 1.0x)。
    """
    if os.environ.get("MLA_GBSA_BASELINE", "1") == "0":
        pytest.skip("MLA_GBSA_BASELINE=0")
    try:
        sparse_flash_mla, sparse_flash_mla_metadata = _load_sparse_flash_mla()
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer: {exc}")

    seq_len, kv_len = cfg["seq_len"], cfg["kv_len"]
    index_width = cfg["index_width"]
    tag = f"mla_pf_b{seq_len}_kv{kv_len}_t{index_width}".lower()
    if not _npu_healthy(npu_device):
        pytest.skip("NPU 设备处于错误状态 (前序用例 aicore 异常; 重启 pytest 会话重跑)")
    print(f"\n[baseline] {tag}: Sq={seq_len}, Skv={kv_len}, T={index_width}, H=64, D=512 (prefill spec)")

    # 双侧同一份 BF16 输入 (TND 形态与 tilelang 输入一致, 零布局转换)。
    # indices 双侧共用一份"无 -1 全有效"随机索引 (ops 的 cmp_topk_length 语义
    # 要求有效索引为前缀, 官方 -1 仅出现在尾部; make_prefill_inputs 的 ::32=-1
    # 散布无效位会触发 ops mask=0 路径 aicore 越界, 见 mla/ops_probe.py 探测结论)
    g = torch.Generator().manual_seed(20260808)
    q = torch.randn(seq_len, NUM_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    kv = torch.randn(kv_len, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    indices = torch.randint(0, kv_len, (seq_len, 1, index_width), generator=g, dtype=torch.int32)
    q, kv, indices = (tensor.to(npu_device) for tensor in (q, kv, indices))

    # ops 侧 CSA 场景要求 has_ori_kv=True (官方 paramset 三场景均传 ori):
    # 给一个占位滑窗 KV (128 token, 计算量相对 cmp 侧可忽略), 真实稀疏 KV 走 cmp 侧
    ori_len = 128
    ori_kv = (torch.randn(ori_len, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16) * 0.1).to(npu_device)

    # 主算子要求 sinks 必传 (EZ0037): 双侧同一份 [64] FP32 权重 (对应 attn_sink)
    sink = make_sink(enabled=True).to(npu_device)

    # tilelang 侧
    def tl_fn():
        return flash_mla_sparse_fwd(q, kv, indices, SM_SCALE, attn_sink=sink, validate_values=False)

    # ops 侧: TND 布局 + metadata 两段调用 (计时外生成)
    # 注: cmp_mask_mode=0 且 cmp_topk!=0 时 cmp_topk_length 必传 (EZ0037),
    # 表示每个 query 的 cmp 索引有效前缀长度 (全量 T)
    try:
        cu_q = torch.tensor([0, seq_len], dtype=torch.int32, device=npu_device)
        cu_ori = torch.tensor([0, ori_len], dtype=torch.int32, device=npu_device)
        cu_cmp = torch.tensor([0, kv_len], dtype=torch.int32, device=npu_device)
        cmp_topk_length = torch.full((seq_len, 1), index_width, dtype=torch.int32, device=npu_device)
        ops_metadata = sparse_flash_mla_metadata(
            NUM_HEADS, 1, HEAD_DIM,
            cu_seqlens_q=cu_q,
            cu_seqlens_ori_kv=cu_ori,
            cu_seqlens_cmp_kv=cu_cmp,
            cmp_topk_length=cmp_topk_length,
            max_seqlen_q=seq_len,
            max_seqlen_ori_kv=ori_len,
            max_seqlen_cmp_kv=kv_len,
            ori_topk=0,
            cmp_topk=index_width,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            has_ori_kv=True,
            has_cmp_kv=True,
        )
    except Exception as exc:  # noqa: BLE001 - 打印完整错误后优雅 skip
        print(f"[ops][error] sparse_flash_mla_metadata 完整错误:\n{exc}")
        pytest.skip("sparse_flash_mla_metadata 运行失败 (详见上方完整错误)")

    def ops_fn():
        return sparse_flash_mla(
            q,
            ori_kv=ori_kv,
            cmp_kv=kv,
            cmp_sparse_indices=indices,
            cmp_topk_length=cmp_topk_length,
            cu_seqlens_q=cu_q,
            cu_seqlens_ori_kv=cu_ori,
            cu_seqlens_cmp_kv=cu_cmp,
            sinks=sink,
            metadata=ops_metadata,
            softmax_scale=SM_SCALE,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            return_softmax_lse=False,
        )

    try:
        tl_fn()
        ops_fn()
        torch.npu.synchronize()
    except Exception as exc:  # noqa: BLE001 - 打印完整错误后优雅 skip
        print(f"[ops][error] sparse_flash_mla 完整错误:\n{exc}")
        pytest.skip("sparse_flash_mla 运行失败 (详见上方完整错误)")

    tl, ops, ratio = _run_rounds(tl_fn, ops_fn, tag)
    flops = 4.0 * seq_len * NUM_HEADS * index_width * HEAD_DIM
    print(f"[perf][tilelang] {tag}: {tl:.3f} us | {flops / (tl * 1e-6) / 1e12:.1f} TFLOPS")
    _compare_report(tl, ops, tag)

    assert tl > 0 and ops > 0
    if (os.environ.get("PERF_ASSERT_FASTER") or os.environ.get("MLA_GBSA_ASSERT_FASTER", "0")) == "1":
        assert ratio > 1.0, f"tilelang MLA prefill 未优于 ops: ratio={ratio:.2f}x"


# ---------------------------------------------------------------------------
# Decode 基准: tilelang flash_mla_with_kvcache vs ops sparse_flash_mla
# (ops 侧反量化预处理计入时间, 用户口径)
# ---------------------------------------------------------------------------

def _make_decode_inputs(batch, index_width, tokens, page_size, device, seed=88888888):
    """生成规格输入 (tilelang 侧直接消费 FP8 cache, ops 侧计时内反量化).

    返回 (q_d, cache_u8, idx_d): q [B,1,64,512] BF16 与 indices [B,1,T]
    int32 双侧共用; cache [Nc,P,1,528] uint8 (同源 kv 量化打包)。
    """
    g = torch.Generator().manual_seed(seed)
    kv = torch.randn(tokens, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    cache = pack_fp8_pages(kv, page_size)
    q = torch.randn(batch, 1, NUM_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    indices = torch.randint(0, tokens, (batch, 1, index_width), generator=g, dtype=torch.int32)
    q_d = q.to(device)
    cache_u8 = cache.to(device).view(torch.uint8)
    idx_d = indices.to(device)
    return q_d, cache_u8, idx_d


@pytest.mark.parametrize("cfg", DECODE_BASELINE_CASES, ids=DECODE_BASELINE_IDS)
def test_mla_decode_perf_vs_ops(cfg, npu_device):
    """MLA decode (Sq=1 FP8 paged) 性能: tilelang vs ops sparse_flash_mla.

    ops 侧反量化预处理计入时间 (标杆算子不支持 FP8 KV, 用户口径):
    计时内 = FP8 反量化 + B>1 的 BSND 布局复制 + 主算子;
    ratio = ops_ms / tilelang_ms, > 1 表示 tilelang 更快 (用户要求 > 1.0x)。
    """
    if os.environ.get("MLA_GBSA_BASELINE", "1") == "0":
        pytest.skip("MLA_GBSA_BASELINE=0")
    try:
        sparse_flash_mla, sparse_flash_mla_metadata = _load_sparse_flash_mla()
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer: {exc}")

    batch, index_width = cfg["batch"], cfg["index_width"]
    tokens, page_size = cfg["tokens"], cfg["page_size"]
    tag = f"mla_dc_b{batch}_t{index_width}_tok{tokens}_p{page_size}".lower()
    if not _npu_healthy(npu_device):
        pytest.skip("NPU 设备处于错误状态 (前序用例 aicore 异常; 重启 pytest 会话重跑)")
    print(f"\n[baseline] {tag}: B={batch}, T={index_width}, tokens={tokens}, P={page_size}, "
          f"H=64, D=512, Sq=1 (decode spec; ops 侧含 FP8 反量化)")

    # 同源输入: 双侧共用 q / indices / FP8 cache (tilelang 直接消费)
    q_d, cache_u8, idx_d = _make_decode_inputs(batch, index_width, tokens, page_size, npu_device)

    # ops 侧 CSA 场景要求 has_ori_kv=True (官方 paramset 三场景均传 ori):
    # 给一个占位滑窗 KV (128 token, 计算量相对 cmp 侧可忽略), 真实稀疏 KV 走 cmp 侧
    ori_len = 128
    g = torch.Generator().manual_seed(20260808)
    ori_kv = (torch.randn(1, ori_len, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16) * 0.1)
    ori_kv = ori_kv.to(npu_device).expand(batch, ori_len, 1, HEAD_DIM).contiguous()

    # 主算子要求 sinks 必传 (EZ0037): 双侧同一份 [64] FP32 权重 (对应 attn_sink)
    sink = make_sink(enabled=True).to(npu_device)

    # tilelang 侧: metadata 一次 + 计时内主算子 (直接消费 FP8 cache)
    tl_metadata, _ = get_mla_metadata()

    def tl_fn():
        return flash_mla_with_kvcache(
            q_d, cache_u8, None, None, HEAD_DIM, tl_metadata,
            num_splits=None, softmax_scale=SM_SCALE, causal=False, is_fp8_kvcache=True,
            indices=idx_d, attn_sink=sink, validate_values=False,
        )

    # ops 侧: metadata 两段调用 (BSND 布局, 计时外生成; 镜像官方 BSND CSA 用
    # seqused_q/seqused_ori_kv/seqused_cmp_kv 三件套)
    # 注: cmp_mask_mode=0 且 cmp_topk!=0 时 cmp_topk_length 必传 (EZ0037),
    # 表示每个 query 的 cmp 索引有效前缀长度 (全量 T)
    try:
        seqused_q = torch.full((batch,), 1, dtype=torch.int32, device=npu_device)
        seqused_ori = torch.full((batch,), ori_len, dtype=torch.int32, device=npu_device)
        seqused_cmp = torch.full((batch,), tokens, dtype=torch.int32, device=npu_device)
        cmp_topk_length = torch.full((batch, 1, 1), index_width, dtype=torch.int32, device=npu_device)
        ops_metadata = sparse_flash_mla_metadata(
            NUM_HEADS, 1, HEAD_DIM,
            seqused_q=seqused_q,
            seqused_ori_kv=seqused_ori,
            seqused_cmp_kv=seqused_cmp,
            cmp_topk_length=cmp_topk_length,
            batch_size=batch,
            max_seqlen_q=1,
            max_seqlen_ori_kv=ori_len,
            max_seqlen_cmp_kv=tokens,
            ori_topk=0,
            cmp_topk=index_width,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="BSND",
            layout_kv="BSND",
            has_ori_kv=True,
            has_cmp_kv=True,
        )
    except Exception as exc:  # noqa: BLE001 - 打印完整错误后优雅 skip
        print(f"[ops][error] sparse_flash_mla_metadata 完整错误:\n{exc}")
        pytest.skip("sparse_flash_mla_metadata 运行失败 (详见上方完整错误)")

    ops_indices = idx_d.view(batch, 1, 1, index_width)

    def ops_fn():
        # 反量化预处理计入时间 (用户口径): FP8 cache → BF16 [tokens,512],
        # B>1 时再复制成 BSND [B,tokens,1,512] (标杆不支持 FP8/共享 cache)
        kv_bf16 = dequantize_records(cache_u8)
        cmp_kv = kv_bf16.view(1, tokens, 1, HEAD_DIM)
        if batch > 1:
            cmp_kv = cmp_kv.expand(batch, tokens, 1, HEAD_DIM).contiguous()
        return sparse_flash_mla(
            q_d,
            ori_kv=ori_kv,
            cmp_kv=cmp_kv,
            cmp_sparse_indices=ops_indices,
            cmp_topk_length=cmp_topk_length,
            seqused_q=seqused_q,
            seqused_ori_kv=seqused_ori,
            seqused_cmp_kv=seqused_cmp,
            sinks=sink,
            metadata=ops_metadata,
            softmax_scale=SM_SCALE,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="BSND",
            layout_kv="BSND",
            return_softmax_lse=False,
        )

    try:
        tl_fn()
        ops_fn()
        torch.npu.synchronize()
    except Exception as exc:  # noqa: BLE001 - 打印完整错误后优雅 skip
        print(f"[ops][error] sparse_flash_mla 完整错误:\n{exc}")
        pytest.skip("sparse_flash_mla 运行失败 (详见上方完整错误)")

    tl, ops, ratio = _run_rounds(tl_fn, ops_fn, tag)
    flops = 4.0 * batch * NUM_HEADS * index_width * HEAD_DIM
    print(f"[perf][tilelang] {tag}: {tl:.3f} us | {flops / (tl * 1e-6) / 1e12:.1f} useful TFLOPS")
    _compare_report(tl, ops, tag, extra=" (含反量化)")

    assert tl > 0 and ops > 0
    if (os.environ.get("PERF_ASSERT_FASTER") or os.environ.get("MLA_GBSA_ASSERT_FASTER", "0")) == "1":
        assert ratio > 1.0, f"tilelang MLA decode 未优于 ops (含反量化): ratio={ratio:.2f}x"
