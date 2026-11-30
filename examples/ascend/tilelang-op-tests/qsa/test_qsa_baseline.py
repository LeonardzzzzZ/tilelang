# -*- coding: utf-8 -*-
"""QSA 性能基准: tilelang QSA kernel vs ops-transformer GBSA (generic_block_sparse_attention).

对标算子 (cann/ops-transformer, master):
    - 主算子:    attention/generic_block_sparse_attention
    - 配套参数:  attention/generic_block_sparse_attention_metadata (前置 metadata 生成)
    调用方式参照上游 compare_gbsa.py (voidLitchi fork, qsa-exp-test)。

依赖
    - cann_ops_transformer 包; 未安装时用例优雅 skip, 不影响 qsa/test_qsa.py 主套件。

对标口径 (Qwen packed 契约, 双侧相同输入)
    - 输入: test_qsa.make_inputs 生成 Q [T,24,256] / K/V [kv,2,256] / indices [T,2176]
      (每行按 4-token 物理槽位选取 block, 与 upstream compare_gbsa 的 4-token 稀疏单元一致);
    - QSA 侧被计时 callable = kernel(pad_q_heads + split_indices 均在计时外), kernel
      物理视图 Q [T,2,16,256] / K/V [padded_kv,2,256];
    - GBSA 侧被计时 callable = metadata 生成 + 主算子调用 (上游 compare_gbsa 完整调用链,
      block_shape=[1,4], layout TND, mask_mode=0, quant_mode=0, softmax_precision=1);
    - ratio = GBSA 时延 / TileLang 时延, > 1 表示 tilelang 更快;
    - 计时 backend 由环境变量 QSA_GBSA_BACKEND 控制 (默认 msprof, 两侧一致;
      上游 compare_gbsa.py 口径 10 预热 / 20 重复)。

用法
    pytest qsa/test_qsa_baseline.py -v -s               # 全部基准点 (单轮快验)
    QSA_GBSA_ROUNDS=3 pytest qsa/test_qsa_baseline.py -v -s   # 多轮 (中位数+范围, 交替顺序)
    QSA_GBSA_ASSERT_FASTER=1 QSA_GBSA_ROUNDS=3 pytest ...    # 验收模式: 断言 tilelang 更快
    QSA_GBSA_BASELINE=0 pytest qsa/test_qsa_baseline.py -v   # 强制跳过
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
    import tilelang  # noqa: F401
    from kernel import HEAD_DIM, LOGICAL_TOP_K, NUM_HEADS, NUM_KV_HEADS, PHYSICAL_TOP_K
    from test_qsa import (
        _prepare_inputs,
        build_qsa_kernel,
        make_inputs,
    )
except Exception:  # test_qsa 自身依赖缺失时会抛 Skipped, 此处透传 (与 dsa 基准一致)
    raise

# 上游 compare_gbsa.py 口径
GBSA_WARMUP = 10
GBSA_REPEAT = 20
# tilelang 侧口径 (test_qsa.py 性能用例: 30 预热 / 20 重复, msprof)
TL_WARMUP = 30
TL_REPEAT = 20

# 基准点: (tokens, kv) packed 契约, 覆盖 小/decode/prefill/大
QSA_BASELINE_CASES = [
    dict(tokens=16, kv=2048),       # 小 (上游 C 系列小 shape)
    dict(tokens=128, kv=65536),     # decode 契约
    dict(tokens=4096, kv=32768),    # prefill 契约 (上游默认)
    dict(tokens=32768, kv=262144),  # 大 prefill
]


def _baseline_id(cfg: dict) -> str:
    return f"qsa_gbsa_t{cfg['tokens']}_kv{cfg['kv']}".lower()


BASELINE_IDS = [_baseline_id(c) for c in QSA_BASELINE_CASES]


def _indices_to_gbsa_lists(indices, num_heads=NUM_KV_HEADS):
    """QSA 4-token 物理槽位索引 -> GBSA pattern-4 的 (lists, sizes).

    QSA gen_indices: 每行前 n*4 个槽位按升序 block 填充 (block*4+offset, block 为
    KV 4-token 块号), 其余槽位 -1。故块头位于槽位 0,4,8,...:
        lists [KV_N, T, maxBlocks] int32 (每行前 count 个为升序唯一块号, 其余 -1)
        sizes [KV_N, T] int32
    GBSA 契约: 有效索引非负、严格升序、不重复, 位于每行前 count 个位置。
    """
    starts = indices[:, 0::4].clone()                 # [T, 544] 每块起始槽 (值 = block*4)
    starts = starts[:, : LOGICAL_TOP_K // 4]          # 容量收窄到逻辑块数 (512)
    starts = starts // 4                              # block 号 (-1 保持 -1)
    valid = starts >= 0
    counts = valid.sum(dim=-1).to(torch.int32)        # [T]
    lists = torch.where(valid, starts, torch.full_like(starts, -1)).to(torch.int32)
    lists = lists.unsqueeze(0).expand(num_heads, -1, -1).contiguous()
    sizes = counts.unsqueeze(0).expand(num_heads, -1).contiguous()
    return lists, sizes


def _make_gbsa_call(ops, q, k, v, lists, sizes, tokens, kv):
    """构造 GBSA 完整调用 (metadata + 主算子), 作为被计时的 callable (TND, block=[1,4])."""
    device = q.device
    cu_seqlens_q = torch.arange(2, device=device, dtype=torch.int64) * tokens
    cu_seqlens_kv = torch.arange(2, device=device, dtype=torch.int64) * kv
    block_shape = [1, 4]  # Q 块 1 token / KV 块 4 token, 对齐 QSA 4-token 稀疏单元
    common = dict(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        layout_q="TND",
        layout_kv="TND",
        layout_sparse_pattern=4,
        mask_mode=0,          # 非 causal (QSA 参考为全量 block 稀疏注意力)
        quant_mode=0,         # BF16
        softmax_precision=1,
        residual_block_mode=0,
        is_consistent_topk=False,
    )

    def call():
        metadata = ops.generic_block_sparse_attention_metadata(
            lists, sizes, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM, block_shape,
            max_seqlen_q=tokens, max_seqlen_kv=kv, **common,
        )
        out, _ = ops.generic_block_sparse_attention(
            q, k, v, lists, sizes, block_shape,
            metadata=metadata,
            softmax_scale=HEAD_DIM ** -0.5,
            return_softmax_lse=False,
            **common,
        )
        return out  # TND (T, NUM_HEADS, HEAD_DIM)

    return call


def _bench_us(fn, backend, warmup, repeat):
    """do_bench 计时, 返回微秒 (兼容 msprof 的 float 与 msprof_detail 的统计对象)."""
    from tilelang.profiler import do_bench

    prof = do_bench(fn, backend=backend, _n_warmup=warmup, _n_repeat=repeat)
    us = (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000.0
    return us


def _ref_rows(q, k, v, indices, rows):
    """FP32 golden, 只计算给定的 query 行 (ref_sparse_gqa 的按行采样版)."""
    import torch

    group = NUM_HEADS // NUM_KV_HEADS
    qf = q.float().view(q.shape[0], NUM_KV_HEADS, group, HEAD_DIM)
    out = torch.empty((len(rows), NUM_HEADS, HEAD_DIM), dtype=torch.float32, device=q.device)
    for out_pos, row in enumerate(rows):
        ids = indices[row][indices[row] >= 0].long()
        if ids.numel() == 0:
            out[out_pos].zero_()
            continue
        scores = torch.einsum("hgd,nhd->hgn", qf[row], k[ids].float()) * (HEAD_DIM**-0.5)
        probs = scores.softmax(dim=-1)
        out[out_pos] = torch.einsum("hgn,nhd->hgd", probs, v[ids].float())
    return out.reshape(len(rows), NUM_HEADS, HEAD_DIM)


def _sample_rows(tokens, limit=64, samples=16):
    """tokens <= limit 时全量比对, 否则均匀采样 samples 行 (对齐 dsa 基准大 shape 口径)."""
    if tokens <= limit:
        return list(range(tokens))
    return torch.linspace(0, tokens - 1, samples).long().unique().tolist()


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_op_timeout_ms(30000)
    return torch.device("npu")


@pytest.mark.parametrize("cfg", QSA_BASELINE_CASES, ids=BASELINE_IDS)
def test_qsa_perf_vs_gbsa(cfg, npu_device):
    """QSA 性能基准: tilelang kernel vs GBSA 完整调用链 (metadata + 主算子).

    双侧相同输入 (make_inputs, 同 seed); ratio = GBSA / TileLang, > 1 表示 tilelang 更快。
    """
    if os.environ.get("QSA_GBSA_BASELINE", "1") == "0":
        pytest.skip("QSA_GBSA_BASELINE=0, 跳过 GBSA 性能基准")
    try:
        import cann_ops_transformer
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer, 跳过 GBSA 基准: {exc}")
    ops = getattr(cann_ops_transformer, "ops", cann_ops_transformer)

    tokens, kv = cfg["tokens"], cfg["kv"]
    backend = os.environ.get("QSA_GBSA_BACKEND", "msprof")
    print(
        f"\n[baseline] {_baseline_id(cfg)}: T={tokens}, KV={kv}, "
        f"backend={backend} (GBSA 侧=metadata+主算子, tilelang 侧=kernel)"
    )

    # QSA 侧: 动态 kernel (编译一次, 多 shape 复用)
    kernel = build_qsa_kernel(dict(tokens=16, kv=2048, dynamic=True))
    q, k, v, indices = make_inputs(tokens, kv, seed=0)
    prepared = _prepare_inputs(q, k, v, indices)   # (q_pad [T,2,16,256], k/v_pad, safe, valid)
    torch.npu.synchronize()

    # golden (采样) 与双侧正确性交叉验证
    rows = _sample_rows(tokens)
    expected = _ref_rows(q, k, v, indices, rows)

    qsa_out = kernel(*prepared)
    torch.npu.synchronize()
    qsa_f = qsa_out[:, :, : NUM_HEADS // NUM_KV_HEADS, :].reshape(-1, NUM_HEADS, HEAD_DIM)[rows].float()
    max_abs_qsa = (qsa_f - expected).abs().max().item()
    assert torch.allclose(qsa_f, expected, rtol=1e-2, atol=1e-2), (
        f"tilelang QSA 输出与 golden 不符: max_abs={max_abs_qsa:.4e}"
    )

    lists, sizes = _indices_to_gbsa_lists(indices)
    lists_gpu, sizes_gpu = lists.to(npu_device), sizes.to(npu_device)
    gbsa_call = _make_gbsa_call(ops, q, k, v, lists_gpu, sizes_gpu, tokens, kv)
    gbsa_out = gbsa_call()
    torch.npu.synchronize()
    gbsa_f = gbsa_out.float()[rows]
    max_abs_gbsa = (gbsa_f - expected).abs().max().item()
    assert torch.allclose(gbsa_f, expected, rtol=1e-2, atol=1e-2), (
        f"GBSA 输出与 golden 不符 (适配或调用参数可能有误): max_abs={max_abs_gbsa:.4e}"
    )
    print(
        f"[correctness] tilelang max_abs={max_abs_qsa:.4e} | "
        f"GBSA max_abs={max_abs_gbsa:.4e} (采样 {len(rows)}/{tokens} 行, atol=rtol=1e-2) PASS"
    )

    # 性能对比 (多轮 A/B 交替, 中位数)
    tl_fn = lambda: kernel(*prepared)  # noqa: E731
    rounds = max(1, int(os.environ.get("QSA_GBSA_ROUNDS", 1)))
    tl_times, gbsa_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tl_fn, backend, TL_WARMUP, TL_REPEAT)
            gbsa_us = _bench_us(gbsa_call, backend, GBSA_WARMUP, GBSA_REPEAT)
        else:
            gbsa_us = _bench_us(gbsa_call, backend, GBSA_WARMUP, GBSA_REPEAT)
            tl_us = _bench_us(tl_fn, backend, TL_WARMUP, TL_REPEAT)
        tl_times.append(tl_us)
        gbsa_times.append(gbsa_us)
        if rounds > 1:
            print(
                f"[perf] round {r + 1}/{rounds}: tilelang {tl_us / 1000:.3f} ms | "
                f"GBSA {gbsa_us / 1000:.3f} ms | ratio {gbsa_us / tl_us:.2f}x"
            )

    tl_med = statistics.median(tl_times)
    gbsa_med = statistics.median(gbsa_times)
    ratio = gbsa_med / tl_med if tl_med > 0 else float("inf")
    tl_rng = f" (range {min(tl_times) / 1000:.3f}~{max(tl_times) / 1000:.3f} ms)" if rounds > 1 else ""
    gbsa_rng = f" (range {min(gbsa_times) / 1000:.3f}~{max(gbsa_times) / 1000:.3f} ms)" if rounds > 1 else ""
    useful_flops = 4 * tokens * NUM_HEADS * HEAD_DIM * (LOGICAL_TOP_K // 4) * 4

    print(f"[perf][tilelang] {_baseline_id(cfg)}: {tl_med / 1000:.3f} ms | "
          f"{useful_flops / (tl_med / 1000 / 1000) / 1e12:.1f} useful TFLOPS | 中位数{tl_rng} "
          f"({TL_WARMUP}w/{TL_REPEAT}r)")
    print(f"[perf][gbsa] {_baseline_id(cfg)}: {gbsa_med / 1000:.3f} ms | 中位数{gbsa_rng} "
          f"({GBSA_WARMUP}w/{GBSA_REPEAT}r, 完整调用链)")
    verdict = "tilelang faster" if ratio >= 1 else "GBSA faster"
    print(f"[perf][compare] {_baseline_id(cfg)}: GBSA / TileLang = {ratio:.2f}x ({verdict})")

    assert tl_med > 0 and gbsa_med > 0, "性能计时结果异常 (<= 0 ms)"
    if os.environ.get("QSA_GBSA_ASSERT_FASTER", "0") == "1":
        assert ratio > 1.0, (
            f"tilelang QSA 未优于 GBSA 基准: GBSA/TileLang = {ratio:.2f}x (<= 1.0), "
            f"T={tokens}, KV={kv}"
        )