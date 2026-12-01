# -*- coding: utf-8 -*-
"""QSA 性能基准: tilelang QSA kernel vs ops-transformer GBSA.

对标算子 (cann/ops-transformer, master):
    - 主算子:    attention/generic_block_sparse_attention
    - 配套参数:  attention/generic_block_sparse_attention_metadata
    调用方式参照上游 compare_gbsa.py (voidLitchi fork, qsa-exp-test) 的
    gbsa_runner; 索引生成与 golden 重建同源 selections / check_outputs。

依赖
    - cann_ops_transformer 包; 未安装时用例优雅 skip, 不影响 qsa/test_qsa.py。

基准点 (泛化规格, 全部 requests 形式)
    s_b ∈ [24K, 1M], B ∈ [1, 128], T ∈ [1, 32K], S_kv ∈ [24K, 4,194,301],
    覆盖 单请求 decode / prefill / 等长批量 / 不等长混合 (非 4 对齐起点)。

对标口径
    - 双侧相同输入: Q [T,24,256] / K,V [S_kv,2,256] / 同一批请求 (同 seed);
    - QSA 侧被计时 callable = kernel(split/pad 在计时外), 物理视图 Q [T,2,16,256];
    - GBSA 侧被计时 callable = metadata 生成 + 主算子调用 (上游完整调用链,
      block_shape=[1,4], TND + cu_seqlens, mask_mode=1, softmax_precision=0);
    - 正确性: QSA / GBSA 双向 vs 独立重建 golden (blocks/counts/row_info,
      与上游 check_outputs 一致), 逐元素 rtol=atol=1e-2;
    - ratio = GBSA 时延 / TileLang 时延, > 1 表示 tilelang 更快;
    - 计时 backend 由环境变量 QSA_GBSA_BACKEND 控制 (默认 msprof, 两侧一致;
      上游口径 10 预热 / 20 重复)。

用法
    pytest qsa/test_qsa_baseline.py -v -s                    # 全部基准点
    PERF_ROUNDS=3 pytest qsa/test_qsa_baseline.py -v -s      # 全局多轮 (优先于 QSA_GBSA_ROUNDS)
    PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest ...            # 全局验收 (优先于 QSA_GBSA_ASSERT_FASTER)
    QSA_GBSA_ROUNDS=3 pytest qsa/test_qsa_baseline.py -v -s  # 多轮交替
    QSA_GBSA_ASSERT_FASTER=1 QSA_GBSA_ROUNDS=3 pytest ...    # 验收模式
    QSA_GBSA_BASELINE=0 pytest qsa/test_qsa_baseline.py -v   # 强制跳过
"""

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
    import tilelang  # noqa: F401
    from kernel import HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, PHYSICAL_TOP_K
    from test_qsa import _prepare_inputs, build_qsa_kernel, validate_case
except Exception:  # test_qsa 自身 skip 时抛 Skipped, 此处透传 (与 dsa 基准一致)
    raise

GBSA_WARMUP = 10
GBSA_REPEAT = 20
TL_WARMUP = 30
TL_REPEAT = 20


# 基准点 (requests 形式, 泛化规格范围)
QSA_BASELINE_CASES = [
    ("decode_24k", [(1, 24576)]),
    ("decode_256k", [(1, 262144)]),
    ("decode_1m", [(1, 1048576)]),
    ("decode_b32", [(1, 24577)] * 32),
    ("decode_b128", [(1, 24576)] * 128),
    ("prefill_32k", [(4096, 32768)]),
    ("prefill_256k", [(4096, 262144)]),
    ("prefill_1m", [(4096, 1048576)]),
    ("prefill_t32k", [(32768, 32768)]),
    ("mixed_c03", [(1, 24577), (14, 32770), (15, 65539)]),
    ("mixed_prefill", [(4096, 32768), (2048, 65536), (1024, 131072)]),
    ("over_1m", [(1, 1048576), (2, 1048576), (3, 1048576)]),
]
BASELINE_IDS = ["qsa_gbsa_" + label for label, _ in QSA_BASELINE_CASES]


def selections(requests, seed):
    """多请求 varlen 索引: 返回 (blocks, counts, slots, row_info).

    上游 compare_gbsa.selections 复刻: blocks/counts 为 GBSA 请求内相对块号,
    slots 为 QSA 物理槽位 (绝对 GM 位置), row_info 记录 (start, visible)。
    """
    rng = random.Random(seed)
    total = sum(q for q, _ in requests)
    blocks = torch.full((total, 512), -1, dtype=torch.int32)
    counts = torch.empty(total, dtype=torch.int32)
    slots = torch.full((total, PHYSICAL_TOP_K), -1, dtype=torch.int32)
    row = start = 0
    row_info = []
    lane = torch.arange(4, dtype=torch.int32)
    for q_b, s_b in requests:
        for visible in range(s_b - q_b + 1, s_b + 1):
            n, tail = divmod(visible, 4)
            count = min(512, n)
            selected = torch.tensor(sorted(rng.sample(range(n), count)), dtype=torch.int32)
            blocks[row, :count] = selected
            counts[row] = count
            slots[row, : 4 * count] = (start + 4 * selected[:, None] + lane).flatten()
            slots[row, 4 * count : 4 * count + tail] = start + 4 * n + lane[:tail]
            row_info.append((start, visible))
            row += 1
        start += s_b
    return blocks, counts, slots, row_info


def _expected_rows(q, k, v, blocks, counts, row_info, rows):
    """独立重建 golden (上游 check_outputs 口径), 只算采样行, 返回 FP32 [n,24,256]."""
    group = NUM_HEADS // NUM_KV_HEADS
    lane = torch.arange(4, dtype=torch.int64)
    out = torch.zeros((len(rows), NUM_HEADS, HEAD_DIM), dtype=torch.float32, device=q.device)
    for out_pos, row in enumerate(rows):
        start, visible = row_info[row]
        selected = blocks[row, : int(counts[row])].long()
        ids = torch.cat(
            ((4 * selected[:, None] + lane).flatten(), torch.arange(visible // 4 * 4, visible))
        )
        ids = (start + ids).to(q.device)
        query = q[row].float().reshape(NUM_KV_HEADS, group, HEAD_DIM)
        key = k.index_select(0, ids).float()
        value = v.index_select(0, ids).float()
        scores = torch.einsum("hgd,nhd->hgn", query, key) * (HEAD_DIM**-0.5)
        out[out_pos] = torch.einsum("hgn,nhd->hgd", scores.softmax(-1), value).reshape(
            NUM_HEADS, HEAD_DIM
        )
    return out


def _make_gbsa_call(ops, q, k, v, requests, blocks, counts):
    """构造 GBSA 完整调用 (metadata + 主算子), 作为被计时的 callable.

    与上游 gbsa_runner 一致: TND + cu_seqlens、block_shape=[1,4]、
    mask_mode=1 (causal, 请求内每行 visible 边界)、softmax_precision=0。
    每次调用重建 metadata (算子契约要求与当前调用配对)。
    """
    q_lens, kv_lens = zip(*requests, strict=True)
    device = q.device
    common = dict(
        cu_seqlens_q=torch.tensor((0, *q_lens), device=device, dtype=torch.int64).cumsum(0),
        cu_seqlens_kv=torch.tensor((0, *kv_lens), device=device, dtype=torch.int64).cumsum(0),
        layout_q="TND",
        layout_kv="TND",
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=1,
    )
    lists = blocks.to(device).unsqueeze(0).expand(NUM_KV_HEADS, -1, -1).contiguous()
    sizes = counts.to(device).unsqueeze(0).expand(NUM_KV_HEADS, -1).contiguous()
    block_shape = [1, 4]

    def call():
        metadata = ops.generic_block_sparse_attention_metadata(
            lists, sizes, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM, block_shape,
            max_seqlen_q=max(q_lens), max_seqlen_kv=max(kv_lens), **common,
        )
        return ops.generic_block_sparse_attention(
            q, k, v, lists, sizes, block_shape,
            metadata=metadata, softmax_scale=HEAD_DIM**-0.5, **common,
        )[0]

    return call


def _make_qsa_call(kernel, q, k, v, slots):
    """QSA 侧被计时 callable: kernel 调用 (split/pad 在计时外完成)."""
    prepared = _prepare_inputs(q, k, v, slots)
    return prepared, lambda: kernel(*prepared)


def _bench_us(fn, backend, warmup, repeat):
    """do_bench 计时, 返回微秒 (兼容 msprof 的 float 与 msprof_detail 统计对象)."""
    from tilelang.profiler import do_bench

    prof = do_bench(fn, backend=backend, _n_warmup=warmup, _n_repeat=repeat)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000.0


def _sample_rows(total, limit=128, samples=16):
    """total <= limit 时全量比对, 否则均匀采样 samples 行."""
    if total <= limit:
        return list(range(total))
    return torch.linspace(0, total - 1, samples).long().unique().tolist()


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_op_timeout_ms(30000)
    return torch.device("npu")


@pytest.mark.parametrize(
    "label,requests", [c for c in QSA_BASELINE_CASES], ids=BASELINE_IDS
)
def test_qsa_perf_vs_gbsa(label, requests, npu_device):
    """QSA 性能基准: tilelang kernel vs GBSA 完整调用链 (metadata + 主算子).

    双侧相同输入 (requests + 同 seed); ratio = GBSA / TileLang, > 1 表示 tilelang 更快。
    """
    if os.environ.get("QSA_GBSA_BASELINE", "1") == "0":
        pytest.skip("QSA_GBSA_BASELINE=0, 跳过 GBSA 性能基准")
    try:
        import cann_ops_transformer
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer, 跳过 GBSA 基准: {exc}")
    ops = getattr(cann_ops_transformer, "ops", cann_ops_transformer)

    validate_case(dict(requests=requests))
    total = sum(q for q, _ in requests)
    s_kv = sum(s for _, s in requests)
    backend = os.environ.get("QSA_GBSA_BACKEND", "msprof")
    print(
        f"\n[baseline] qsa_gbsa_{label}: B={len(requests)}, T={total}, S_kv={s_kv}, "
        f"backend={backend} (GBSA 侧=metadata+主算子, tilelang 侧=kernel)"
    )

    seed = 7
    blocks, counts, slots, row_info = selections(requests, seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    q = torch.randn(total, NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=npu_device)
    k = torch.randn(s_kv, NUM_KV_HEADS, HEAD_DIM, dtype=q.dtype, device=npu_device)
    v = torch.randn_like(k)
    slots_dev = slots.to(npu_device)

    # QSA 侧 (动态 kernel, 单编译复用)
    kernel = build_qsa_kernel(dict(requests=requests))
    prepared, qsa_fn = _make_qsa_call(kernel, q, k, v, slots_dev)
    qsa_out = qsa_fn()
    torch.npu.synchronize()
    qsa_out = qsa_out[:, :, : NUM_HEADS // NUM_KV_HEADS, :].reshape(total, NUM_HEADS, HEAD_DIM)

    # GBSA 侧
    gbsa_call = _make_gbsa_call(ops, q, k, v, requests, blocks, counts)
    gbsa_out = gbsa_call()
    torch.npu.synchronize()

    # 双向正确性 vs 独立重建 golden
    rows = _sample_rows(total)
    expected = _expected_rows(q, k, v, blocks, counts, row_info, rows)
    tol = dict(rtol=1e-2, atol=1e-2)
    qsa_f = qsa_out[rows].float()
    max_abs_qsa = (qsa_f - expected).abs().max().item()
    assert torch.allclose(qsa_f, expected, **tol), (
        f"tilelang QSA 输出与 golden 不符: max_abs={max_abs_qsa:.4e}"
    )
    gbsa_f = gbsa_out[rows].float()
    max_abs_gbsa = (gbsa_f - expected).abs().max().item()
    assert torch.allclose(gbsa_f, expected, **tol), (
        f"GBSA 输出与 golden 不符 (适配或调用参数可能有误): max_abs={max_abs_gbsa:.4e}"
    )
    bad_gbsa = int(((gbsa_f - expected).abs() > 0.01 + 0.01 * expected.abs()).sum())
    bad_qsa = int(((qsa_f - expected).abs() > 0.01 + 0.01 * expected.abs()).sum())
    print(
        f"[correctness] tilelang max_abs={max_abs_qsa:.4e} bad={bad_qsa} | "
        f"GBSA max_abs={max_abs_gbsa:.4e} bad={bad_gbsa} (采样 {len(rows)}/{total} 行) PASS"
    )

    # 性能对比 (多轮 A/B 交替, 中位数)
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or os.environ.get("QSA_GBSA_ROUNDS") or "1"))
    tl_times, gbsa_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(qsa_fn, backend, TL_WARMUP, TL_REPEAT)
            gbsa_us = _bench_us(gbsa_call, backend, GBSA_WARMUP, GBSA_REPEAT)
        else:
            gbsa_us = _bench_us(gbsa_call, backend, GBSA_WARMUP, GBSA_REPEAT)
            tl_us = _bench_us(qsa_fn, backend, TL_WARMUP, TL_REPEAT)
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
    valid_slots = float((slots >= 0).sum()) / total
    useful_flops = 4 * total * NUM_HEADS * HEAD_DIM * valid_slots

    label_id = "qsa_gbsa_" + label
    print(f"[perf][tilelang] {label_id}: {tl_med / 1000:.3f} ms | "
          f"{useful_flops / (tl_med / 1000 / 1000) / 1e12:.1f} useful TFLOPS | 中位数{tl_rng} "
          f"({TL_WARMUP}w/{TL_REPEAT}r)")
    print(f"[perf][gbsa] {label_id}: {gbsa_med / 1000:.3f} ms | 中位数{gbsa_rng} "
          f"({GBSA_WARMUP}w/{GBSA_REPEAT}r, 完整调用链)")
    verdict = "tilelang faster" if ratio >= 1 else "GBSA faster"
    print(f"[perf][compare] {label_id}: GBSA / TileLang = {ratio:.2f}x ({verdict})")

    assert tl_med > 0 and gbsa_med > 0, "性能计时结果异常 (<= 0 ms)"
    if (os.environ.get("PERF_ASSERT_FASTER") or os.environ.get("QSA_GBSA_ASSERT_FASTER", "0")) == "1":
        assert ratio > 1.0, (
            f"tilelang QSA 未优于 GBSA 基准: GBSA/TileLang = {ratio:.2f}x (<= 1.0), "
            f"B={len(requests)}, T={total}, S_kv={s_kv}"
        )