# -*- coding: utf-8 -*-
"""M3 Paged Sparse GQA 性能基准: tilelang vs AscendC minimax_sparse_attention_split_kv.

对标算子: cann/ops-transformer `experimental/attention/minimax_sparse_attention_split_kv`
(torch_ops_extension 编译安装后以 `torch.ops.custom.npu_minimax_sparse_attention_split_kv`
暴露, PA paged + TND 布局)。场景生成/CSR 构造逐字复用该算子自带的
`test_minimax_sparse_attention_split_kv_golden.py`(本目录 m3_opst_golden.py):
    make_case(...) -> query/key/value/block_table/select_idx_decode/k2q CSR/...
    -> 同一逻辑场景分别喂 native (key/value 4D + k2q CSR) 与 tilelang
       (K||V 合并 cache + Q 侧 idx), 保证同 seed 同数据。

双侧语义对齐点 (design.md / PR#37 README):
    Hq=32, Hkv=2, D=128, page/block=128, scale=1/sqrt(128),
    decode 式因果 (visible = kv-q+offset+1), topk 页选择唯一无重复。

native op 调用序 (opst NPU test 实测):
    (query, key, value, block_table, k2q_row_ptr, k2q_q_indices, k2q_slot_indices,
     actual_seq_lengths, actual_seq_lengths_kv, kv_heads, scale_value, block_size,
     top_k, inner_precise, softmax_lse_flag, layout) -> (attn, lse)

一致性判据: O 双侧逐元素 isclose(rtol=3e-2, atol=3e-2) 满足率 >= 99.5%
(两侧各自对 CPU FP32 参考的容差为 2e-2, 叠加留余量)。

用法:
    pytest m3_sparse_gqa/test_m3_sparse_gqa_baseline.py -v -s
    M3GQA_OPS_BASELINE=0 pytest ...            # 强制跳过
    M3GQA_OPS_INNER_PRECISE=0 pytest ...       # 换 native 精度档 (默认 4)
    M3GQA_LARGE=1 pytest ...                   # 含 4k/8k 大场景
"""

import os
import statistics
import sys

import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import torch
    import torch_npu  # noqa: F401
    from tilelang.profiler import do_bench
    from m3_opst_golden import make_case, prepare_npu_case
    from m3_prefill import prepare_prefill
    from m3_testing import board_tensors
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

PAGE = 128
_OP_CANDIDATES = ("npu_minimax_sparse_attention_split_kv",
                  "minimax_sparse_attention_split_kv")

# 对标点全部为主测试 perf 表镜像 (baseline ⊆ 主测试 perf)
BASELINE_CASES = [
    dict(label="B1-Q1024-KV1024-T16-bfloat16-NHD", batch=1, q=1024, kv=1024, topk=16),
    dict(label="B4-Q2048-KV2048-T16-bfloat16-NHD", batch=4, q=2048, kv=2048, topk=16),
    dict(label="B8-Q1024-KV1024-T16-bfloat16-NHD", batch=8, q=1024, kv=1024, topk=16),
    dict(label="B8-Q1024-KV4096-T16-bfloat16-NHD", batch=8, q=1024, kv=4096, topk=16),
    dict(label="B16-Q512-KV4096-T16-bfloat16-NHD", batch=16, q=512, kv=4096, topk=16),
    dict(label="B1-Q4096-KV4096-T16-bfloat16-NHD", batch=1, q=4096, kv=4096, topk=16,
         large=True),
    dict(label="B1-Q8192-KV8192-T16-bfloat16-NHD", batch=1, q=8192, kv=8192, topk=16,
         large=True),
]


def _probe_op():
    """返回 (qualified_name, op) 或 None."""
    if os.environ.get("M3GQA_OPS_BASELINE", "1") == "0":
        return None
    try:
        import custom_ops  # noqa: F401
    except Exception as exc:
        print(f"[baseline-probe] import custom_ops 失败: {exc}\n"
              "  该算子需先用 ops-transformer experimental/attention/"
              "minimax_sparse_attention_split_kv/torch_ops_extension/build_and_install.sh "
              "编译安装")
        return None
    ns = getattr(torch.ops, "custom", None)
    if ns is None:
        print("[baseline-probe] torch.ops.custom 命名空间不存在")
        return None
    for name in _OP_CANDIDATES:
        if hasattr(ns, name):
            op = getattr(ns, name)
            try:
                schema = str(op.default._schema)
            except Exception as exc:
                print(f"[baseline-probe] {name} schema 读取失败: {exc}")
                continue
            print(f"[baseline-probe] custom_ops -> torch.ops.custom.{name}\n  schema: {schema}")
            return f"torch.ops.custom.{name}", op
    members = [n for n in dir(ns) if "minimax" in n.lower() or "sparse" in n.lower()]
    print(f"[baseline-probe] 未命中候选 {_OP_CANDIDATES}; minimax/sparse 成员 = {members}")
    return None


@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


@pytest.fixture(scope="module")
def native_binding():
    return _probe_op()


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("M3GQA_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=10, _n_repeat=50)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _tilelang_inputs(data):
    """make_case 数据 -> tilelang (q, cache, idx, table, cu, seq, prefix) (CPU)."""
    q = data["query"]
    # 末维拼接 K||V -> [nb, PAGE, KVH, 2D], 再转置成 testing.make_inputs 的
    # [nb, KVH, PAGE, 2D] 逻辑视图 (注意: 必须 cat 而非 stack, stack 会多出 5D)
    cache = torch.cat([data["key"], data["value"]], dim=-1).transpose(1, 2)
    idx = data["select_idx_decode"]
    table = data["block_table"]
    cu = torch.tensor([0, *data["q_seqlens"]], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    seq = torch.tensor(data["kv_seqlens"], dtype=torch.int32)
    prefix = seq - torch.tensor(data["q_seqlens"], dtype=torch.int32)
    return (q, cache, idx, table, cu, seq, prefix)


@pytest.mark.parametrize("cfg", BASELINE_CASES,
                         ids=[f"m3bl_{c['label']}" for c in BASELINE_CASES])
def test_m3_sparse_gqa_perf_vs_ascendc(cfg, npu_device, native_binding):
    """tilelang m3 prefill vs AscendC minimax_sparse_attention_split_kv (同一场景)."""
    if cfg.get("large") and os.environ.get("M3GQA_LARGE") != "1":
        pytest.skip("设置 M3GQA_LARGE=1 启用 4k/8k 大场景对标")
    tag = f"m3bl_{cfg['label']}"
    batch, q, kv, topk = cfg["batch"], cfg["q"], cfg["kv"], cfg["topk"]
    data = make_case(batch, [q] * batch, [kv] * batch, 32, 2, 128, PAGE, topk, seed=42)

    # ---- tilelang 侧 ----
    inputs = _tilelang_inputs(data)
    on_dev = board_tensors(inputs, layout="NHD")
    out_tl = torch.empty_like(on_dev[0])
    _, tl_launch = prepare_prefill(*on_dev, out_tl, max_q=q,
                                   cores=int(torch.npu.get_device_properties(
                                       torch.npu.current_device()).cube_core_num))
    tl_launch()
    torch.npu.synchronize()
    tl_fn = lambda: tl_launch()  # noqa: E731

    if native_binding is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] m3_sparse_gqa_{tag}: {us:.3f} us (native 不可用, 仅 TL)")
        pytest.skip("custom_ops minimax_sparse_attention_split_kv 不可用 (见 [baseline-probe])")
    qualified, op = native_binding

    # ---- AscendC native 侧 (TND + paged, opst NPU test 同参数序) ----
    npu_data = prepare_npu_case(data, layout="TND", paged=True)
    inner_precise = int(os.environ.get("M3GQA_OPS_INNER_PRECISE", "4"))
    bt = npu_data["block_table"]
    native_args = (
        npu_data["query"].npu(), npu_data["key"].npu(), npu_data["value"].npu(),
        None if bt is None else bt.npu(),
        npu_data["k2q_row_ptr"].npu(), npu_data["k2q_q_indices"].npu(),
        npu_data["k2q_slot_indices"].npu(),
        npu_data["actual_seq_lengths"].npu(), npu_data["actual_seq_lengths_kv"].npu(),
        2, float(data["scale_value"]), PAGE, topk, inner_precise, False, "TND",
    )

    def nat_fn():
        return op(*native_args)

    try:
        result = nat_fn()
        torch.npu.synchronize()
    except Exception as exc:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] m3_sparse_gqa_{tag}: {us:.3f} us (native 调用失败: {exc})")
        pytest.skip(f"{qualified} 调用失败: {exc}")
    attn = result[0] if isinstance(result, (tuple, list)) else result
    if attn.shape != out_tl.shape or attn.dtype != out_tl.dtype:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] m3_sparse_gqa_{tag}: {us:.3f} us "
              f"(输出契约差异 native {tuple(attn.shape)} {attn.dtype} "
              f"vs tilelang {tuple(out_tl.shape)} {out_tl.dtype})")
        pytest.skip("native 输出契约与 tilelang O 不一致, 需人工适配")

    a, b = attn.float().cpu(), out_tl.float().cpu()
    close = torch.isclose(a, b, rtol=3e-2, atol=3e-2)
    frac = close.float().mean().item()
    max_abs = (a - b).abs().max().item()
    print(f"[baseline] {tag}: native vs tilelang O fulfill={frac * 100:.4f}% "
          f"max_abs={max_abs:.4g} (inner_precise={inner_precise})")
    assert frac >= 0.995, f"native/tilelang 一致率过低: {frac:.4%} max_abs={max_abs:.4g}"

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for i in range(rounds):
        if i % 2 == 0:
            tl_us, ops_us = _bench_us(tl_fn), _bench_us(nat_fn)
        else:
            ops_us, tl_us = _bench_us(nat_fn), _bench_us(tl_fn)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {i + 1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | "
                  f"ratio {ops_us / tl_us:.2f}x")
    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "AscendC faster"
    print(f"[perf][tilelang] m3_sparse_gqa_{tag}: {tl:.3f} us")
    print(f"[perf][ops-transformer] m3_sparse_gqa_{tag}: {ops:.3f} us")
    print(f"[perf][compare] m3_sparse_gqa_{tag}: ops/tilelang = {ratio:.2f}x ({verdict})")

    del on_dev, out_tl, native_args
    torch.npu.empty_cache()
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang m3_sparse_gqa 未优于 AscendC: {ratio:.2f}x"
