# -*- coding: utf-8 -*-
"""FlashMLA (bwd) 性能基准 (do_bench 口径副本): tilelang
sparse_attention_bwd vs ops-transformer sparse_flash_mla_grad.

与 `test_flashmla_bwd_baseline.py` (冷 L2 口径) 的关系:
    - 冷 L2 版: 1 GiB flush + torch_npu.profiler 按核函数名过滤
      (main_kernel vs SparseFlashMlaGrad) 的 kernel-only 计时 —— 对齐
      PR #36 side-by-side 对比脚本, ratio 可与 PR 表格 (2.33x 等) 交叉验证;
    - 本副本 (do_bench): do_bench(msprof_detail) 全核口径 —— 对齐仓库全部
      算子 baseline 的统一口径, **tilelang 侧 fn 与主测试 perf 完全同构
      (含 dKV_accum/dSink 清零), [perf][tilelang] 数字与主测试 perf 直接
      可对齐**; ops 侧同口径公平对比 (该算子输出全部 kernel 时长)。

对标算子 / 调用方式 / 精度交叉校验与冷 L2 版完全一致
    (官方 ori_sparse 模式 TND B=1, LSE 语义差异: ops 需融合 Sink 的
    lse_tot, TL 用 lse_raw; nq <= 4096 全量精度交叉: TL/Ops vs FP32
    参考 + TL vs Ops)。

计时口径:
    双侧 do_bench(msprof_detail, warmup=5, repeat=10) (与主测试 perf 及
    PR example 口径一致); TL fn 含 atomic 前清零 (与主测试同构);
    PERF_ROUNDS 多轮 A/B 交替取中位数 (抗热节流)。

基准点: 与冷 L2 版相同的 4 个 PR 核心点 (全部与主测试 perf 镜像)。

用法:
    pytest flashmla/test_flashmla_bwd_baseline_dobench.py -v -s
    PERF_ROUNDS=3 pytest flashmla/test_flashmla_bwd_baseline_dobench.py -v -s
    PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest flashmla/test_flashmla_bwd_baseline_dobench.py -v -s
    FLASHMLA_GRAD_DOBENCH_BASELINE=0 强制跳过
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
    import torch_npu  # noqa: F401  导入即注册 npu 设备
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

from test_flashmla_bwd import (
    SCALE,
    build_flashmla_bwd_kernel,
    make_causal_inputs,
    make_workspaces,
    ref_sparse_mla_fwd_and_bwd,
)
from test_flashmla_bwd_baseline import (
    BASELINE_CASES,
    _case_id_bl,
    _check_close,
    _load_ops,
    _make_lse_tot,
)

BENCH_WARMUP = 5    # do_bench 双侧口径 (与主测试 perf 及 PR example 一致)
BENCH_REPEAT = 10


def _bench_us(fn, warmup, repeat):
    """do_bench 计时 (兼容 msprof 统计对象与 float 两种返回), 返回微秒."""
    from tilelang.profiler import do_bench

    backend = os.environ.get("FLASHMLA_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(
        fn, _n_warmup=warmup, _n_repeat=repeat, backend=backend,
        device=torch.device("npu"), early_stop_baseline=None,
    )
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


@pytest.fixture(scope="module")
def npu_device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=[_case_id_bl(c) for c in BASELINE_CASES])
def test_flashmla_bwd_perf_vs_ops_dobench(cfg, npu_device):
    """FlashMLA bwd (do_bench 口径): tilelang vs ops-transformer
    sparse_flash_mla_grad.

    TL fn 与主测试 perf 完全同构 (含清零) —— [perf][tilelang] 数字与主测试
    perf 直接可对齐; ops 侧同口径。ratio > 1 表示 tilelang 更快。
    """
    if os.environ.get("FLASHMLA_GRAD_DOBENCH_BASELINE", "1") == "0":
        pytest.skip("FLASHMLA_GRAD_DOBENCH_BASELINE=0")
    try:
        ops_grad, ops_metadata = _load_ops()
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer: {exc}")

    nq, nk, topk = cfg["nq"], cfg["nk"], cfg["topk"]
    tag = _case_id_bl(cfg)
    dev = npu_device

    # ---- 1. 同一份输入 + FP32 参考 (真实 O/lse_raw, 双侧共用) ----
    q_c, kv_c, idx_c, do_c, sink_c = make_causal_inputs(nq, nk, topk, seed=20260808)
    o_c, lse_raw_c, dq_ref, dkv_ref, dsink_ref = ref_sparse_mla_fwd_and_bwd(
        q_c, kv_c, idx_c, do_c, sink_c, SCALE, sink=True
    )
    q, kv, o, do, indices = (t.to(dev) for t in (q_c, kv_c, o_c, do_c, idx_c))
    lse_raw = lse_raw_c.to(dev)
    sink_t = sink_c.to(dev)
    lse_tot = _make_lse_tot(lse_raw_c, idx_c, nk, sink_c).to(dev)

    print(f"\n[baseline-dobench] {tag}: nq={nq}, nk={nk}, topk={topk}, H=64, D=512, "
          f"sink=True (BF16), do_bench({BENCH_WARMUP}/{BENCH_REPEAT}) 双侧同口径")

    # ---- 2. tilelang 侧 (fn 与主测试 perf 完全同构) ----
    kernel_cfg = dict(shapes=[(nq, nk, topk)])
    kernel = build_flashmla_bwd_kernel(kernel_cfg, nq, nk, topk)
    delta, lse_tot_buf, dkv_accum = make_workspaces(nq, nk, dev)
    dq_tl = torch.empty_like(q)
    dkv_tl = torch.empty_like(kv)
    dsink_tl = torch.zeros((64,), dtype=torch.float32, device=dev)

    def run_tilelang():
        dkv_accum.zero_()
        dsink_tl.zero_()
        kernel(q, kv, o, do, indices, lse_raw, sink_t, delta, lse_tot_buf,
               dq_tl, dkv_accum, dkv_tl, dsink_tl)

    # ---- 3. ops 侧 (官方 ori_sparse 模式, TND 布局, B=1) ----
    ori_kv = kv.unsqueeze(1).contiguous()                         # [nk, 1, 512]
    ori_sparse_indices = indices.unsqueeze(1).contiguous()        # [nq, 1, topk]
    ori_topk_length = (indices >= 0).sum(dim=-1, keepdim=True).to(torch.int32).contiguous()
    lse_ops = lse_tot.unsqueeze(0).contiguous()                   # [1, nq, 64]
    cu_q = torch.tensor([0, nq], dtype=torch.int32, device=dev)
    cu_kv = torch.tensor([0, nk], dtype=torch.int32, device=dev)

    metadata = ops_metadata(
        num_heads_q=64, num_heads_kv=1, head_dim=512,
        cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_kv,
        ori_topk_length=ori_topk_length, ori_topk=topk,
        cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
        layout_q="TND", layout_kv="TND",
        has_ori_kv=True, has_cmp_kv=False,
    )

    def run_ops_transformer():
        return ops_grad(
            q, do, o, lse_ops,
            ori_kv=ori_kv, cmp_kv=None,
            ori_sparse_indices=ori_sparse_indices, cmp_sparse_indices=None,
            cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_kv,
            ori_topk_length=ori_topk_length, sinks=sink_t, metadata=metadata,
            softmax_scale=SCALE, cmp_ratio=1,
            ori_mask_mode=0, cmp_mask_mode=0,
            layout_q="TND", layout_kv="TND",
        )

    # ---- 4. 精度交叉校验 (与冷 L2 版一致) ----
    run_tilelang()
    dq_ops, dori_kv_ops, _, dsink_ops, _, _ = run_ops_transformer()
    torch.npu.synchronize()

    from test_flashmla_bwd_baseline import DEFAULT_ATOL_BF16, DEFAULT_ATOL_FP32, DEFAULT_RTOL_BF16, DEFAULT_RTOL_FP32

    _check_close(f"{tag} TL  vs Ref dQ", dq_tl.cpu(), dq_ref, DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} TL  vs Ref dKV", dkv_tl.cpu(), dkv_ref, DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} Ops vs Ref dQ", dq_ops.cpu(), dq_ref, DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} Ops vs Ref dKV", dori_kv_ops.squeeze(1).cpu(), dkv_ref, DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} TL  vs Ops dQ", dq_tl.cpu(), dq_ops.cpu(), DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} TL  vs Ops dKV", dkv_tl.cpu(), dori_kv_ops.squeeze(1).cpu(), DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} TL  vs Ref dSink", dsink_tl.cpu(), dsink_ref, DEFAULT_ATOL_FP32, DEFAULT_RTOL_FP32)
    _check_close(f"{tag} Ops vs Ref dSink", dsink_ops.cpu(), dsink_ref, DEFAULT_ATOL_FP32, DEFAULT_RTOL_FP32)

    # ---- 5. do_bench 计时对比 (A/B 交替多轮, PERF_ROUNDS 中位数) ----
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(run_tilelang, BENCH_WARMUP, BENCH_REPEAT)
            ops_us = _bench_us(run_ops_transformer, BENCH_WARMUP, BENCH_REPEAT)
        else:
            ops_us = _bench_us(run_ops_transformer, BENCH_WARMUP, BENCH_REPEAT)
            tl_us = _bench_us(run_tilelang, BENCH_WARMUP, BENCH_REPEAT)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | "
                  f"ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops faster"
    flops = 5.0 * 2.0 * nq * 64.0 * topk * 512.0

    print(f"[perf][tilelang] {tag}: {tl:.3f} us | {flops / (tl * 1e-6) / 1e12:.1f} TFLOPS "
          f"(do_bench 口径, 与主测试 perf 同构)")
    print(f"[perf][ops]      {tag}: {ops:.3f} us")
    print(f"[perf][compare]  {tag}: ops / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang FlashMLA bwd 未优于 sparse_flash_mla_grad: ratio={ratio:.2f}x"
