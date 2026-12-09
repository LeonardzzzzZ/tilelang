# -*- coding: utf-8 -*-
"""FlashMLA (bwd) 性能基准: tilelang sparse_attention_bwd vs ops-transformer
sparse_flash_mla_grad.

对标算子: cann_ops_transformer (或 cann_ops_transformer_custom).ops.sparse_flash_mla_grad
+ sparse_flash_mla_grad_metadata (AscendC SparseFlashMlaGrad; PR #36 的对比对象,
ops-transformer @ 31790e99, attention/sparse_flash_mla_grad/op_kernel/arch35)。
调用方式按官方接口文档 (torchapi_sparse_flash_mla_grad.md) 与 PR 作者的
side-by-side 对比脚本: ori_sparse 模式 (TND 布局, B=1, cmp_ratio=1,
has_cmp_kv=False)。

对标口径 (用户规格): H=64 静态, H_kv=1, D=512, scaling=1/sqrt(512), sink=True,
无 causal (causal-like sparse 输入); nq/nk ∈ [1,64k] 无整除约束,
topk ∈ [64,2048] %64==0。

基准点 (PR #36 对标表 4 个核心点, 全部与主测试 perf 用例镜像):
    4096x4096 topk=640   (PR: TL 2257us vs ops 5257us, 2.33x)
    4096x4096 topk=2048  (PR: TL 6651us vs ops 12100us, 1.82x)
    4096x8192 topk=2048  (PR: TL 6661us vs ops 14462us, 2.17x)
    4017x4019 topk=640   (PR: TL 2217us vs ops 5041us,  2.27x)

计时口径 (对齐 PR side-by-side 对比脚本, 与 PR 表格数字可交叉验证):
    冷 L2 (每次 repeat 前刷 1 GiB 缓冲) + torch_npu.profiler 采集
    kernel_details.csv, 按核函数名过滤取设备耗时中位数 (us):
        tilelang -> "main_kernel", ops -> "SparseFlashMlaGrad"。
    仅统计核函数本身 (不含 zero_ 清零; 主测试 perf 为 do_bench 全核口径,
    两者并存与 PR 的 example_bwd / 对比脚本结构一致)。

精度交叉校验 (nq <= 4096, FP32 分块参考; 4 个基准点全部满足):
    TL vs Ref / Ops vs Ref / TL vs Ops (dQ, dKV) 与 dSink;
    逐元素判据 |out-ref| <= atol + rtol*|ref|: dQ/dKV 3e-2 (BF16),
    dSink 1e-2 (FP32)。

LSE 语义差异 (关键):
    tilelang 侧输入 LSE 为不含 Sink 的 lse_raw (参考 logsumexp);
    ops 侧需要已融合 Sink 的总 LSE lse_tot = logaddexp(lse_raw, sink)
    (全无效行取 sink 本身) —— 对齐 PR 对比脚本。

用法:
    pytest flashmla/test_flashmla_bwd_baseline.py -v -s
    PERF_ROUNDS=3 pytest flashmla/test_flashmla_bwd_baseline.py -v -s
    PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest flashmla/test_flashmla_bwd_baseline.py -v -s
    FLASHMLA_GRAD_BASELINE=0 强制跳过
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
    import torch_npu  # noqa: F401  导入即注册 npu 设备
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

from test_flashmla_bwd import (
    SCALE,
    _case_id,
    build_flashmla_bwd_kernel,
    make_causal_inputs,
    make_workspaces,
    ref_sparse_mla_fwd_and_bwd,
)

BENCH_WARMUP = 5    # 冷 L2 计时预热 (对齐 PR side-by-side 口径)
BENCH_REPEAT = 10
TL_KERNEL_NAME = "main_kernel"           # tilelang 编译产物核函数名
OPS_KERNEL_NAME = "SparseFlashMlaGrad"   # ops-transformer AscendC 核函数名

DEFAULT_RTOL_BF16 = 3e-2   # dQ / dKV (BF16 输出)
DEFAULT_ATOL_BF16 = 3e-2
DEFAULT_RTOL_FP32 = 1e-2   # dSink (FP32 输出)
DEFAULT_ATOL_FP32 = 1e-2

# 性能基准点 (PR #36 对标表核心点, 与主测试 perf 镜像)
BASELINE_CASES = [
    dict(nq=4096, nk=4096, topk=640),    # PR 基准 (2.33x)
    dict(nq=4096, nk=4096, topk=2048),   # topk 上界 (1.82x)
    dict(nq=4096, nk=8192, topk=2048),   # nq < nk 非方阵 (2.17x)
    dict(nq=4017, nk=4019, topk=640),    # 非对齐 sequence-packing (2.27x)
]


def _case_id_bl(cfg) -> str:
    return f"flashmla_bwd_grad_q{cfg['nq']}-k{cfg['nk']}-t{cfg['topk']}".lower()


def _load_ops():
    """加载 ops-transformer 的 sparse_flash_mla_grad (+metadata)."""
    for name in ("cann_ops_transformer", "cann_ops_transformer_custom"):
        try:
            module = __import__(name)
            ops = __import__(f"{name}.ops", fromlist=[
                "sparse_flash_mla_grad", "sparse_flash_mla_grad_metadata"
            ])
        except ModuleNotFoundError:
            continue
        grad = getattr(ops, "sparse_flash_mla_grad", None)
        meta = getattr(ops, "sparse_flash_mla_grad_metadata", None)
        if grad is not None and meta is not None:
            return grad, meta
    raise ImportError(
        "sparse_flash_mla_grad / sparse_flash_mla_grad_metadata 未找到 "
        "(需安装 cann_ops_transformer 或 cann_ops_transformer_custom)"
    )


# ---------------------------------------------------------------------------
# 冷 L2 核函数计时 (逐字移植自 PR side-by-side 对比脚本)
# ---------------------------------------------------------------------------

def bench_cold_l2_kernel_us(fn, kernel_name_substr, dev="npu:0", n_warmup=BENCH_WARMUP, n_repeat=BENCH_REPEAT):
    """冷 L2 (每次重复前刷 1 GiB 缓冲) 采集指定核函数设备耗时中位数 (us)."""
    import csv
    import glob
    import shutil
    import tempfile

    flush_buf = torch.empty((256 * 1024 * 1024,), dtype=torch.int32, device=dev)
    for _ in range(n_warmup):
        flush_buf.zero_()
        fn()
    torch.npu.synchronize()

    prof_dir = tempfile.mkdtemp(prefix="flashmla_bwd_cmp_")
    try:
        ec = torch_npu.profiler._ExperimentalConfig(
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            data_simplification=False,
        )
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            experimental_config=ec,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
        ):
            for _ in range(n_repeat):
                flush_buf.zero_()
                fn()
            torch.npu.synchronize()
        csv_path = glob.glob(os.path.join(prof_dir, "**", "kernel_details.csv"), recursive=True)[0]
        with open(csv_path, encoding="utf-8") as f:
            durs = [float(r["Duration(us)"]) for r in csv.DictReader(f)
                    if kernel_name_substr in r.get("Name", "")]
        if not durs:
            raise RuntimeError(
                f"profiler 未采集到含 '{kernel_name_substr}' 的核函数"
                f"(请确认核函数名, TL={TL_KERNEL_NAME!r}, ops={OPS_KERNEL_NAME!r})"
            )
        return statistics.median(durs)
    finally:
        shutil.rmtree(prof_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# LSE 语义适配 (ops 侧需要已融合 Sink 的总 LSE)
# ---------------------------------------------------------------------------

def _make_lse_tot(lse_raw, indices, nk, sink):
    """ops 侧输入: lse_tot = logaddexp(lse_raw, sink); 全无效行取 sink 本身."""
    all_inv = ((indices < 0) | (indices >= nk)).all(dim=-1, keepdim=True)
    if sink is not None:
        return torch.where(
            all_inv, sink.view(1, 64), torch.logaddexp(lse_raw, sink.view(1, 64))
        )
    return lse_raw


def _check_close(name, actual, expected, atol, rtol):
    """逐元素判据 |out-ref| <= atol + rtol*|ref| (打印 max_abs)."""
    a = actual.float().cpu()
    b = expected.float().cpu()
    assert torch.isfinite(a).all(), f"{name} 含 NaN/Inf"
    max_abs = (a - b).abs().max().item()
    assert torch.allclose(a, b, rtol=rtol, atol=atol), (
        f"{name} 数值超出容差: atol={atol:g}, rtol={rtol:g}, max_abs={max_abs:.4e}"
    )
    print(f"[correctness] {name}: max_abs={max_abs:.4e} (atol={atol:g}, rtol={rtol:g}) PASS")


@pytest.fixture(scope="module")
def npu_device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=[_case_id_bl(c) for c in BASELINE_CASES])
def test_flashmla_bwd_perf_vs_ops(cfg, npu_device):
    """FlashMLA bwd: tilelang vs ops-transformer sparse_flash_mla_grad.

    精度交叉校验 (TL/Ops vs FP32 参考 + TL vs Ops) + 冷 L2 核函数耗时对比
    (对齐 PR side-by-side 口径, ratio 可与 PR 表格交叉验证)。
    ratio > 1 表示 tilelang 更快。
    """
    if os.environ.get("FLASHMLA_GRAD_BASELINE", "1") == "0":
        pytest.skip("FLASHMLA_GRAD_BASELINE=0")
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
    # ops 侧需要已融合 Sink 的总 LSE (TL 侧用 lse_raw, 语义差异见 docstring)
    lse_tot = _make_lse_tot(lse_raw_c, idx_c, nk, sink_c).to(dev)

    print(f"\n[baseline] {tag}: nq={nq}, nk={nk}, topk={topk}, H=64, D=512, sink=True (BF16)")

    # ---- 2. tilelang 侧 (与主测试同 kernel / core_count 适配) ----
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

    # ---- 3. ops 侧 (官方接口: ori_sparse 模式, TND 布局, B=1) ----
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

    # ---- 4. 精度交叉校验 (TL / Ops vs FP32 参考, TL vs Ops) ----
    run_tilelang()
    dq_ops, dori_kv_ops, _, dsink_ops, _, _ = run_ops_transformer()
    torch.npu.synchronize()

    _check_close(f"{tag} TL  vs Ref dQ", dq_tl.cpu(), dq_ref, DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} TL  vs Ref dKV", dkv_tl.cpu(), dkv_ref, DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} Ops vs Ref dQ", dq_ops.cpu(), dq_ref, DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} Ops vs Ref dKV", dori_kv_ops.squeeze(1).cpu(), dkv_ref, DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} TL  vs Ops dQ", dq_tl.cpu(), dq_ops.cpu(), DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} TL  vs Ops dKV", dkv_tl.cpu(), dori_kv_ops.squeeze(1).cpu(), DEFAULT_ATOL_BF16, DEFAULT_RTOL_BF16)
    _check_close(f"{tag} TL  vs Ref dSink", dsink_tl.cpu(), dsink_ref, DEFAULT_ATOL_FP32, DEFAULT_RTOL_FP32)
    _check_close(f"{tag} Ops vs Ref dSink", dsink_ops.cpu(), dsink_ref, DEFAULT_ATOL_FP32, DEFAULT_RTOL_FP32)

    # ---- 5. 冷 L2 核函数耗时对比 (A/B 交替多轮, PERF_ROUNDS 中位数) ----
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = bench_cold_l2_kernel_us(run_tilelang, TL_KERNEL_NAME, dev=str(dev))
            ops_us = bench_cold_l2_kernel_us(run_ops_transformer, OPS_KERNEL_NAME, dev=str(dev))
        else:
            ops_us = bench_cold_l2_kernel_us(run_ops_transformer, OPS_KERNEL_NAME, dev=str(dev))
            tl_us = bench_cold_l2_kernel_us(run_tilelang, TL_KERNEL_NAME, dev=str(dev))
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
          f"(冷 L2, main_kernel 口径)")
    print(f"[perf][ops]      {tag}: {ops:.3f} us")
    print(f"[perf][compare]  {tag}: ops / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang FlashMLA bwd 未优于 sparse_flash_mla_grad: ratio={ratio:.2f}x"
