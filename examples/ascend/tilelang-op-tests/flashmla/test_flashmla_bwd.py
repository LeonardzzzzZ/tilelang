# -*- coding: utf-8 -*-
"""FlashMLA (bwd) — fused sparse attention backward 算子 pytest 测试脚本.

来源参考 (yangsichan/tilelang-asc PR #36, buaazhangs:flashmla_bwd @ 8b69159):
    - kernel 实现:  examples/ascend/flashmla/kernel_bwd.py    (sparse_attention_bwd)
    - 封装与参考:   examples/ascend/flashmla/example_bwd.py   (make_causal_inputs /
                    ref_sparse_mla_fwd_and_bwd, 本脚本逐字平铺)
    - 正确性用例:   examples/ascend/flashmla/test_bwd.py      (4 条回归的边界点)
    PR 地址: https://github.com/yangsichan/tilelang-asc/pull/36
    (本套件独立于 mla/ 目录, 两者无关联)

算子契约 (用户规格)
    计算属性 (静态): num_heads_q = 64, num_heads_kv = 1, head_dim = 512,
        scaling = 1/sqrt(512) (kernel 默认), 无独立因果掩码
        (因果与无效位置由 Indices 控制), sink = True
    可变参数:
        nq   ∈ [1, 64k], 无整除约束 (支持非对齐 sequence-packing, 如 4017)
        nk   ∈ [1, 64k], 无整除约束
        topk ∈ [64, 2048] 且 topk % 64 == 0 (v4.1 要求)
    输入: Q [nq,64,512] BF16, KV [nk,512] BF16, Indices [nq,topk] INT32
          (无效索引 -1), O [nq,64,512] BF16, dO [nq,64,512] BF16,
          LSE [nq,64] FP32, Sink [64] FP32
    输出: dQ [nq,64,512] BF16, dKV [nk,512] BF16, dSink [64] FP32
    调用层 workspace (kernel 13 参中的 3 个): Delta [nq,64] FP32,
        LSE_tot [nq,64] FP32, dKV_accum [nk,512] FP32 (atomic 累积, 每次
        调用前须清零 — 性能计时口径含该清零, 对齐 PR example)

kernel 约束 (不满足会在用例表中直接报错)
    1. topk % 64 == 0; nb = topk // 64, nb = 1 (topk=64) 有专门安全路径;
    2. nq / nk 任意正数 (含 nq < core_count 的 SyncAll 安全路径与全无效行);
    3. core_count: 上游默认 36 (Ascend 950DT), 本测试运行时自动取
       torch.npu.get_device_properties().cube_core_num 适配 (28 核卡传 28)。

精度判据 (逐元素): |out - ref| <= atol + rtol * |ref|
    参考实现: 分块 FP32 PyTorch (前向 O/LSE + 反向 dQ/dKV/dSink, 对齐 PR);
    dQ / dKV (BF16 输出): atol = rtol = 3e-2 (BF16 梯度累积余量);
    dSink (FP32 输出):    atol = rtol = 1e-2;
    nq > 4096 的 shape 仅做 kernel 冒烟 + 有限性检查 (FP32 参考 CPU 分钟级,
    大 shape 精度由 nq <= 4096 用例覆盖 — 对齐 PR example 的 check 阈值)。

运行环境
    - Ascend NPU 服务器: CANN + torch_npu + tilelang (tilelang.ascend)

运行方式
    pytest flashmla/test_flashmla_bwd.py -v -s               # 全部 (correctness + perf)
    pytest flashmla/test_flashmla_bwd.py -v -k "not perf"    # 跳过性能用例
    pytest flashmla/test_flashmla_bwd.py -v -k "q4096"       # 按 case id / shape 过滤

性能口径
    do_bench(msprof_detail, warmup=5, repeat=10) — 对齐 PR example_bwd 默认口径;
    PERF_ROUNDS 全局环境变量控制多轮 do_bench 取中位数 (默认 1 轮 = PR 口径);
    计时 fn 含 dKV_accum/dSink 的 zero_ 清零 (atomic 语义, 对齐 PR);
    TFLOPS = 5 * 2 * nq * 64 * topk * 512 (5 个 GEMM, PR 口径)。
"""

import math
import os
import statistics
import sys

import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import torch
    import torch_npu  # noqa: F401  导入即注册 npu 设备
    import tilelang
    from tilelang.profiler import do_bench
    from kernel_bwd import sparse_attention_bwd
except ImportError as exc:  # pragma: no cover - 仅在依赖缺失的环境触发
    pytest.skip(f"缺少运行依赖 (tilelang / torch / torch_npu), 跳过 FlashMLA bwd 测试: {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. 输入生成与 FP32 参考实现
#    逐字复制自 PR example_bwd.py (make_causal_inputs /
#    ref_sparse_mla_fwd_and_bwd), 如需同步上游更新, 整段替换本节即可。
# ---------------------------------------------------------------------------

SCALE = 512 ** -0.5  # 规格: scaling = 1/sqrt(dim), dim=512 (kernel 默认)


def make_causal_inputs(nq, nk, topk, *, seed=42, include_all_invalid=False):
    """生成 BF16 Q/KV/dO, causal-like 稀疏 int32 indices, FP32 sink (CPU)."""

    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((nq, 64, 512), generator=gen, dtype=torch.bfloat16) * 0.25
    kv = torch.randn((nk, 512), generator=gen, dtype=torch.bfloat16) * 0.25
    do = torch.randn((nq, 64, 512), generator=gen, dtype=torch.bfloat16) * 0.25
    sink = torch.randn((64,), generator=gen, dtype=torch.float32) * 0.5

    indices = torch.full((nq, topk), -1, dtype=torch.int32)
    for qi in range(nq):
        upper = max(1, min(nk, ((qi + 1) * nk + nq - 1) // nq))
        n_valid = min(topk, upper)
        perm = torch.randperm(upper, generator=gen, dtype=torch.int32)[:n_valid]
        indices[qi, :n_valid] = perm
    if include_all_invalid and nq > 0:
        indices[0::4].fill_(-1)
    return q, kv, indices, do, sink


def ref_sparse_mla_fwd_and_bwd(q_bf16, kv_bf16, indices_i32, do_bf16, sink_fp32, scale, *, sink=True, chunk=128):
    """分块 FP32 PyTorch 参考: 前向 (O, LSE) + 反向 (dQ, dKV, dSink)."""

    nq = q_bf16.shape[0]
    nk = kv_bf16.shape[0]
    kv = kv_bf16.float()
    o_out = torch.empty_like(q_bf16)
    lse_out = torch.empty((nq, 64), dtype=torch.float32)
    dq_out = torch.empty_like(q_bf16)
    dkv_acc = torch.zeros((nk, 512), dtype=torch.float32)
    dsink_acc = torch.zeros((64,), dtype=torch.float32)

    for start in range(0, nq, chunk):
        end = min(nq, start + chunk)
        q = q_bf16[start:end].float()
        do = do_bf16[start:end].float()
        idx = indices_i32[start:end]
        invalid = (idx < 0) | (idx >= nk)
        safe_idx = idx.masked_fill(invalid, 0).long()
        focused_kv = kv[safe_idx]  # [c, topk, 512]

        logits = torch.matmul(q, focused_kv.transpose(-1, -2)) * scale
        logits = logits.masked_fill(invalid[:, None, :], float("-inf"))
        lse_raw = torch.logsumexp(logits, dim=-1)
        all_inv = invalid.all(dim=-1)
        lse_raw = torch.where(all_inv[:, None], torch.full_like(lse_raw, float("inf")), lse_raw)

        if sink:
            s_col = sink_fp32.view(1, 64, 1).expand(end - start, 64, 1)
            logits_ext = torch.cat([logits, s_col], dim=-1)
            probs_ext = torch.softmax(logits_ext, dim=-1)
            probs = probs_ext[..., :-1]
            p_sink = probs_ext[..., -1]
        else:
            probs = torch.softmax(logits, dim=-1)
            probs = torch.where(all_inv[:, None, None], torch.zeros_like(probs), probs)
            p_sink = None

        o = torch.matmul(probs, focused_kv)
        delta = (o * do).sum(dim=-1)
        dp = torch.matmul(do, focused_kv.transpose(-1, -2))
        ds = probs * (dp - delta[..., None]) * scale
        dq = torch.matmul(ds, focused_kv)
        dkv_chunk = torch.matmul(probs.transpose(-1, -2), do) + torch.matmul(ds.transpose(-1, -2), q)

        o_out[start:end] = o.to(torch.bfloat16)
        lse_out[start:end] = lse_raw
        dq_out[start:end] = dq.to(torch.bfloat16)
        valid_mask = (~invalid).reshape(-1)
        dkv_acc.index_add_(0, safe_idx.reshape(-1)[valid_mask], dkv_chunk.reshape(-1, 512)[valid_mask])
        if sink:
            dsink_acc += -(p_sink * delta).sum(dim=0)

    return o_out, lse_out, dq_out, dkv_acc.to(torch.bfloat16), dsink_acc


# ---------------------------------------------------------------------------
# 2. shape 泛化用例表 (用户规格)
#    静态: H=64, H_kv=1, D=512, scaling=1/sqrt(512), sink=True (全表统一),
#          无 causal (Indices 控制, 输入生成 causal-like 对齐 PR)
#    nq/nk ∈ [1, 64k] 无整除约束, 建议值 2048/4096/8192/16384/32768;
#    topk ∈ [64, 2048] 且 %64==0
#    字段:
#        shapes       [(nq, nk, topk), ...], 至少 1 组
#        all_invalid  默认 False; True 时 1/4 行 indices 全 -1 (无效行覆盖,
#                     PR test_bwd 回归点)
#        perf         是否纳入性能用例, 默认 False
#        seed         随机种子, 默认 42
#        atol/rtol    精度容差, 默认按输出类型 (dQ/dKV 3e-2, dSink 1e-2)
# ---------------------------------------------------------------------------

NQ_MIN, NQ_MAX = 1, 65536
NK_MIN, NK_MAX = 1, 65536
TOPK_MIN, TOPK_MAX = 64, 2048
BLOCK_TOPK = 64          # topk % 64 == 0 (v4.1 要求)
CHECK_MAX_NQ = 4096      # nq <= 4096 做完整 FP32 参考校验 (对齐 PR check 阈值)

DEFAULT_RTOL_BF16 = 3e-2   # dQ / dKV (BF16 输出)
DEFAULT_ATOL_BF16 = 3e-2
DEFAULT_RTOL_FP32 = 1e-2   # dSink (FP32 输出)
DEFAULT_ATOL_FP32 = 1e-2

PERF_WARMUP = 5      # PR example_bwd 默认口径
PERF_REPEAT = 10

FLASHMLA_BWD_CASES = [
    # -- PR test_bwd 回归边界 (小 shape, 秒级) --
    dict(shapes=[(65, 95, 128)], all_invalid=True),   # PR: 全无效索引行 (-1)
    dict(shapes=[(65, 128, 64)]),                     # PR: topk=64 (nb=1, 规格下界)
    dict(shapes=[(4, 128, 128)]),                     # PR: nq < core_count (SyncAll 安全)
    # -- 规格主 shape: nq = nk 建议值系列 (topk=640, PR 基准口径) --
    dict(shapes=[(2048, 2048, 640)], perf=True),
    dict(shapes=[(4096, 4096, 640)], perf=True),      # PR 基准 (baseline 镜像)
    dict(shapes=[(8192, 8192, 640)], perf=True),
    dict(shapes=[(16384, 16384, 640)], perf=True),
    dict(shapes=[(32768, 32768, 640)], perf=True),    # nq/nk 上界 (64k)
    # -- topk 维度覆盖 --
    dict(shapes=[(4096, 4096, 128)]),                 # 小 topk
    dict(shapes=[(4096, 4096, 2048)], perf=True),     # topk 上界 (baseline 镜像)
    # -- 非对齐 / 非方阵 (nq/nk 无整除约束) --
    dict(shapes=[(4017, 4019, 640)], perf=True),      # PR 非对齐 (baseline 镜像)
    dict(shapes=[(4096, 8192, 2048)], perf=True),     # nq < nk 非方阵 (baseline 镜像)
    dict(shapes=[(16384, 8192, 640)]),                # nq > nk 非方阵
]


# ---------------------------------------------------------------------------
# 3. 用例校验 / kernel 编译缓存
# ---------------------------------------------------------------------------

def _case_id(cfg: dict) -> str:
    """生成可读且可用于 pytest -k 过滤的 case id (小写)."""
    parts = []
    for nq, nk, topk in cfg["shapes"]:
        parts.append(f"q{nq}-k{nk}-t{topk}")
    tag = "flashmla_bwd_" + "_".join(parts)
    if cfg.get("all_invalid"):
        tag += "_allinv"
    return tag.lower()


def validate_case(cfg: dict) -> None:
    """静态校验 shape 配置满足 kernel 硬性约束与泛化规格范围."""
    tag = _case_id(cfg)
    shapes = cfg.get("shapes")
    if not shapes:
        raise ValueError(f"[{tag}] shapes 不能为空")
    for nq, nk, topk in shapes:
        if not (NQ_MIN <= nq <= NQ_MAX):
            raise ValueError(f"[{tag}] nq={nq} 超出规格范围 [{NQ_MIN}, {NQ_MAX}]")
        if not (NK_MIN <= nk <= NK_MAX):
            raise ValueError(f"[{tag}] nk={nk} 超出规格范围 [{NK_MIN}, {NK_MAX}]")
        if not (TOPK_MIN <= topk <= TOPK_MAX):
            raise ValueError(f"[{tag}] topk={topk} 超出规格范围 [{TOPK_MIN}, {TOPK_MAX}]")
        if topk % BLOCK_TOPK != 0:
            raise ValueError(f"[{tag}] topk={topk} 必须能被 {BLOCK_TOPK} 整除 (v4.1 要求)")


def _cube_core_num() -> int:
    """运行时 cube 核数 (kernel core_count 适配; 上游默认 36 为 950DT)."""
    try:
        return torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num
    except Exception:
        return 28


_KERNEL_CACHE = {}


def build_flashmla_bwd_kernel(cfg: dict, nq: int, nk: int, topk: int):
    """编译 (并缓存) kernel; 按 shape 静态编译, core_count 自动适配本机核数."""
    key = (nq, nk, topk, _cube_core_num())
    if key not in _KERNEL_CACHE:
        validate_case(cfg)
        print(
            f"[compile] {_case_id(cfg)} 编译 shape: nq={nq}, nk={nk}, topk={topk}, "
            f"core_count={key[3]} ...",
        )
        func = sparse_attention_bwd(nq, nk, topk, scale=SCALE, sink=True, core_count=key[3])
        _KERNEL_CACHE[key] = tilelang.compile(func, target="ascend")
    return _KERNEL_CACHE[key]


def make_workspaces(nq, nk, device):
    """调用层 workspace 与输出张量 (对齐 PR example_bwd 的分配方式)."""
    delta = torch.empty((nq, 64), dtype=torch.float32, device=device)
    lse_tot = torch.empty((nq, 64), dtype=torch.float32, device=device)
    dkv_accum = torch.zeros((nk, 512), dtype=torch.float32, device=device)
    return delta, lse_tot, dkv_accum


# ---------------------------------------------------------------------------
# 4. pytest 用例
# ---------------------------------------------------------------------------

CASE_IDS = [_case_id(c) for c in FLASHMLA_BWD_CASES]
PERF_CASES = [c for c in FLASHMLA_BWD_CASES if c.get("perf")]
PERF_IDS = [_case_id(c) for c in PERF_CASES]


@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


def test_case_configs_satisfy_kernel_constraints():
    """静态校验用例表满足 kernel 硬性约束与规格范围 (无需 NPU, 秒级)."""
    assert FLASHMLA_BWD_CASES, "FLASHMLA_BWD_CASES 用例表不能为空"
    for cfg in FLASHMLA_BWD_CASES:
        validate_case(cfg)


@pytest.mark.parametrize("cfg", FLASHMLA_BWD_CASES, ids=CASE_IDS)
def test_flashmla_bwd_correctness(cfg, npu_device):
    """正确性用例: tilelang kernel 输出 vs 分块 FP32 参考 (前向 O/LSE 由参考生成).

    判据 (逐元素): |out - ref| <= atol + rtol * |ref|;
    nq <= 4096 完整校验 dQ/dKV/dSink; nq > 4096 冒烟 (跑通 + 有限性,
    FP32 参考 CPU 分钟级, 大 shape 精度由小 shape 用例覆盖)。
    """
    atol_bf16 = cfg.get("atol_bf16", DEFAULT_ATOL_BF16)
    rtol_bf16 = cfg.get("rtol_bf16", DEFAULT_RTOL_BF16)
    atol_fp32 = cfg.get("atol_fp32", DEFAULT_ATOL_FP32)
    rtol_fp32 = cfg.get("rtol_fp32", DEFAULT_RTOL_FP32)

    for nq, nk, topk in cfg["shapes"]:
        kernel = build_flashmla_bwd_kernel(cfg, nq, nk, topk)
        q_c, kv_c, idx_c, do_c, sink_c = make_causal_inputs(
            nq, nk, topk, seed=cfg.get("seed", 42),
            include_all_invalid=cfg.get("all_invalid", False),
        )

        if nq <= CHECK_MAX_NQ:
            o_c, lse_c, dq_ref, dkv_ref, dsink_ref = ref_sparse_mla_fwd_and_bwd(
                q_c, kv_c, idx_c, do_c, sink_c, SCALE, sink=True
            )
            o, lse = o_c.to(npu_device), lse_c.to(npu_device)
        else:
            # 大 shape: 参考 CPU 分钟级 — O/LSE 随机 (数值不影响 kernel 数据流),
            # 仅做冒烟 + 有限性; 输出 isfinite 检查。
            o = (torch.randn((nq, 64, 512), dtype=torch.bfloat16) * 0.25).to(npu_device)
            lse = torch.zeros((nq, 64), dtype=torch.float32, device=npu_device)
            dq_ref = dkv_ref = dsink_ref = None

        q, kv, do, indices, sink_t = (
            t.to(npu_device) for t in (q_c, kv_c, do_c, idx_c, sink_c)
        )
        dq = torch.empty_like(q)
        dkv = torch.empty_like(kv)
        dsink = torch.zeros((64,), dtype=torch.float32, device=npu_device)
        delta, lse_tot, dkv_accum = make_workspaces(nq, nk, npu_device)

        kernel(q, kv, o, do, indices, lse, sink_t, delta, lse_tot, dq, dkv_accum, dkv, dsink)
        torch.npu.synchronize()

        tag = f"{_case_id(cfg)} nq={nq} nk={nk} topk={topk}"
        assert torch.isfinite(dq.float().cpu()).all(), f"[{tag}] dQ 含 NaN/Inf"
        assert torch.isfinite(dkv.float().cpu()).all(), f"[{tag}] dKV 含 NaN/Inf"

        if dq_ref is None:
            print(f"[correctness] {tag}: 冒烟 PASS (nq > {CHECK_MAX_NQ}, 仅有限性检查)")
            continue

        for name, out, ref, atol, rtol in (
            ("dQ", dq, dq_ref, atol_bf16, rtol_bf16),
            ("dKV", dkv, dkv_ref, atol_bf16, rtol_bf16),
            ("dSink", dsink, dsink_ref, atol_fp32, rtol_fp32),
        ):
            out_f, ref_f = out.float().cpu(), ref.float().cpu()
            max_abs = (out_f - ref_f).abs().max().item()
            assert torch.allclose(out_f, ref_f, rtol=rtol, atol=atol), (
                f"[{tag}] {name} 数值超出容差: 存在元素 |out-ref| > atol + rtol*|ref| "
                f"(atol={atol:g}, rtol={rtol:g}), max_abs_diff={max_abs:.4e}"
            )
            print(f"[correctness] {tag} {name}: max_abs={max_abs:.4e} "
                  f"(atol={atol:g}, rtol={rtol:g}) PASS")


def _bench_us(fn):
    """单次 do_bench 计时, 返回微秒 (兼容 msprof 统计对象与 float 两种返回)."""
    prof = do_bench(fn, backend=os.environ.get("FLASHMLA_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _rounds_us(fn):
    """PERF_ROUNDS 全局变量控制多轮 do_bench 取中位数 (默认 1 轮 = PR 口径)."""
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for r in range(rounds):
        us = _bench_us(fn)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {r + 1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


@pytest.mark.parametrize("cfg", PERF_CASES, ids=PERF_IDS)
def test_flashmla_bwd_perf(cfg, npu_device):
    """性能用例: 平均时延 / TFLOPS (可用 -k "not perf" 跳过).

    计时口径对齐 PR example_bwd: fn 含 dKV_accum/dSink 清零 (atomic 语义),
    O/LSE 随机生成 (数值不影响设备侧耗时); warmup=5 / repeat=10;
    TFLOPS = 5 * 2 * nq * 64 * topk * 512 (5 个 GEMM)。
    """
    for nq, nk, topk in cfg["shapes"]:
        kernel = build_flashmla_bwd_kernel(cfg, nq, nk, topk)
        q_c, kv_c, idx_c, do_c, sink_c = make_causal_inputs(nq, nk, topk, seed=cfg.get("seed", 42))
        q, kv, do, indices, sink_t = (
            t.to(npu_device) for t in (q_c, kv_c, do_c, idx_c, sink_c)
        )
        # O/LSE 随机 (perf 不校验数值, 数值不影响 kernel 数据流/耗时)
        o = (torch.randn((nq, 64, 512), dtype=torch.bfloat16) * 0.25).to(npu_device)
        lse = torch.zeros((nq, 64), dtype=torch.float32, device=npu_device)
        delta, lse_tot, dkv_accum = make_workspaces(nq, nk, npu_device)
        dq = torch.empty_like(q)
        dkv = torch.empty_like(kv)
        dsink = torch.zeros((64,), dtype=torch.float32, device=npu_device)

        def fn():
            dkv_accum.zero_()
            dsink.zero_()
            kernel(q, kv, o, do, indices, lse, sink_t, delta, lse_tot, dq, dkv_accum, dkv, dsink)

        fn()  # 预热 (首次调用包含 workspace 初始化)
        torch.npu.synchronize()

        flops = 5.0 * 2.0 * nq * 64.0 * topk * 512.0
        tl_us = _rounds_us(fn)
        n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
        suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
        print(f"[perf][tilelang] {_case_id(cfg)} nq={nq} nk={nk} topk={topk}: "
              f"{tl_us:.3f} us | {flops / (tl_us * 1e-6) / 1e12:.1f} TFLOPS{suffix}")

        assert tl_us > 0, "性能计时结果异常 (<= 0 us)"
