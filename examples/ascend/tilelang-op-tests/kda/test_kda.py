# -*- coding: utf-8 -*-
"""KDA (Kimi Delta Attention) chunk prefill 算子 pytest 测试脚本 (自包含, 不依赖原测试工程).

来源参考 (shakespearjia/tilelang, 分支 kdaSupport, examples/ascend/kda):
    - kernel 实现:   kda_prefill.py (本目录逐字复制, 无改动; ~1600 行)
    - 正确性/参考:   run_prefill.py (kda_ref + 输入生成 + 容差判定, 整合进本文件)
    - 性能口径:      run_prefill.py --mode bench (msprof, 8 预热 / 20 重复)
    仓库地址: https://github.com/shakespearjia/tilelang/tree/kdaSupport/examples/ascend/kda

说明
    KDA 是 Kimi K2/K3 的 Delta Rule 线性注意力: 每 token 状态按 ``exp(g)``
    衰减, delta rule 沿 ``k`` 写入 ``beta * (v - k^T S)``, 输出读 ``q^T S``。
    kernel 按块 (BT=64) 分三个阶段 (prepare / state / output) 执行,
    对齐模式 (序列长度均为 64 的倍数) 走全 chunk Cube 路径,
    非 64 对齐走 varlen 路径 (尾部短 chunk 零填充)。

契约 (kernel 固定)
    B=1 (packed BSND), H=HV 且为偶数, K=V=128, BT=64, BF16 激活,
    FP32 raw-gate 参数, sigmoid gate 下界 -5; num_seqs <= 1024;
    cu_seqlens [N+1] int64 (省略时为单序列 [0, T]);
    初始/最终状态 FP32 [N, H, 128, 128]; grid = AIC 核数 (自动取设备核数,
    28 核卡上 _device_core_count() 返回 28)。

运行环境
    - Ascend NPU 服务器: CANN + torch_npu + tilelang (tilelang.ascend)
    - 实际测试卡 28 个 cube 核心

运行方式
    pytest kda/test_kda.py -v -s               # 全部用例
    pytest kda/test_kda.py -v -k "not perf"    # 跳过性能用例
    pytest kda/test_kda.py -v -k "t16384"      # 按 shape 过滤

精度规格 (上游 run_prefill.py 口径)
    逐元素 |out - ref| <= atol + rtol * |ref|, atol = rtol = 2^-6,
    匹配率 >= 99%, max_abs <= 1.0 (mixed tolerance, BF16 行);

环境变量
    KDA_BENCH_BACKEND    性能计时 backend, 默认 msprof (上游 run_prefill.py 口径)

shape 泛化用例表 (KDA_CASES) 当前为上游 15 个 correctness shape + varlen 样本 +
    上游 smoke (128, 1, 2) + bench shape (16384, 1, 96); 具体泛化规格确认后
    直接替换/扩充该表即可。
"""

import argparse  # noqa: F401
import functools
import math
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import pytest

try:
    import torch
    import tilelang
    from kda_prefill import (
        ATTN_SCALE,
        BLOCK_T,
        DIM_K,
        DIM_V,
        DT_LOWER_BOUND,
        HEADS,
        SEQ_LEN,
        KDAChunkPrefill,
    )
except ImportError as exc:  # pragma: no cover - 仅在依赖缺失的环境触发
    pytest.skip(f"缺少运行依赖 (tilelang / torch): {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. 常量
# ---------------------------------------------------------------------------

PERF_WARMUP = 8      # 上游 run_prefill.py 口径
PERF_REPEAT = 20
SEED_BASE = 20260808

# 上游 _BF16 容差 (mixed tolerance)
BF16_TOL = {"atol": 2**-6, "rtol": 2**-6, "ratio": 0.99, "limit": 1.0}


# ---------------------------------------------------------------------------
# 2. kda_ref 参考实现 (上游 run_prefill.py 逐字整合)
# ---------------------------------------------------------------------------

def kda_ref(
    q, k, v, g, beta,
    initial_state=None, cu_seqlens=None, cu_seqlens_cpu=None,
    a_log=None, dt_bias=None,
    *, scale=None, raw_gate=False, lower_bound=None, beta_sigmoid=False,
    allow_neg_eigval=False, l2norm=False, state_v_first=False,
    scale_state_only=False,
):
    """KDA 递推的独立 CPU FP32 参考实现 (上游 run_prefill.py)."""
    import torch.nn.functional as F

    dtype = torch.float32
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    group = v.shape[2] // q.shape[2]
    if cu_seqlens is None:
        rows = list(range(q.shape[0]))
        starts, lengths = [0] * q.shape[0], [q.shape[1]] * q.shape[0]
    else:
        bounds = (cu_seqlens if cu_seqlens_cpu is None else cu_seqlens_cpu).tolist()
        rows, starts = [0] * (len(bounds) - 1), bounds[:-1]
        lengths = [end - start for start, end in zip(bounds[:-1], bounds[1:], strict=True)]
    g = g.to(dtype)
    if raw_gate:
        heads, dim = v.shape[2], q.shape[-1]
        x = g + (0.0 if dt_bias is None else dt_bias.to(dtype).view(heads, dim))
        rate = a_log.to(dtype).exp()[:, None]
        g = lower_bound * torch.sigmoid(rate * x) if lower_bound is not None else -rate * F.softplus(x)
    beta = beta.to(dtype)
    if beta_sigmoid:
        beta = torch.sigmoid(beta) * (2.0 if allow_neg_eigval else 1.0)
    longest = max(lengths, default=0)
    chunk = 1 if longest <= 1 else 16
    order = sorted(range(len(lengths)), key=lambda sequence: -lengths[sequence])
    row = torch.tensor([rows[s] for s in order], dtype=torch.long, device=q.device)
    start = torch.tensor([starts[s] for s in order], dtype=torch.long, device=q.device)
    length = torch.tensor([lengths[s] for s in order], dtype=torch.long, device=q.device)
    if initial_state is None:
        state = torch.zeros(len(order), v.shape[2], q.shape[-1], v.shape[-1], dtype=dtype, device=q.device)
    else:
        state = initial_state[order].to(dtype)
        state = state.transpose(-1, -2).contiguous() if state_v_first else state
    output = torch.zeros_like(v)
    offset = torch.arange(chunk, device=q.device)
    inclusive = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    strict = inclusive.tril(-1)
    running = len(order)
    for first in range(0, longest, chunk):
        while lengths[order[running - 1]] <= first:
            running -= 1
        r = row[:running, None]
        valid = first + offset < length[:running, None]
        t = (start[:running, None] + first + offset).clamp(max=q.shape[1] - 1)
        mask = valid.to(dtype)[..., None]
        q_c = q[r, t].to(dtype).repeat_interleave(group, dim=2)
        k_c = k[r, t].to(dtype).repeat_interleave(group, dim=2)
        if l2norm:
            q_c = q_c * torch.rsqrt(q_c.square().sum(-1, keepdim=True) + 1e-6)
            k_c = k_c * torch.rsqrt(k_c.square().sum(-1, keepdim=True) + 1e-6)
        q_c = q_c.transpose(1, 2)
        q_state = q_c * scale
        q_attn = q_c if scale_state_only else q_state
        k_c = (k_c * mask[..., None]).transpose(1, 2)
        v_c = (v[r, t].to(dtype) * mask[..., None]).transpose(1, 2)
        step = (beta[r, t] * mask).transpose(1, 2)
        log_decay = (g[r, t] * mask[..., None]).transpose(1, 2).cumsum(2)
        live = state[:running]
        gap = log_decay[..., :, None, :] - log_decay[..., None, :, :]
        weight = gap.masked_fill(~inclusive[..., None], -torch.inf).exp()
        system = step[..., None] * torch.einsum("nhic,nhijc,nhjc->nhij", k_c, weight, k_c)
        system = system.masked_fill(~strict, 0.0)
        decayed = log_decay.exp()
        rhs = step[..., None] * (v_c - (k_c * decayed) @ live)
        written = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        attention = torch.einsum("nhic,nhijc,nhjc->nhij", q_attn, weight, k_c)
        out = ((q_state * decayed) @ live + attention @ written).transpose(1, 2)
        carry = (log_decay[..., -1:, :] - log_decay).exp()
        live = decayed[..., -1, :, None] * live + (k_c * carry).transpose(-1, -2) @ written
        state[:running] = live
        output[r.expand_as(t)[valid], t[valid]] = out[valid].to(v.dtype)
    final = torch.empty_like(state)
    final[order] = state
    final = final.transpose(-1, -2) if state_v_first else final
    return output, final.float()


# ---------------------------------------------------------------------------
# 3. 输入生成与 varlen 工具 (上游 run_prefill.py 整合)
# ---------------------------------------------------------------------------

def _randn_inputs(device, total, heads, seed):
    """bf16 安全随机输入 (上游 _randn_inputs)."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    shape = (1, total, heads, DIM_K)
    q = (torch.randn(shape, generator=generator) * 0.1).to(torch.bfloat16)
    k = (torch.randn(shape, generator=generator) * 0.1).to(torch.bfloat16)
    v = (torch.randn(shape, generator=generator) * 0.1).to(torch.bfloat16)
    raw_g = torch.randn(shape, generator=generator) * 0.02 - 0.5
    beta = torch.sigmoid(torch.randn(shape[:-1], generator=generator)).to(torch.bfloat16)
    a_log = torch.randn((heads,), generator=generator) * 0.1
    dt_bias = torch.randn((heads * DIM_K,), generator=generator) * 0.1
    return tuple(tensor.to(device) for tensor in (q, k, v, raw_g, beta, a_log, dt_bias))


def _varlen_lengths(total, num_seqs):
    """[75%, 125%] 带内的确定性变长序列 (上游 _varlen_lengths)."""
    if total % num_seqs:
        raise ValueError(f"T={total} is not divisible by N={num_seqs}")
    base = total // num_seqs
    low = (base * 3 + 3) // 4
    high = (base * 5) // 4
    if low < 1 or low > high:
        raise ValueError(f"empty varlen band for T={total} N={num_seqs}")
    if num_seqs == 1:
        lengths = [total]
    else:
        span = high - low
        lengths = [low + span * index // (num_seqs - 1) for index in range(num_seqs)]
    delta = total - sum(lengths)
    cursor = 0
    steps = 0
    limit = num_seqs * (high - low + 1) + 1
    while delta != 0:
        if steps >= limit:
            raise ValueError(f"cannot fit T={total} N={num_seqs} into [{low}, {high}]")
        index = cursor % num_seqs
        cursor += 1
        steps += 1
        if delta > 0 and lengths[index] < high:
            lengths[index] += 1
            delta -= 1
        elif delta < 0 and lengths[index] > low:
            lengths[index] -= 1
            delta += 1
    if all(length % BLOCK_T == 0 for length in lengths):
        for index, length in enumerate(lengths):
            if length >= high:
                continue
            donor = next(
                (other for other, donor_length in enumerate(lengths) if other != index and donor_length > low),
                None,
            )
            if donor is None:
                continue
            lengths[index] += 1
            lengths[donor] -= 1
            break
    if sum(lengths) != total or any(length < low or length > high for length in lengths):
        raise ValueError(f"varlen lengths for T={total} N={num_seqs} left the 75%..125% band")
    if all(length % BLOCK_T == 0 for length in lengths):
        raise ValueError(f"varlen lengths for T={total} N={num_seqs} are all multiples of 64")
    return lengths


def _cu_seqlens_from_lengths(lengths, device):
    host = [0]
    for length in lengths:
        host.append(host[-1] + length)
    return torch.tensor(host, dtype=torch.int64, device=device), host


def _cu_seqlens(num_seqs, seq_len, device):
    tensor, _host = _cu_seqlens_from_lengths([seq_len] * num_seqs, device)
    return tensor


# ---------------------------------------------------------------------------
# 4. shape 泛化用例表
#    TODO(shape 泛化规格): 当前为上游 _CORRECTNESS 15 个 shape + smoke + bench,
#    规格确认后直接替换/扩充本表。字段说明:
#        total / num_seqs / heads    (total, num_seqs, heads); total 需被
#                                   num_seqs 整除, 对齐模式下 seq 需为 64 的倍数
#        varlen              默认 False; True 时每序列长度在 [75%, 125%] 带,
#                            至少一条非 64 对齐, kernel 走 varlen 路径
#        seed                随机种子偏移, 默认 0 (加 SEED_BASE)
#        perf                是否纳入性能用例, 默认 False
# ---------------------------------------------------------------------------

KDA_CASES = [
    # -- 上游 smoke: 最小 shape (128, 1, 2), 单序列 128 token = 2 chunk --
    dict(total=128, num_seqs=1, heads=2),
    # -- 上游 _CORRECTNESS 前 5 (小/中) --
    dict(total=1024, num_seqs=16, heads=12),
    dict(total=2048, num_seqs=16, heads=48),
    dict(total=2048, num_seqs=32, heads=24),
    dict(total=4096, num_seqs=16, heads=12),
    dict(total=4096, num_seqs=32, heads=24),
    # -- 上游 _CORRECTNESS 后 5 (大) --
    dict(total=8192, num_seqs=64, heads=12),
    dict(total=16384, num_seqs=32, heads=24),
    dict(total=32768, num_seqs=64, heads=48),
    dict(total=32768, num_seqs=128, heads=12),
    dict(total=65536, num_seqs=128, heads=96),
    # -- varlen 样本 (非 64 对齐 → varlen 路径) --
    dict(total=1024, num_seqs=4, heads=12, varlen=True),
    dict(total=4096, num_seqs=8, heads=24, varlen=True),
    # -- 上游 bench shape (大, perf) --
    dict(total=16384, num_seqs=1, heads=96, perf=True),
    dict(total=32768, num_seqs=64, heads=48, perf=True),
]


def _case_id(cfg):
    parts = [f"t{cfg['total']}", f"n{cfg['num_seqs']}", f"h{cfg['heads']}"]
    if cfg.get("varlen"):
        parts.append("vl")
    return ("kda_" + "_".join(parts)).lower()


def validate_case(cfg):
    tag = _case_id(cfg)
    total, num_seqs, heads = cfg["total"], cfg["num_seqs"], cfg["heads"]
    if total <= 0 or num_seqs <= 0 or heads <= 0:
        raise ValueError(f"[{tag}] total/num_seqs/heads 必须为正")
    if total % num_seqs:
        raise ValueError(f"[{tag}] T={total} 不能被 N={num_seqs} 整除")
    if heads % 2:
        raise ValueError(f"[{tag}] H={heads} 必须为偶数 (kernel 约束 H=HV 且偶)")
    if not cfg.get("varlen"):
        seq_len = total // num_seqs
        if seq_len % BLOCK_T:
            raise ValueError(f"[{tag}] 对齐模式 seq={seq_len} 不是 {BLOCK_T} 的倍数")
    if num_seqs > 1024:
        raise ValueError(f"[{tag}] num_seqs 超过 kernel 上限 1024")


CASE_IDS = [_case_id(c) for c in KDA_CASES]
PERF_CASES = [c for c in KDA_CASES if c.get("perf")]
PERF_IDS = [_case_id(c) for c in PERF_CASES]


# ---------------------------------------------------------------------------
# 5. 容差判定 (上游 _mixed_tolerance)
# ---------------------------------------------------------------------------

def _mixed_tolerance(actual, expected):
    bound = BF16_TOL
    got = actual.detach().float().cpu()
    ref = expected.detach().float().cpu()
    if got.shape != ref.shape:
        return {"pass": False, "error": f"shape {tuple(got.shape)} != {tuple(ref.shape)}"}
    diff = (got - ref).abs()
    matched = diff <= bound["atol"] + bound["rtol"] * ref.abs()
    max_abs = float(diff.max()) if diff.numel() else 0.0
    ratio = float(matched.float().mean()) if matched.numel() else 1.0
    return {
        "pass": ratio >= bound["ratio"] and max_abs <= bound["limit"],
        "matched_ratio": ratio,
        "max_abs": max_abs,
        "atol": bound["atol"],
        "rtol": bound["rtol"],
    }


# ---------------------------------------------------------------------------
# 6. pytest 用例
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_op_timeout_ms(30000)
    return torch.device("npu")


def test_case_configs_satisfy_kernel_constraints():
    assert KDA_CASES, "KDA_CASES 用例表不能为空"
    for cfg in KDA_CASES:
        validate_case(cfg)


@pytest.mark.parametrize("cfg", KDA_CASES, ids=CASE_IDS)
def test_kda_correctness(cfg, npu_device):
    """正确性: KDAChunkPrefill 输出 (attn, final) vs kda_ref CPU FP32 参考.

    判据 (mixed tolerance, 上游口径):
    |out - ref| <= atol + rtol * |ref|  (atol=rtol=2^-6),
    匹配率 >= 99%, max_abs <= 1.0.
    """
    op = KDAChunkPrefill(cfg["heads"])
    total = cfg["total"]
    seed = SEED_BASE + cfg.get("seed", 0)
    if cfg.get("varlen"):
        lengths = _varlen_lengths(total, cfg["num_seqs"])
        cu, _ = _cu_seqlens_from_lengths(lengths, npu_device)
    else:
        cu = _cu_seqlens(cfg["num_seqs"], total // cfg["num_seqs"], npu_device) if cfg["num_seqs"] > 1 else None

    inputs = _randn_inputs(npu_device, total, cfg["heads"], seed)
    if cu is None:
        attn, final = op(*inputs)
    else:
        attn, final = op(*inputs, cu_seqlens=cu)
    torch.npu.synchronize()

    q, k, v, raw_g, beta, a_log, dt_bias = (t.detach().to("cpu") for t in inputs)
    cu_cpu = None if cu is None else cu.detach().to("cpu")
    expected_o, expected_final = kda_ref(
        q, k, v, raw_g, beta, None, cu_cpu, cu_cpu, a_log, dt_bias,
        scale=float(ATTN_SCALE), raw_gate=True, lower_bound=float(DT_LOWER_BOUND),
        scale_state_only=False,
    )

    ro = _mixed_tolerance(attn, expected_o)
    rf = _mixed_tolerance(final, expected_final)
    assert ro["pass"], f"kda_o: max_abs={ro.get('max_abs', -1):.3e}, matched={ro.get('matched_ratio', 0):.4f}"
    assert rf["pass"], f"kda_final: max_abs={rf.get('max_abs', -1):.3e}, matched={rf.get('matched_ratio', 0):.4f}"
    print(
        f"[correctness] {_case_id(cfg)}: o.max_abs={ro['max_abs']:.3e} "
        f"o.matched={ro['matched_ratio']:.4f} | final.max_abs={rf['max_abs']:.3e} "
        f"final.matched={rf['matched_ratio']:.4f} PASS"
    )


def _bench_ms(fn):
    from tilelang.profiler import do_bench

    backend = os.environ.get("KDA_BENCH_BACKEND", "msprof")
    return float(do_bench(fn, _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT, backend=backend, device=torch.device("npu"), early_stop_baseline=None))


@pytest.mark.parametrize("cfg", PERF_CASES, ids=PERF_IDS)
def test_kda_perf(cfg, npu_device):
    """性能: tilelang 耗时 (ms, 3 位小数), 端到端调用 KDAChunkPrefill.

    上游 run_prefill.py --mode bench 口径: do_bench(msprof), 8 预热 / 20 重复。
    输出为 [T, H, 128] 每次调用端到端 (prepare + state + output 三阶段)。
    """
    op = KDAChunkPrefill(cfg["heads"])
    total = cfg["total"]
    seed = SEED_BASE + cfg.get("seed", 0)
    if cfg.get("varlen"):
        lengths = _varlen_lengths(total, cfg["num_seqs"])
        cu, _ = _cu_seqlens_from_lengths(lengths, npu_device)
    else:
        cu = _cu_seqlens(cfg["num_seqs"], total // cfg["num_seqs"], npu_device) if cfg["num_seqs"] > 1 else None

    inputs = _randn_inputs(npu_device, total, cfg["heads"], seed)

    def _call():
        if cu is None:
            return op(*inputs)
        return op(*inputs, cu_seqlens=cu)

    _call()  # 预热 (含编译)
    torch.npu.synchronize()

    ms = _bench_ms(_call)
    useful_flops = 4 * total * cfg["heads"] * DIM_K  # delta rule 等效 FLOPs
    tflops = useful_flops / (ms * 1e-3) / 1e12
    print(
        f"[perf][tilelang] {_case_id(cfg)}: {ms:.3f} ms | {tflops:.1f} useful TFLOPS "
        f"({os.environ.get('KDA_BENCH_BACKEND', 'msprof')}, {PERF_WARMUP}w/{PERF_REPEAT}r)"
    )
    assert ms > 0
