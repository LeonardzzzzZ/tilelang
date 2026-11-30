# -*- coding: utf-8 -*-
"""MHA 性能基准: tilelang MHA (flash_attention_fwd) vs ops-transformer flash_attn.

对标算子: cann_ops_transformer (或 cann_ops_transformer_custom).ops.flash_attn
调用方式参照上游 ops-transformer attention/flash_attn 的 torch_extension
(examples/test_torch_flash_attn.py + proof.md 的 BSND 调用)。

依赖: 服务器需安装 cann_ops_transformer (或 cann_ops_transformer_custom) 包,
      且 flash_attn 仅在 Ascend 950PR/950DT 上支持 (A3/A2/910 均不支持,
      op 运行时会在不支持平台上抛错/告警, 脚本统一优雅 skip, 不阻塞主套件)。

对标口径:
    双侧接收相同的 BF16 输入 (O = softmax(Q@K^T/sqrt(D)) @ V, D=head_dim=128);
    MHA kernel 为单头 [seq, D], 对标侧用 BSND 多头布局 [B=1, S, H, D] 且
    每个对齐点 H ∈ {1, 8, 16}: tilelang 逐头调度复用同一编译产物,
    flash_attn 侧一次调用 (metadata + 主算子);
    do_bench(msprof, 2 预热 / 5 重复, 上游 bench 口径);
    ratio = flashattn_ms / tilelang_ms, > 1 表示 tilelang 更快。

用法:
    pytest mha/test_mha_baseline.py -v -s
    MHA_FA_ROUNDS=3 MHA_FA_ASSERT_FASTER=1 pytest mha/test_mha_baseline.py -v -s
    MHA_FA_BASELINE=0 强制跳过 (flash_attn 不支持或不想跑时)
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

from test_mha import (
    BLOCK_Q,
    BLOCK_KV,
    build_mha_kernel,
    validate_case,
)
from test_mha import _case_id as _mha_case_id

FA_WARMUP = 2   # 上游 bench 脚本口径
FA_REPEAT = 5
TL_WARMUP = FA_WARMUP
TL_REPEAT = FA_REPEAT
HEAD_DIM = 128

# 性能基准点: (q_len, kv_len, heads) —— 双侧一致的 shape。
#   q/k 静态且为 128 的倍数 (MHA kernel 静态要求), kv 对齐由 kernel 硬约束。
#   heads: tilelang 逐头复用; flash_attn 侧 BSND 多头一次调用。
BASELINE_CASES = [
    # -- 单头 (H=1, 与 tilelang kernel 天然对齐) --
    dict(q_len=1024, kv_len=1024, heads=1),   # 小
    dict(q_len=4096, kv_len=4096, heads=1),   # 中
    dict(q_len=7168, kv_len=7168, heads=1),   # 28 核适配 (M tiles=56)
    # -- GQA 形态: 多 q head (flash_attn 原生多头路径) --
    dict(q_len=4096, kv_len=4096, heads=8),
    dict(q_len=7168, kv_len=7168, heads=16),
    # -- 大 KV (长上下文, mha 规格内) --
    dict(q_len=4096, kv_len=16384, heads=1),
    dict(q_len=16384, kv_len=16384, heads=8),
]


def _case_id(cfg) -> str:
    return f"mha_fa_q{cfg['q_len']}-k{cfg['kv_len']}-h{cfg['heads']}".lower()


def _load_flash_attn():
    """加载 ops-transformer 的 flash_attn / flash_attn_metadata (同 KDA baseline 风格)."""
    for name in ("cann_ops_transformer", "cann_ops_transformer_custom"):
        try:
            module = __import__(f"{name}.ops", fromlist=["flash_attn", "flash_attn_metadata"])
        except ModuleNotFoundError:
            continue
        fa = getattr(module, "flash_attn", None)
        fa_meta = getattr(module, "flash_attn_metadata", None)
        if fa is not None and fa_meta is not None:
            return fa, fa_meta
    raise ImportError("flash_attn / flash_attn_metadata 未找到 (需安装 cann_ops_transformer 或 cann_ops_transformer_custom)")


def _bench_ms(fn, backend="msprof"):
    from tilelang.profiler import do_bench

    return float(do_bench(
        fn, _n_warmup=FA_WARMUP, _n_repeat=FA_REPEAT, backend=backend,
        device=torch.device("npu"), early_stop_baseline=None,
    ))


def _make_inputs(q_len, kv_len, heads, device, seed=20260808):
    """同一份 BF16 输入: 返回 per-head 视图 [head][q_len, D] (tilelang 侧)
    与 BSND 打包张量 (flash_attn 侧)。同 seed 双侧一致。"""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    q = (torch.randn(1, q_len, heads, HEAD_DIM, generator=g) * 0.1).to(torch.bfloat16)
    k = (torch.randn(1, kv_len, heads, HEAD_DIM, generator=g) * 0.1).to(torch.bfloat16)
    v = (torch.randn(1, kv_len, heads, HEAD_DIM, generator=g) * 0.1).to(torch.bfloat16)
    q_d = q.to(device)
    k_d = k.to(device)
    v_d = v.to(device)
    heads_q = [q_d[0, :, h, :].contiguous() for h in range(heads)]
    heads_k = [k_d[0, :, h, :].contiguous() for h in range(heads)]
    heads_v = [v_d[0, :, h, :].contiguous() for h in range(heads)]
    return (heads_q, heads_k, heads_v), (q_d, k_d, v_d)


@pytest.fixture(scope="module")
def npu_device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=[_case_id(c) for c in BASELINE_CASES])
def test_mha_perf_vs_flashattn(cfg, npu_device):
    """MHA 性能: tilelang vs ops-transformer flash_attn.

    ratio > 1 表示 tilelang 更快; flash_attn 不支持时优雅 skip。
    """
    if os.environ.get("MHA_FA_BASELINE", "1") == "0":
        pytest.skip("MHA_FA_BASELINE=0")
    try:
        flash_attn, flash_attn_metadata = _load_flash_attn()
    except ImportError as exc:
        pytest.skip(f"未安装 can_ops_transformer: {exc}")

    q_len, kv_len, heads = cfg["q_len"], cfg["kv_len"], cfg["heads"]
    # 静态校验: 双侧 shape 满足 MHA kernel 硬性约束
    validate_case(dict(shapes=[(q_len, kv_len)]))
    tag = _case_id(cfg)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    print(f"\n[baseline] {tag}: q_len={q_len}, kv_len={kv_len}, heads={heads}, D={HEAD_DIM}")

    per_head, (q_bsnd, k_bsnd, v_bsnd) = _make_inputs(q_len, kv_len, heads, npu_device)
    heads_q, heads_k, heads_v = per_head
    kernel_cfg = dict(shapes=[(q_len, kv_len)])
    kernel = build_mha_kernel(kernel_cfg, q_len, kv_len)

    try:
        metadata = flash_attn_metadata(
            num_heads_q=heads,
            num_heads_kv=heads,
            head_dim=HEAD_DIM,
            head_dim_v=HEAD_DIM,
            batch_size=1,
            max_seqlen_q=q_len,
            max_seqlen_kv=kv_len,
            mask_mode=0,
            win_left=-1,
            win_right=-1,
            layout_q="BSND",
            layout_kv="BSND",
            layout_out="BSND",
        )
    except Exception as exc:  # flash_attn 在部分硬件/版本上不可用
        pytest.skip(f"flash_attn_metadata 运行失败 (平台不支持?): {exc}")

    def tilelang_fn():
        for h in range(heads):
            kernel(heads_q[h], heads_k[h], heads_v[h])

    def flashattn_fn():
        return flash_attn(
            q_bsnd, k_bsnd, v_bsnd,
            metadata=metadata,
            softmax_scale=scale,
            mask_mode=0,
            max_seqlen_q=q_len,
            max_seqlen_kv=kv_len,
            layout_q="BSND",
            layout_kv="BSND",
            layout_out="BSND",
            return_softmax_lse=False,
        )

    try:
        tilelang_fn()
        flashattn_fn()
        torch.npu.synchronize()
    except Exception as exc:
        pytest.skip(f"flash_attn 运行失败 (平台不支持?): {exc}")

    rounds = max(1, int(os.environ.get("MHA_FA_ROUNDS", "1")))
    tl_times, fa_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_ms = _bench_ms(tilelang_fn)
            fa_ms = _bench_ms(flashattn_fn)
        else:
            fa_ms = _bench_ms(flashattn_fn)
            tl_ms = _bench_ms(tilelang_fn)
        tl_times.append(tl_ms)
        fa_times.append(fa_ms)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_ms:.3f} ms | flash_attn {fa_ms:.3f} ms | ratio {fa_ms/tl_ms:.2f}x")

    tl = statistics.median(tl_times)
    fa = statistics.median(fa_times)
    ratio = fa / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "flash_attn faster"

    print(f"[perf][tilelang]   {tag}: {tl:.3f} ms")
    print(f"[perf][flash_attn] {tag}: {fa:.3f} ms")
    print(f"[perf][compare]    {tag}: flash_attn / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and fa > 0
    if os.environ.get("MHA_FA_ASSERT_FASTER", "0") == "1":
        assert ratio > 1.0, f"tilelang MHA 未优于 flash_attn: ratio={ratio:.2f}x"