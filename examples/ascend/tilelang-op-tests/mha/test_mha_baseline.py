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
    MHA 泛化规格: num_heads=1, head_dim=128, scaling=0.0884 (=1/sqrt(128)),
    无 causal (全量双向), 无 dropout; sq ∈ [128, 64k] (动态), T ∈ [128, 64k] 且
    T%128==0 (动态); Q/K/V BF16, O FP32。
    每个基准点一组 shapes: tilelang 动态编译一次整组复用, flash_attn 侧
    BSND [B=1, S, 1, D] 逐 shape (metadata + 主算子) 各跑一趟;
    双侧按同组 shape 计总耗时; do_bench(msprof, 2 预热 / 5 重复);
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
    build_mha_kernel,
    validate_case,
)

FA_WARMUP = 2   # 上游 bench 脚本口径
FA_REPEAT = 5
TL_WARMUP = FA_WARMUP
TL_REPEAT = FA_REPEAT
HEAD_DIM = 128

# 性能基准点 (用户 MHA 泛化规格): num_heads=1, head_dim=128, scaling=0.0884,
# 无 causal / 无 dropout; sq ∈ [128, 64k] (动态), T ∈ [128, 64k] 且 T%128==0 (动态)。
# 每个 case 一组 shapes 共用一次动态编译 (tilelang 侧), 双侧按同一组 shape 各跑一趟。
# 对齐 spec: heads=1 (tilelang 单头 kernel 与 flash_attn H=1 一一对应)。
BASELINE_CASES = [
    # -- T 下界 128: sq 小/中 + 非方阵 --
    dict(shapes=[(128, 128), (128, 1024), (1000, 128)]),
    # -- 中档: 方形 + 非 128 对齐 sq (4097) --
    dict(shapes=[(4096, 4096), (4097, 4096), (4097, 8192)]),
    # -- 大 shape: 双向非方阵 --
    dict(shapes=[(8192, 16384), (16384, 8192)]),
    # -- sq 上界附近: 非对齐 65535 (T=64k 对齐) --
    dict(shapes=[(65535, 65536)]),
    # -- 64k×64k 上界 (性能重点) --
    dict(shapes=[(32768, 32768), (65536, 65536)]),
    # -- 28 核适配大 shape (fork 基准延伸) --
    dict(shapes=[(7168, 7168), (4096, 4096)]),
]


def _case_id(cfg) -> str:
    shapes = "_".join(f"q{q}-k{k}" for q, k in cfg["shapes"])
    return f"mha_fa_{shapes}".lower()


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


def _make_inputs(q_len, kv_len, device, seed=20260808):
    """同一份 BF16 输入: tilelang 侧 [seq, D] 单头, flash_attn 侧 BSND [1, S, 1, D]
    (规格 num_heads=1)。同 seed 双侧一致。"""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    q = (torch.randn(q_len, HEAD_DIM, generator=g) * 0.1).to(torch.bfloat16)
    k = (torch.randn(kv_len, HEAD_DIM, generator=g) * 0.1).to(torch.bfloat16)
    v = (torch.randn(kv_len, HEAD_DIM, generator=g) * 0.1).to(torch.bfloat16)
    q_d = q.to(device)
    k_d = k.to(device)
    v_d = v.to(device)
    q_bsnd = q_d.view(1, q_len, 1, HEAD_DIM)
    k_bsnd = k_d.view(1, kv_len, 1, HEAD_DIM)
    v_bsnd = v_d.view(1, kv_len, 1, HEAD_DIM)
    return (q_d, k_d, v_d), (q_bsnd, k_bsnd, v_bsnd)


@pytest.fixture(scope="module")
def npu_device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=[_case_id(c) for c in BASELINE_CASES])
def test_mha_perf_vs_flashattn(cfg, npu_device):
    """MHA 性能: tilelang vs ops-transformer flash_attn.

    同一组 shapes 双侧各跑一趟 (tilelang 动态编译一次复用于整组); ratio 为该组
    总耗时比, > 1 表示 tilelang 更快; flash_attn 不支持时优雅 skip。
    """
    if os.environ.get("MHA_FA_BASELINE", "1") == "0":
        pytest.skip("MHA_FA_BASELINE=0")
    try:
        flash_attn, flash_attn_metadata = _load_flash_attn()
    except ImportError as exc:
        pytest.skip(f"未安装 can_ops_transformer: {exc}")

    shapes = cfg["shapes"]
    for q_len, kv_len in shapes:
        validate_case(dict(shapes=[(q_len, kv_len)]), spec=False)
    tag = _case_id(cfg)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    print(f"\n[baseline] {tag}: shapes={shapes}, heads=1, D={HEAD_DIM} (spec)")

    # tilelang: 动态编译一次, 整组 shape 复用 (规格: sq/T 动态)
    kernel_cfg = dict(dynamic=True, shapes=shapes)
    kernel = build_mha_kernel(kernel_cfg, shapes[0][0], shapes[0][1])

    # 预生成全部 shape 输入 + metadata (不计入计时)
    tl_inputs, fa_inputs, metadatas = [], [], []
    try:
        for q_len, kv_len in shapes:
            (q_t, k_t, v_t), (q_b, k_b, v_b) = _make_inputs(q_len, kv_len, npu_device)
            tl_inputs.append((q_t, k_t, v_t))
            fa_inputs.append((q_b, k_b, v_b))
            metadatas.append(flash_attn_metadata(
                num_heads_q=1,
                num_heads_kv=1,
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
            ))
    except Exception as exc:  # flash_attn 在部分硬件/版本上不可用
        pytest.skip(f"flash_attn_metadata 运行失败 (平台不支持?): {exc}")

    def tilelang_fn():
        for (q_t, k_t, v_t) in tl_inputs:
            kernel(q_t, k_t, v_t)

    def flashattn_fn():
        for (q_b, k_b, v_b), metadata in zip(fa_inputs, metadatas):
            flash_attn(
                q_b, k_b, v_b,
                metadata=metadata,
                softmax_scale=scale,
                mask_mode=0,
                max_seqlen_q=q_b.size(1),
                max_seqlen_kv=k_b.size(1),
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

    print(f"[perf][tilelang]   {tag}: {tl:.3f} ms | shapes={shapes}")
    print(f"[perf][flash_attn] {tag}: {fa:.3f} ms")
    print(f"[perf][compare]    {tag}: flash_attn / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and fa > 0
    if os.environ.get("MHA_FA_ASSERT_FASTER", "0") == "1":
        assert ratio > 1.0, f"tilelang MHA 未优于 flash_attn: ratio={ratio:.2f}x"