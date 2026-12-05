# -*- coding: utf-8 -*-
"""MHA 性能基准: tilelang MHA (flash_attention_fwd) vs ops-transformer flash_attn.

对标算子: cann_ops_transformer (或 cann_ops_transformer_custom).ops.flash_attn
调用方式参照上游 ops-transformer attention/flash_attn 的 torch_extension
(examples/test_torch_flash_attn.py 的 BSND 调用)。

依赖: 服务器需安装 cann_ops_transformer (或 cann_ops_transformer_custom) 包,
      且 flash_attn 仅在 Ascend 950PR/950DT 上支持 (A3/A2/910 均不支持,
      op 运行时会在不支持平台上抛错/告警, 脚本统一优雅 skip, 不阻塞主套件)。

对标口径 (用户 MHA 泛化规格):
    num_heads=1, head_dim=128, scaling=0.0884 (=1/sqrt(128)), 无 causal
    (全量双向, mask_mode=0), 无 dropout; sq ∈ [128, 64k], T ∈ [128, 64k] 且
    T%128==0; Q/K/V BF16, O FP32 (tilelang 侧; flash_attn 输出为输入 dtype
    BF16, 属算子契约差异, 性能对比不受影响)。
    双侧同一份 BF16 输入: tilelang 侧单头 [sq,128] kernel —— 对齐点静态编译
    (最优口径, 与 flash_attn 按 shape tiling 一致), 非对齐 sq 点动态编译;
    flash_attn 侧 BSND [B=1, S, 1, D] (H=1) metadata + 主算子。
    tilelang 侧 30w/500r (与主测试 perf 口径一致, 数字可直接对齐),
    flash_attn 侧 2w/5r (上游 bench 口径); do_bench(msprof);
    ratio = flashattn_ms / tilelang_ms, > 1 表示 tilelang 更快。

用法:
    pytest mha/test_mha_baseline.py -v -s
    PERF_ROUNDS=3 pytest mha/test_mha_baseline.py -v -s   # 全局多轮 (优先于 MHA_FA_ROUNDS)
    PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest mha/test_mha_baseline.py -v -s   # 全局验收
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

FA_WARMUP = 2     # 上游 bench 口径 (flash_attn 侧)
FA_REPEAT = 5
TL_WARMUP = 30    # 与主测试 test_mha.py perf 口径一致 (fork example_mha 30w/500r),
TL_REPEAT = 500   # 保证 baseline 的 [perf][tilelang] 与主测试 perf 数字一致
HEAD_DIM = 128

# 性能基准点 (用户 MHA 泛化规格): num_heads=1, head_dim=128, scaling=0.0884,
# 无 causal / 无 dropout; sq ∈ [128, 64k], T ∈ [128, 64k] 且 T%128==0。
#   对齐点 (sq%128==0): tilelang 静态编译 (最优口径, 与 flash_attn 按 shape
#   tiling 一致); 非对齐点 (dynamic=True): tilelang 动态编译路径承载。
BASELINE_CASES = [
    dict(q_len=128, kv_len=128),               # sq=T 下界 128
    dict(q_len=1024, kv_len=1024),             # 小
    dict(q_len=4096, kv_len=4096),             # 中 (fork 基准, M tiles=32)
    dict(q_len=7168, kv_len=7168, num_blocks=28),   # 28 核适配 (与主测试镜像 nb28 一致)
    dict(q_len=4097, kv_len=4096, dynamic=True),   # 非对齐 sq (动态编译路径)
    dict(q_len=8192, kv_len=16384, dynamic=True),  # sq<T 长上下文非方阵 (与主测试镜像动态组一致)
    dict(q_len=32768, kv_len=32768, dynamic=True), # 大 (与主测试镜像动态组一致)
    dict(q_len=65536, kv_len=65536, dynamic=True), # sq=T 上界 64k×64k (与主测试镜像动态组一致)
]


def _case_id(cfg) -> str:
    mode = "dyn" if cfg.get("dynamic") else "sta"
    return f"mha_fa_{mode}_q{cfg['q_len']}-k{cfg['kv_len']}".lower()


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


def _bench_us(fn, warmup, repeat):
    from tilelang.profiler import do_bench

    # backend 与主测试 test_mha.py perf 同源 (默认 msprof_detail, 双侧一致),
    # 保证 baseline 的 [perf][tilelang] 与主测试 perf 数字一致。
    # msprof 返回 float, msprof_detail 返回 KernelProfile (dur_ns), 两种都兼容。
    backend = os.environ.get("MHA_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(
        fn, _n_warmup=warmup, _n_repeat=repeat, backend=backend,
        device=torch.device("npu"), early_stop_baseline=None,
    )
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


def _make_inputs(q_len, kv_len, device, seed=20260808):
    """同一份 BF16 输入 (规格 num_heads=1): tilelang 侧 [seq, D],
    flash_attn 侧 BSND [B=1, S, 1, D]。同 seed 双侧一致。"""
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

    ratio > 1 表示 tilelang 更快; flash_attn 不支持时优雅 skip。
    """
    if os.environ.get("MHA_FA_BASELINE", "1") == "0":
        pytest.skip("MHA_FA_BASELINE=0")
    try:
        flash_attn, flash_attn_metadata = _load_flash_attn()
    except ImportError as exc:
        pytest.skip(f"未安装 can_ops_transformer: {exc}")

    q_len, kv_len = cfg["q_len"], cfg["kv_len"]
    dynamic = bool(cfg.get("dynamic", False))
    # 静态校验: shape 满足 kernel 硬性约束与泛化规格范围
    kernel_cfg = dict(dynamic=dynamic, shapes=[(q_len, kv_len)])
    validate_case(kernel_cfg)
    tag = _case_id(cfg)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    print(f"\n[baseline] {tag}: q_len={q_len}, kv_len={kv_len}, heads=1, D={HEAD_DIM}"
          f" ({'dynamic' if dynamic else 'static'} compile)")

    (q_t, k_t, v_t), (q_bsnd, k_bsnd, v_bsnd) = _make_inputs(q_len, kv_len, npu_device)
    kernel = build_mha_kernel(kernel_cfg, q_len, kv_len)

    try:
        metadata = flash_attn_metadata(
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
        )
    except Exception as exc:  # flash_attn 在部分硬件/版本上不可用
        pytest.skip(f"flash_attn_metadata 运行失败 (平台不支持?): {exc}")

    def tilelang_fn():
        return kernel(q_t, k_t, v_t)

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

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or os.environ.get("MHA_FA_ROUNDS") or "1"))
    tl_times, fa_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tilelang_fn, TL_WARMUP, TL_REPEAT)
            fa_us = _bench_us(flashattn_fn, FA_WARMUP, FA_REPEAT)
        else:
            fa_us = _bench_us(flashattn_fn, FA_WARMUP, FA_REPEAT)
            tl_us = _bench_us(tilelang_fn, TL_WARMUP, TL_REPEAT)
        tl_times.append(tl_us)
        fa_times.append(fa_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | flash_attn {fa_us:.3f} us | ratio {fa_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    fa = statistics.median(fa_times)
    ratio = fa / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "flash_attn faster"

    print(f"[perf][tilelang]   {tag}: {tl:.3f} us")
    print(f"[perf][flash_attn] {tag}: {fa:.3f} us")
    print(f"[perf][compare]    {tag}: flash_attn / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and fa > 0
    if (os.environ.get("PERF_ASSERT_FASTER") or os.environ.get("MHA_FA_ASSERT_FASTER", "0")) == "1":
        assert ratio > 1.0, f"tilelang MHA 未优于 flash_attn: ratio={ratio:.2f}x"