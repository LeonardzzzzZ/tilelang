# -*- coding: utf-8 -*-
"""RMSNorm (fwd + bwd) 算子 pytest 测试脚本 (自包含, 平铺 kernel/launcher/reference).

来源参考 (yangsichan/tilelang-asc PR #40, lyz-hw:ascend-rmsnorm-bf16 @ a868efd):
    - kernel 实现:   examples/ascend/rmsnorm/kernel.py     (_rms_norm_fwd_kernel ->
                     rms_norm_fwd / _rms_norm_bwd_kernel -> rms_norm_bwd, 逐字)
    - 调用封装:      examples/ascend/rmsnorm/rmsnorm.py    (rms_norm_fwd/rms_norm_bwd
                     launcher, 仅 .kernel 相对导入改平铺)
    - 参考实现:      examples/ascend/rmsnorm/reference.py  (FP32 PyTorch, 逐字)
    - 正确性用例:    examples/ascend/rmsnorm/test_rmsnorm_bf16.py (8 条 NPU 回归)
    PR 地址: https://github.com/yangsichan/tilelang-asc/pull/40

算子契约 (用户规格)
    计算属性: batch_size ∈ [1, 1048576] 动态无整除约束; dim ∈ [64, 8192] 且
    dim % 64 == 0 静态; has_gamma 静态 True/False; aiv_cores 静态 56/64
    (运行时取 vector_core_num, 950PR=56, 上限 64); axis=-1; epsilon 固定。
    fwd 输入: X [batch, dim] BF16, G [dim] BF16 (has_gamma 时);
    fwd 输出: Y [batch, dim] BF16, RSTD [batch] FP32;
    bwd 输入: DY/X [batch, dim] BF16, G, RSTD (来自 fwd);
    bwd 输出: DX [batch, dim] BF16, DG [dim] (has_gamma 时; head commit
    a868efd 起每核无条件写 DG_PARTIAL 含零向量, 调用方无需清零, launcher
    sum 归约后按 gamma dtype 返回 —— 规格文本的 "需提前清零" 基于早期
    commit, 以 head 实现为准)。
    注: epsilon 在 PR kernel/参考中均为 1e-7 (数值口径一致, 以实现为准)。

kernel 约束 (不满足会在用例表中直接报错)
    1. dim ∈ [64, 8192] 且 %64 == 0 (SIMD 64 lane);
    2. batch_size 任意正整数 (含奇数行 / 单行 / 超过 aiv_cores 的行配对);
    3. aiv_cores ∈ {56, 64} (950PR 56 AIV / 950DT 64 AIV)。

精度判据 (逐元素): |out - ref| <= atol + rtol * |ref|, 默认 atol=rtol=1e-2
    (对齐 PR test_rmsnorm_bf16 对 Y/RSTD/DX/DG 的判据); 参考为分块 FP32
    PyTorch (autograd; 行独立 + DG 贡献可加, 大 batch 内存安全)。

运行环境
    - Ascend NPU 服务器: CANN + torch_npu + tilelang (tilelang.ascend)
    - @tilelang.jit 装饰的 kernel 直接调用 (无需手动 compile)

运行方式
    pytest rmsnorm/test_rmsnorm.py -v -s                    # 全部 (correctness + perf)
    pytest rmsnorm/test_rmsnorm.py -v -k "not perf"         # 跳过性能
    pytest rmsnorm/test_rmsnorm.py -v -k "fwd_perf"         # 只跑 fwd 性能
    pytest rmsnorm/test_rmsnorm.py -v -k "r1792"            # 按 dim 过滤

性能口径
    do_bench(msprof_detail, warmup=10, repeat=50); PERF_ROUNDS 多轮中位数;
    fwd 为单 kernel; bwd 计时含 DG partial 归约 (sum + cast, launcher 完整
    口径; PR 表格为 kernel-only boundary, 数字略低于本口径)。
    带宽 (GB/s) 按逻辑字节数计算: fwd = 读 X + 写 Y (4*B*D + 2*D),
    bwd = 读 DY/X + 写 DX (10*B*D + 4*B + 2*D + 4*D)。
    PR 实测参考 (950PR 56 AIV, msprof op kernel boundary):
    1048576x8192 fwd 22641us / bwd 35004us; 小 shape fwd ~1.0-1.4x CANN,
    bwd 1.23-2.12x CANN。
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
    import torch_npu  # noqa: F401  导入即注册 npu 设备
    import tilelang  # noqa: F401
    from tilelang.profiler import do_bench
    from rmsnorm_op import _AIV_CORES, rms_norm_bwd, rms_norm_fwd
    from reference import forward_backward_ref, torch_ref
except ImportError as exc:  # pragma: no cover - 仅在依赖缺失的环境触发
    pytest.skip(f"缺少运行依赖 (tilelang / torch / torch_npu), 跳过 RMSNorm 测试: {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. 分块 FP32 参考 (基于 PR reference 的内存安全包装: 行独立, DG 贡献可加)
# ---------------------------------------------------------------------------

REF_CHUNK_ROWS = 8192  # 分块行数 (FP32 中间量 ~ REF_CHUNK_ROWS * dim * 4 B)


def torch_ref_chunked(x, dim, gamma, chunk=REF_CHUNK_ROWS):
    """分块前向参考: 逐块计算 Y/RSTD 后拼接 (行独立, 内存 O(chunk*dim))."""
    if x.shape[0] <= chunk:
        return torch_ref(x, dim, gamma)
    ys, rstds = [], []
    for start in range(0, x.shape[0], chunk):
        y, r = torch_ref(x[start : start + chunk], dim, gamma)
        ys.append(y)
        rstds.append(r)
    return torch.cat(ys), torch.cat(rstds)


def forward_backward_ref_chunked(dy, x, dim, gamma, chunk=REF_CHUNK_ROWS):
    """分块反向参考: DX 逐块, DG 为各块贡献之和 (行独立, 贡献可加)."""
    if x.shape[0] <= chunk:
        return forward_backward_ref(dy, x, dim, gamma)
    y_all, rstd_all, dx_all, dg_all = [], [], [], None
    for start in range(0, x.shape[0], chunk):
        end = min(x.shape[0], start + chunk)
        y, r, dx, dg = forward_backward_ref(dy[start:end], x[start:end], dim, gamma)
        y_all.append(y)
        rstd_all.append(r)
        dx_all.append(dx)
        if dg is not None:
            dg_all = dg if dg_all is None else dg_all + dg
    return torch.cat(y_all), torch.cat(rstd_all), torch.cat(dx_all), dg_all


# ---------------------------------------------------------------------------
# 2. shape 泛化用例表 (用户规格)
#    静态: dim ∈ [64, 8192] %64, has_gamma, aiv_cores 56/64 (运行时探测), BF16;
#    batch ∈ [1, 1048576] 无整除约束。
#    字段:
#        rows / dim / has_gamma   shape 三元组
#        perf                     是否纳入性能用例 (fwd 与 bwd 两个测试), 默认 False
#        seed                     随机种子, 默认 7 (对齐 PR)
#        atol / rtol              精度容差, 默认 1e-2 (PR test 口径)
# ---------------------------------------------------------------------------

ROWS_MIN, ROWS_MAX = 1, 1048576
DIM_MIN, DIM_MAX = 64, 8192
LANES = 64

DEFAULT_RTOL = 1e-2
DEFAULT_ATOL = 1e-2

PERF_WARMUP = 10
PERF_REPEAT = 50

# 大 shape 输入在 device 生成 (CPU 生成超过该元素数时内存不可控)
_DEVICE_GEN_ELEMS = 128 * 1024 * 1024  # 128M 元素 = 256 MB BF16

RMSNORM_CASES = [
    # -- PR test_rmsnorm_bf16 的 8 条 NPU 回归 (含全部调度分支) --
    dict(rows=1, dim=64, has_gamma=False),               # PR: 单行 + dim 下界
    dict(rows=4, dim=1792, has_gamma=True),              # PR: short-backward
    dict(rows=64, dim=1792, has_gamma=True),             # PR: 两行/块 (56 AIV 配对)
    dict(rows=65, dim=1792, has_gamma=True),             # PR: 奇数行尾部
    dict(rows=128, dim=256, has_gamma=True),             # PR: gamma 寄存器缓存
    dict(rows=129, dim=192, has_gamma=False),            # PR: 非 2 幂 dim
    dict(rows=4096, dim=1792, has_gamma=True),           # PR: column-first
    dict(rows=256, dim=8192, has_gamma=True),            # PR: dim 上界
    # -- 规格泛化补充 --
    dict(rows=2, dim=64, has_gamma=True),                # batch 下界 + dim 下界
    dict(rows=3, dim=4096, has_gamma=True),              # 奇数行 + 大 dim
    dict(rows=33, dim=512, has_gamma=False),             # 奇数行 + no-gamma
    dict(rows=1000, dim=8192, has_gamma=True),           # 非对齐行 + dim 上界
    dict(rows=16384, dim=8192, has_gamma=True),          # 大 correctness (分块参考)
    # -- 性能 (PR 性能表覆盖 + 规格上下界角) --
    dict(rows=2, dim=1792, has_gamma=True, perf=True),
    dict(rows=64, dim=1792, has_gamma=True, perf=True),
    dict(rows=1024, dim=1792, has_gamma=True, perf=True),
    dict(rows=16384, dim=1792, has_gamma=True, perf=True),
    dict(rows=131072, dim=1792, has_gamma=True, perf=True),
    dict(rows=1048576, dim=1792, has_gamma=True, perf=True),   # rows 上界
    dict(rows=1048576, dim=64, has_gamma=True, perf=True),     # 上界 x dim 下界
    dict(rows=1048576, dim=8192, has_gamma=True, perf=True),   # 全上界角
    dict(rows=65536, dim=4096, has_gamma=True, perf=True),
    dict(rows=242144, dim=1792, has_gamma=True, perf=True),    # 非常规大数 (PR tie 点)
]


# ---------------------------------------------------------------------------
# 3. 用例校验 / 公共工具
# ---------------------------------------------------------------------------

def _case_id(cfg: dict) -> str:
    """生成可读且可用于 pytest -k 过滤的 case id (小写)."""
    tag = f"rmsnorm_r{cfg['rows']}-d{cfg['dim']}"
    if not cfg.get("has_gamma", True):
        tag += "_nogamma"
    return tag.lower()


def validate_case(cfg: dict) -> None:
    """静态校验 shape 配置满足 kernel 硬性约束与泛化规格范围."""
    tag = _case_id(cfg)
    rows, dim = cfg["rows"], cfg["dim"]
    if not (ROWS_MIN <= rows <= ROWS_MAX):
        raise ValueError(f"[{tag}] rows={rows} 超出规格范围 [{ROWS_MIN}, {ROWS_MAX}]")
    if not (DIM_MIN <= dim <= DIM_MAX):
        raise ValueError(f"[{tag}] dim={dim} 超出规格范围 [{DIM_MIN}, {DIM_MAX}]")
    if dim % LANES != 0:
        raise ValueError(f"[{tag}] dim={dim} 必须能被 {LANES} 整除 (SIMD lane 约束)")
    if cfg.get("atol", DEFAULT_ATOL) <= 0 or cfg.get("rtol", DEFAULT_RTOL) <= 0:
        raise ValueError(f"[{tag}] atol/rtol 必须为正")


def _aiv_cores() -> int:
    """运行时 AIV 核数 (规格 56/64; 950PR=56, 950DT=64, 上限 64)."""
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        return min(getattr(props, "vector_core_num", 0) or props.multi_processor_count, _AIV_CORES)
    except Exception:
        return 56


def make_inputs(rows, dim, has_gamma, device, seed=7):
    """生成 BF16 输入 (小 shape CPU 生成对齐 PR; 大 shape device 生成避免 CPU 内存)."""
    if rows * dim <= _DEVICE_GEN_ELEMS:
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(rows, dim, generator=gen).to(torch.bfloat16)
        dy = torch.randn(rows, dim, generator=gen).to(torch.bfloat16)
        gamma = (
            torch.randn(dim, generator=gen).to(torch.bfloat16)
            if has_gamma else None
        )
        return x.to(device), dy.to(device), (gamma.to(device) if gamma is not None else None), (x, dy, gamma)
    # 大 shape: device 直接生成 (perf 不校验数值, 无 CPU 参考)
    torch.manual_seed(seed)
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device=device)
    dy = torch.randn(rows, dim, dtype=torch.bfloat16, device=device)
    gamma = torch.randn(dim, dtype=torch.bfloat16, device=device) if has_gamma else None
    return x, dy, gamma, None


# ---------------------------------------------------------------------------
# 4. pytest 用例
# ---------------------------------------------------------------------------

CASE_IDS = [_case_id(c) for c in RMSNORM_CASES]
PERF_CASES = [c for c in RMSNORM_CASES if c.get("perf")]
PERF_IDS = [_case_id(c) for c in PERF_CASES]


@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


def test_case_configs_satisfy_kernel_constraints():
    """静态校验用例表满足 kernel 硬性约束与规格范围 (无需 NPU, 秒级)."""
    assert RMSNORM_CASES, "RMSNORM_CASES 用例表不能为空"
    for cfg in RMSNORM_CASES:
        validate_case(cfg)


@pytest.mark.parametrize("cfg", RMSNORM_CASES, ids=CASE_IDS)
def test_rmsnorm_correctness(cfg, npu_device):
    """正确性用例: fwd (Y/RSTD) + bwd (DX/DG) vs 分块 FP32 autograd 参考.

    判据 (逐元素): |out - ref| <= atol + rtol * |ref|, 默认 1e-2 (PR 口径)。
    """
    atol = cfg.get("atol", DEFAULT_ATOL)
    rtol = cfg.get("rtol", DEFAULT_RTOL)
    rows, dim, has_gamma = cfg["rows"], cfg["dim"], cfg.get("has_gamma", True)
    validate_case(cfg)

    x, dy, gamma, cpu_inputs = make_inputs(rows, dim, has_gamma, npu_device, cfg.get("seed", 7))
    cores = _aiv_cores()

    if cpu_inputs is not None:
        x_c, dy_c, gamma_c = cpu_inputs
        y_ref, rstd_ref, dx_ref, dg_ref = forward_backward_ref_chunked(dy_c, x_c, dim, gamma_c)
    else:
        y_ref = rstd_ref = dx_ref = dg_ref = None

    y, rstd = rms_norm_fwd(x, dim, gamma, aiv_cores=cores)
    dx, dg = rms_norm_bwd(dy, x, dim, gamma, rstd, aiv_cores=cores)
    torch.npu.synchronize()

    tag = f"{_case_id(cfg)} rows={rows} dim={dim} gamma={has_gamma}"
    if y_ref is None:
        # 大 shape 无 CPU 参考: 仅冒烟 (有限性)
        assert torch.isfinite(rstd.cpu()).all(), f"[{tag}] RSTD 含 NaN/Inf"
        assert torch.isfinite(dx.float().cpu()).all(), f"[{tag}] DX 含 NaN/Inf"
        print(f"[correctness] {tag}: 冒烟 PASS (大 shape, 仅有限性检查)")
        return

    for name, out, ref in (
        ("Y", y, y_ref), ("RSTD", rstd, rstd_ref),
        ("DX", dx, dx_ref), ("DG", dg, dg_ref),
    ):
        if ref is None:
            assert out is None, f"[{tag}] {name} 应为 None (has_gamma=False)"
            continue
        out_f, ref_f = out.float().cpu(), ref.float()
        max_abs = (out_f - ref_f).abs().max().item()
        assert torch.allclose(out_f, ref_f, rtol=rtol, atol=atol), (
            f"[{tag}] {name} 数值超出容差 (atol={atol:g}, rtol={rtol:g}), "
            f"max_abs_diff={max_abs:.4e}"
        )
        print(f"[correctness] {tag} {name}: max_abs={max_abs:.4e} "
              f"(atol={atol:g}, rtol={rtol:g}) PASS")


def _bench_us(fn):
    """单次 do_bench 计时, 返回微秒 (兼容 msprof 统计对象与 float 两种返回)."""
    prof = do_bench(fn, backend=os.environ.get("RMSNORM_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _rounds_us(fn):
    """PERF_ROUNDS 多轮 do_bench 取中位数 (默认 1 轮)."""
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for r in range(rounds):
        us = _bench_us(fn)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {r + 1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


@pytest.mark.parametrize("cfg", PERF_CASES, ids=PERF_IDS)
def test_rmsnorm_fwd_perf(cfg, npu_device):
    """前向性能: 平均时延 / 有效带宽 (单 kernel, kernel boundary)."""
    rows, dim, has_gamma = cfg["rows"], cfg["dim"], cfg.get("has_gamma", True)
    x, _, gamma, _ = make_inputs(rows, dim, has_gamma, npu_device, cfg.get("seed", 7))
    cores = _aiv_cores()

    fn = lambda: rms_norm_fwd(x, dim, gamma, aiv_cores=cores)
    fn()
    torch.npu.synchronize()

    us = _rounds_us(fn)
    nbytes = 2 * rows * dim * 2 + (2 * dim if has_gamma else 0)  # 读 X (+G) + 写 Y
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] rmsnorm_fwd_{_case_id(cfg)} rows={rows} dim={dim}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s{suffix}")
    del x
    torch.npu.empty_cache()
    assert us > 0


@pytest.mark.parametrize("cfg", PERF_CASES, ids=PERF_IDS)
def test_rmsnorm_bwd_perf(cfg, npu_device):
    """反向性能: 平均时延 / 有效带宽 (含 DG partial 归约 sum+cast, launcher 完整口径)."""
    rows, dim, has_gamma = cfg["rows"], cfg["dim"], cfg.get("has_gamma", True)
    x, dy, gamma, _ = make_inputs(rows, dim, has_gamma, npu_device, cfg.get("seed", 7))
    cores = _aiv_cores()
    _, rstd = rms_norm_fwd(x, dim, gamma, aiv_cores=cores)
    torch.npu.synchronize()

    fn = lambda: rms_norm_bwd(dy, x, dim, gamma, rstd, aiv_cores=cores)
    fn()
    torch.npu.synchronize()

    us = _rounds_us(fn)
    nbytes = (3 * rows * dim * 2 + 4 * rows + 4 * dim + 2 * dim
              if has_gamma else 3 * rows * dim * 2 + 4 * rows)  # 读 DY/X/RSTD (+G) + 写 DX (+DG)
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] rmsnorm_bwd_{_case_id(cfg)} rows={rows} dim={dim}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s{suffix}")
    del x, dy
    torch.npu.empty_cache()
    assert us > 0
