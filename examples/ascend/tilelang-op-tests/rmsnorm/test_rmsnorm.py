# -*- coding: utf-8 -*-
"""RMSNorm (fwd + bwd) 算子 pytest 测试脚本 (自包含, 平铺 kernel/launcher/reference).

来源参考 (yangsichan/tilelang-asc PR #46, lyz-hw:ascend-rmsnorm-simd @ 60b4ff2):
    2026-12-11 更新 (PR #40 → PR #46):
    - kernel: 重写流式调度 (cyclic-tiles 分区 / NOTALLOC_KEEP X 读 /
      NOTALLOC_CI Y 大输出写 / SIMD UB 248KiB 流式预算), bwd DG 在 kernel
      内跨 AIV barrier 归约 (FP32 直出, 不再 host-side sum)
    - launcher: DG 返回 FP32 (原 PR #40 cast 到 gamma dtype)
    - reference: 新增 gamma_grad_ref 分块 FP64 DG 参考; autograd gamma
      先 cast FP32 再求导

    - kernel 实现:   examples/ascend/rmsnorm/kernel.py     (逐字)
    - 调用封装:      examples/ascend/rmsnorm/rmsnorm.py    (rms_norm_fwd/bwd,
                     平铺改名 rmsnorm_op.py)
    - 参考实现:      examples/ascend/rmsnorm/reference.py  (FP32 autograd, 逐字)

算子契约 (用户规格)
    batch_size ∈ [1, 1048576] 动态无整除约束; dim ∈ [64, 8192] %64 静态;
    has_gamma True/False; aiv_cores 56/64 (运行时 vector_core_num);
    X/DY [batch, dim] BF16; Y/DX [batch, dim] BF16; RSTD [batch] FP32;
    DG [dim] FP32 (PR #46 起, 原为 BF16).

精度判据: |out - ref| <= atol + rtol * |ref|, atol=rtol=1e-2 (PR test 口径);
    分块 FP32 autograd 参考 (行独立, DG 贡献可加).

运行方式
    pytest rmsnorm/test_rmsnorm.py -v -s
    pytest rmsnorm/test_rmsnorm.py -v -k "not perf"
    pytest rmsnorm/test_rmsnorm.py -v -k "fwd_perf"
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
    import tilelang  # noqa: F401
    from tilelang.profiler import do_bench
    from rmsnorm_op import _AIV_CORES, rms_norm_bwd, rms_norm_fwd
    from reference import forward_backward_ref, gamma_grad_ref, torch_ref
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. 分块 FP32 参考 (行独立, DG 贡献可加)
# ---------------------------------------------------------------------------

REF_CHUNK_ROWS = 8192


def torch_ref_chunked(x, dim, gamma, chunk=REF_CHUNK_ROWS):
    if x.shape[0] <= chunk:
        return torch_ref(x, dim, gamma)
    ys, rstds = [], []
    for start in range(0, x.shape[0], chunk):
        y, r = torch_ref(x[start : start + chunk], dim, gamma)
        ys.append(y)
        rstds.append(r)
    return torch.cat(ys), torch.cat(rstds)


def forward_backward_ref_chunked(dy, x, dim, gamma, chunk=REF_CHUNK_ROWS):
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
# 2. 用例表
# ---------------------------------------------------------------------------

NQ_MIN, NQ_MAX = 1, 1048576
DIM_MIN, DIM_MAX = 64, 8192
LANES = 64

DEFAULT_RTOL = 1e-2
DEFAULT_ATOL = 1e-2

PERF_WARMUP = 10
PERF_REPEAT = 50

_DEVICE_GEN_ELEMS = 128 * 1024 * 1024

RMSNORM_CASES = [
    # PR test_rmsnorm_bf16 的 9 条 NPU 回归 (含全部调度分支)
    dict(rows=1, dim=64, has_gamma=False),               # 单行 + dim 下界
    dict(rows=4, dim=1792, has_gamma=True),
    dict(rows=64, dim=1792, has_gamma=True),             # 两行/块
    dict(rows=65, dim=1792, has_gamma=True),             # 奇数行尾
    dict(rows=128, dim=256, has_gamma=True),             # gamma 寄存器缓存
    dict(rows=129, dim=192, has_gamma=False),            # 非 2 幂 dim
    dict(rows=4096, dim=1792, has_gamma=True),           # column-first
    dict(rows=1025, dim=2304, has_gamma=True),           # PR46 新: tight-UB gamma
    dict(rows=256, dim=8192, has_gamma=True),            # dim 上界
    # 规格泛化补充
    dict(rows=2, dim=64, has_gamma=True),
    dict(rows=3, dim=4096, has_gamma=True),
    dict(rows=33, dim=512, has_gamma=False),
    dict(rows=1000, dim=8192, has_gamma=True),
    dict(rows=16384, dim=8192, has_gamma=True),          # 分块参考
    # 性能 (PR #46 性能表覆盖 + 规格上下界角)
    dict(rows=2, dim=1792, has_gamma=True, perf=True),
    dict(rows=64, dim=1792, has_gamma=True, perf=True),
    dict(rows=1024, dim=1792, has_gamma=True, perf=True),
    dict(rows=16384, dim=1792, has_gamma=True, perf=True),
    dict(rows=131072, dim=1792, has_gamma=True, perf=True),
    dict(rows=1048576, dim=1792, has_gamma=True, perf=True),
    dict(rows=1048576, dim=64, has_gamma=True, perf=True),
    dict(rows=1048576, dim=8192, has_gamma=True, perf=True),
    dict(rows=65536, dim=4096, has_gamma=True, perf=True),
    dict(rows=242144, dim=1792, has_gamma=True, perf=True),
]


# ---------------------------------------------------------------------------
# 3. 工具
# ---------------------------------------------------------------------------

def _case_id(cfg: dict) -> str:
    tag = f"rmsnorm_r{cfg['rows']}-d{cfg['dim']}"
    if not cfg.get("has_gamma", True):
        tag += "_nogamma"
    return tag.lower()


def validate_case(cfg: dict) -> None:
    tag = _case_id(cfg)
    rows, dim = cfg["rows"], cfg["dim"]
    if not (NQ_MIN <= rows <= NQ_MAX):
        raise ValueError(f"[{tag}] rows={rows} 超出规格范围 [{NQ_MIN}, {NQ_MAX}]")
    if not (DIM_MIN <= dim <= DIM_MAX):
        raise ValueError(f"[{tag}] dim={dim} 超出规格范围 [{DIM_MIN}, {DIM_MAX}]")
    if dim % LANES != 0:
        raise ValueError(f"[{tag}] dim={dim} 必须能被 {LANES} 整除")


def _aiv_cores() -> int:
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        return min(getattr(props, "vector_core_num", 0) or props.multi_processor_count, _AIV_CORES)
    except Exception:
        return 56


def make_inputs(rows, dim, has_gamma, device, seed=7):
    if rows * dim <= _DEVICE_GEN_ELEMS:
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(rows, dim, generator=gen).to(torch.bfloat16)
        dy = torch.randn(rows, dim, generator=gen).to(torch.bfloat16)
        gamma = (
            torch.randn(dim, generator=gen).to(torch.bfloat16)
            if has_gamma else None
        )
        return x.to(device), dy.to(device), (gamma.to(device) if gamma is not None else None), (x, dy, gamma)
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
    assert RMSNORM_CASES
    for cfg in RMSNORM_CASES:
        validate_case(cfg)


@pytest.mark.parametrize("cfg", RMSNORM_CASES, ids=CASE_IDS)
def test_rmsnorm_correctness(cfg, npu_device):
    """fwd (Y/RSTD) + bwd (DX/DG) vs 分块 FP32 autograd 参考."""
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
        assert torch.isfinite(rstd.cpu()).all()
        assert torch.isfinite(dx.float().cpu()).all()
        print(f"[correctness] {tag}: 冒烟 PASS (大 shape, 仅有限性检查)")
        return

    # PR #46: DG 为 FP32 (不再是 BF16)
    for name, out, ref in (("Y", y, y_ref), ("RSTD", rstd, rstd_ref),
                           ("DX", dx, dx_ref), ("DG", dg, dg_ref)):
        if ref is None:
            assert out is None, f"[{tag}] {name} 应为 None"
            continue
        out_f, ref_f = out.float().cpu(), ref.float()
        max_abs = (out_f - ref_f).abs().max().item()
        assert torch.allclose(out_f, ref_f, rtol=rtol, atol=atol), (
            f"[{tag}] {name} 数值超出容差: max_abs_diff={max_abs:.4e}"
        )
        print(f"[correctness] {tag} {name}: max_abs={max_abs:.4e} "
              f"(atol={atol:g}, rtol={rtol:g}) PASS")


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("RMSNORM_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _rounds_us(fn):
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
    rows, dim, has_gamma = cfg["rows"], cfg["dim"], cfg.get("has_gamma", True)
    x, _, gamma, _ = make_inputs(rows, dim, has_gamma, npu_device, cfg.get("seed", 7))
    cores = _aiv_cores()

    fn = lambda: rms_norm_fwd(x, dim, gamma, aiv_cores=cores)
    fn()
    torch.npu.synchronize()

    us = _rounds_us(fn)
    nbytes = 2 * rows * dim * 2 + (2 * dim if has_gamma else 0)
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] rmsnorm_fwd_{_case_id(cfg)} rows={rows} dim={dim}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s{suffix}")
    del x
    torch.npu.empty_cache()
    assert us > 0


@pytest.mark.parametrize("cfg", PERF_CASES, ids=PERF_IDS)
def test_rmsnorm_bwd_perf(cfg, npu_device):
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
              if has_gamma else 3 * rows * dim * 2 + 4 * rows)
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] rmsnorm_bwd_{_case_id(cfg)} rows={rows} dim={dim}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s{suffix}")
    del x, dy
    torch.npu.empty_cache()
    assert us > 0
