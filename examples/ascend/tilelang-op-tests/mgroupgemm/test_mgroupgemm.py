# -*- coding: utf-8 -*-
"""M-GroupGemm (deepgemm m-grouped contiguous NT) pytest 测试脚本.

来源参考 (tile-ai/tilelang main examples/ascend/deepgemm, commit d6ae2bc 2026-12-14):
    整包逐字复制为 ``deepgemm/`` 子包 (api/config/epilogue/kernels +
    _heuristics.pyx), 包内相对导入原生保持, 无需平铺。
    被测入口: ``m_grouped_bf16_gemm_nt_contiguous`` /
             ``m_grouped_fp8_gemm_nt_contiguous``

算子契约 (用户规格):
    N=4096, K=1536 编译静态 (compiled_dims="nk"); G ∈ [1,128);
    M_alloc ∈ (0, 1048576) 且 %256==0; 分组对齐 256 行:
    start_0=0, start_g=ceil(end_{g-1}/256)*256, 0≤start_g≤end_g≤M_alloc;
    grouped_layout=[G] int32 存各组结束偏移 (psum layout, use_psum_layout 必开)。
    BF16: A[M_alloc,K] bf16 (K-major) × B[G,N,K] bf16 → D[M_alloc,N] bf16/fp32。
    FP8 : A/B float8_e4m3fn + SFA[M_alloc,ceil(K/32)]/SFB[G,N,ceil(K/32)] fp32
          (granularity (1,1,32), UE8M0 可编码 2 的整数次幂), 或 int16 打包
          (每元素 2 个 UE8M0 指数, ceil(K/64) 列)。
    padding 行不保证写入/为零; 组间不求和。

精度判据 (上游口径): 小整数输入 (-2..2) 使 BF16/FP8 点积与 FP32 累加在
    参考侧精确 → 有效行区间 [start_g, end_g) 逐元素 rtol=0/atol=0;
    padding 输入行置零 → padding 输出可断言为零 (哨兵 NaN 预填抓漏写)。

依赖: ``tilelang_deepgemm_heuristics`` (Cython 扩展, 由 _heuristics.pyx 构建,
    随 tilelang-asc 原生库目录分发)。缺失时可用本目录 build_heuristics.py 构建。

运行方式
    pytest mgroupgemm/test_mgroupgemm.py -v -s
    pytest mgroupgemm/test_mgroupgemm.py -v -k "not perf"
    MGEMM_LARGE=1 pytest mgroupgemm/test_mgroupgemm.py -v -s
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
    import tilelang_deepgemm_heuristics  # noqa: F401
    from deepgemm import (api as dg_api, m_grouped_bf16_gemm_nt_contiguous,
                          m_grouped_fp8_gemm_nt_contiguous)
    from deepgemm.kernels.common import MK_ALIGNMENT
except ImportError as exc:
    pytest.skip(f"缺少运行依赖 (含 tilelang_deepgemm_heuristics): {exc}",
                allow_module_level=True)

N_DEF, K_DEF = 4096, 1536
ALN = MK_ALIGNMENT          # 256
G_MAX, M_MAX = 128, 1048576
PERF_WARMUP = 10
PERF_REPEAT = 50
_IS_LARGE = os.environ.get("MGEMM_LARGE") == "1"


# ---------------------------------------------------------------------------
# 1. 用例表 (ends = 各组结束偏移列表; M_alloc 自动 = align(end 最后一组))
# ---------------------------------------------------------------------------

MG_CASES = [
    # 上游 parity (小尺寸, N32/K64)
    dict(label="upstream-g2", ends=[17, 289], N=32, K=64),
    # 单组满铺 / 边界对齐
    dict(label="g1-full", ends=[1024], N=256, K=128),
    dict(label="end-on-align", ends=[256, 512], N=256, K=128),      # 组间零间隙
    dict(label="zero-gap-group", ends=[256, 256, 560], N=256, K=128),   # 空组 M_g=0
    dict(label="gaps-mixed", ends=[17, 289, 560, 1540], N=256, K=128),
    # G 边界
    dict(label="g1-single", ends=[257], N=128, K=64),
    dict(label="g127-many", ends=[(g + 1) * 1024 for g in range(127)], N=128, K=64),
    # 默认工作负载尺寸 (N4096/K1536, 规格建议值)
    dict(label="wl-g8", ends=[768, 1536, 2304, 3072, 3840, 4608, 5376, 6144],
         N=N_DEF, K=K_DEF),
    dict(label="wl-g8-uneven", ends=[129, 1540, 1795, 3072, 3330, 4610, 5380, 8192],
         N=N_DEF, K=K_DEF),
    # dtype 输出与 FP8 分支由独立参数化测试覆盖 (下方)
]

MG_FP8_CASES = [
    dict(label="fp8-small", ends=[17, 289], N=32, K=64),
    dict(label="fp8-gaps", ends=[256, 260, 1040], N=256, K=128),
    dict(label="fp8-wl-g8", ends=[768, 1536, 2304, 3072, 3840, 4608, 5376, 6144],
         N=N_DEF, K=K_DEF),
]

PERF_CASES = [
    dict(label="bf16-m8k-g8", ends=[1024 * i for i in range(1, 9)], N=N_DEF, K=K_DEF),
    dict(label="bf16-m32k-g8", ends=[4096 * i for i in range(1, 9)], N=N_DEF, K=K_DEF),
    dict(label="fp8-m8k-g8", ends=[1024 * i for i in range(1, 9)], N=N_DEF, K=K_DEF, fp8=True),
    dict(label="fp8-m32k-g8", ends=[4096 * i for i in range(1, 9)], N=N_DEF, K=K_DEF, fp8=True),
    dict(label="bf16-m64k-g64", ends=[1024 * i for i in range(1, 65)], N=N_DEF, K=K_DEF,
         large=True),
    dict(label="fp8-m1024-g1", ends=[1024], N=N_DEF, K=K_DEF, fp8=True),
]


def _case_id(cfg: dict) -> str:
    return f"mgg_{cfg['label']}"


def _group_bounds(ends):
    """(start_g, end_g, M_alloc): start_0=0, start_g=align(ends[g-1])."""
    starts, prev = [], 0
    for e in ends:
        starts.append(prev)
        prev = (e + ALN - 1) // ALN * ALN
    return list(zip(starts, ends)), prev


def validate_case_cfg(cfg: dict) -> None:
    tag = _case_id(cfg)
    ends = cfg["ends"]
    if not 1 <= len(ends) < G_MAX:
        raise ValueError(f"[{tag}] G={len(ends)} 不在 [1, {G_MAX})")
    bounds, m_alloc = _group_bounds(ends)
    if not 0 < m_alloc < M_MAX or m_alloc % ALN != 0:
        raise ValueError(f"[{tag}] M_alloc={m_alloc} 非法 (需 %256==0)")
    for s, e in bounds:
        if not 0 <= s <= e:
            raise ValueError(f"[{tag}] 分组边界非法 start={s} end={e} (需 end_g >= align(end_(g-1)))")
    if any(b[1] < a[1] for a, b in zip(bounds, bounds[1:])):
        raise ValueError(f"[{tag}] ends 非单调")


# ---------------------------------------------------------------------------
# 2. 输入构造 (小整数精确参考) + 校验
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


def _rand_small(shape, seed):
    return torch.randint(-2, 3, shape, generator=torch.Generator().manual_seed(seed)).float()


def _build_grouped(cfg, seed=7, d_dtype=None, fp8=False, scale_pow=0, packed_int16=False):
    """返回 (a, b, [sfa, sfb], layout, ends, m_alloc, d_dtype, ref 计算所需 cpu 张量)."""
    ends = cfg["ends"]
    N, K = cfg["N"], cfg["K"]
    bounds, m_alloc = _group_bounds(ends)
    G = len(ends)
    d_dtype = d_dtype or (torch.bfloat16)

    a = _rand_small((m_alloc, K), seed)
    b = _rand_small((G, N, K), seed + 1)
    # padding 行置零: 有效区间外的所有行 (保证 padding 输出可预期, 哨兵抓漏写)
    covered = torch.zeros(m_alloc, dtype=torch.bool)
    for s, e in bounds:
        covered[s:e] = True
    a[~covered] = 0.0

    layout = torch.tensor(ends, dtype=torch.int32)

    if fp8:
        a_q = a.to(torch.float8_e4m3fn)
        b_q = b.to(torch.float8_e4m3fn)
        cols = (K + 31) // 32
        if packed_int16:
            cols = (K + 63) // 64
            packed = torch.full((m_alloc, cols), 0x7F7F, dtype=torch.int16)
            sfa = packed
            sfb = torch.full((G, N, cols), 0x7F7F, dtype=torch.int16)
        else:
            fa = torch.full((m_alloc, cols), 2.0 ** scale_pow, dtype=torch.float32)
            fb = torch.full((G, N, cols), 2.0 ** scale_pow, dtype=torch.float32)
            sfa, sfb = fa, fb
        scale_eff = float(2.0 ** scale_pow)
        ref_a = a_q.float()
        ref_b = b_q.float()
    else:
        a_q = a.to(torch.bfloat16)
        b_q = b.to(torch.bfloat16)
        sfa = sfb = None
        scale_eff = 1.0
        ref_a, ref_b = a_q.float(), b_q.float()

    # 精确参考: d[start:end] = (a * scale) @ (b * scale).T 逐组
    # 小整数点积的 FP32 和是精确整数; 整数 |s|>256 在 BF16 不可精确表示,
    # 需与 kernel 一样做最终一次 BF16 RTNE (上游 expected.bfloat16() 口径)
    ref_rows = (ref_a * scale_eff).view(m_alloc, K)
    expected = torch.full((m_alloc, N), float("nan"), dtype=torch.float32)
    for g, (s, e) in enumerate(bounds):
        if e > s:
            expected[s:e] = ref_rows[s:e] @ (ref_b[g] * scale_eff).T
    if d_dtype is torch.bfloat16:
        expected = expected.bfloat16().float()
    return dict(a=a_q, b=b_q, sfa=sfa, sfb=sfb, layout=layout, bounds=bounds,
                m_alloc=m_alloc, N=N, K=K, d_dtype=d_dtype, expected=expected, fp8=fp8,
                packed_int16=packed_int16)


def _run_and_check(built, npu_device):
    m_alloc, N, K = built["m_alloc"], built["N"], built["K"]
    a = built["a"].to(npu_device)
    b = built["b"].to(npu_device)
    layout = built["layout"].to(npu_device)
    d = torch.full((m_alloc, N), float("nan"), dtype=built["d_dtype"], device=npu_device)

    if built["fp8"]:
        sfa = built["sfa"].to(npu_device)
        sfb = built["sfb"].to(npu_device)
        m_grouped_fp8_gemm_nt_contiguous((a, sfa), (b, sfb), d, layout,
                                         use_psum_layout=True)
    else:
        m_grouped_bf16_gemm_nt_contiguous(a, b, d, layout, use_psum_layout=True)
    torch.npu.synchronize()

    d_cpu = d.cpu().float()
    expected = built["expected"]
    problems = []
    for (s, e) in built["bounds"]:
        if e <= s:
            continue
        seg, ref = d_cpu[s:e], expected[s:e]
        if not torch.equal(seg, ref):
            diff = (seg - ref).abs().max().item() if torch.isfinite(ref).all() else float("nan")
            nbad = int((seg != ref).sum())
            problems.append(f"[{s},{e}) 不符: bad={nbad} max_abs={diff:.4g}")
    if d_cpu.isnan().any():
        problems.append(f"仍有 {int(d_cpu.isnan().sum())} 个 NaN (漏写)")
    assert not problems, "\n".join(problems[:6])
    return d_cpu


# ---------------------------------------------------------------------------
# 3. 静态校验
# ---------------------------------------------------------------------------

def test_case_configs_satisfy_kernel_constraints():
    assert MG_CASES and MG_FP8_CASES and PERF_CASES
    for cfg in MG_CASES + MG_FP8_CASES + PERF_CASES:
        validate_case_cfg(cfg)


# ---------------------------------------------------------------------------
# 4. NPU 精度
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", MG_CASES, ids=[_case_id(c) for c in MG_CASES])
def test_mgroupgemm_bf16_correctness(cfg, npu_device):
    validate_case_cfg(cfg)
    built = _build_grouped(cfg)
    _run_and_check(built, npu_device)
    print(f"[correctness] {_case_id(cfg)} bf16: {len(cfg['ends'])} 组 "
          f"M_alloc={built['m_alloc']} 精确门 PASS")


def test_mgroupgemm_bf16_fp32_output(npu_device):
    """输出 dtype=FP32 变体 (N=256/K=128 工作尺寸)."""
    cfg = dict(label="out-fp32", ends=[300, 820], N=256, K=128)
    built = _build_grouped(cfg, d_dtype=torch.float32)
    _run_and_check(built, npu_device)
    print("[correctness] mgg_out-fp32: FP32 输出精确门 PASS")


@pytest.mark.parametrize("cfg", MG_FP8_CASES, ids=[_case_id(c) for c in MG_FP8_CASES])
def test_mgroupgemm_fp8_correctness(cfg, npu_device):
    validate_case_cfg(cfg)
    built = _build_grouped(cfg, fp8=True)
    _run_and_check(built, npu_device)
    print(f"[correctness] {_case_id(cfg)} fp8 (1,1,32) unit-scale: PASS")


def test_mgroupgemm_fp8_power_of_two_scales(npu_device):
    """UE8M0 非单位 2 幂 scale (2^-3) 参与反量化."""
    cfg = dict(label="fp8-scale", ends=[289], N=128, K=64)
    built = _build_grouped(cfg, fp8=True, scale_pow=-3)
    _run_and_check(built, npu_device)
    print("[correctness] mgg_fp8-scale: scale=2^-3 精确门 PASS")


def test_mgroupgemm_fp8_int16_packed_scales(npu_device):
    """int16 打包 UE8M0 scale 直通路径 (0x7F7F=单位, bench 同款)."""
    cfg = dict(label="fp8-int16", ends=[17, 289], N=32, K=64)
    built = _build_grouped(cfg, fp8=True, packed_int16=True)
    _run_and_check(built, npu_device)
    print("[correctness] mgg_fp8-int16: int16 打包 scale PASS")


def test_mgroupgemm_rejects_invalid(npu_device):
    """契约拒绝: use_psum_layout=False / M 非 256 倍数 / layout 非 int32."""
    a = _rand_small((256, 64), 1).bfloat16().to(npu_device)
    b = _rand_small((1, 32, 64), 2).bfloat16().to(npu_device)
    d = torch.empty((256, 32), dtype=torch.bfloat16, device=npu_device)
    with pytest.raises(ValueError, match="psum"):
        m_grouped_bf16_gemm_nt_contiguous(a, b, d, torch.tensor([256], dtype=torch.int32,
                                                                device=npu_device),
                                          use_psum_layout=False)
    a_bad = _rand_small((300, 64), 1).bfloat16().to(npu_device)  # 300 % 256 != 0
    with pytest.raises(ValueError, match="padding"):
        m_grouped_bf16_gemm_nt_contiguous(a_bad, b, torch.empty((300, 32), dtype=torch.bfloat16,
                                                                device=npu_device),
                                          torch.tensor([300], dtype=torch.int32, device=npu_device))
    with pytest.raises(ValueError, match="int32"):
        m_grouped_bf16_gemm_nt_contiguous(a, b, d,
                                          torch.tensor([256], dtype=torch.int64, device=npu_device))


# ---------------------------------------------------------------------------
# 5. 性能 (N=4096 K=1536 默认工作负载; 全 API 调用含 scale transform)
# ---------------------------------------------------------------------------

def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("MGEMM_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _rounds_us(fn):
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for i in range(rounds):
        us = _bench_us(fn)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {i + 1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


@pytest.mark.parametrize("cfg", PERF_CASES, ids=[_case_id(c) for c in PERF_CASES])
def test_mgroupgemm_perf(cfg, npu_device):
    validate_case_cfg(cfg)
    if cfg.get("large") and not _IS_LARGE:
        pytest.skip("设置 MGEMM_LARGE=1 启用大规模性能用例")
    built = _build_grouped(cfg, fp8=cfg.get("fp8", False))
    m_alloc, N, K = built["m_alloc"], built["N"], built["K"]
    a = built["a"].to(npu_device)
    b = built["b"].to(npu_device)
    layout = built["layout"].to(npu_device)
    d = torch.empty((m_alloc, N), dtype=torch.bfloat16, device=npu_device)
    if built["fp8"]:
        sfa = built["sfa"].to(npu_device)
        sfb = built["sfb"].to(npu_device)
        fn = lambda: m_grouped_fp8_gemm_nt_contiguous((a, sfa), (b, sfb), d, layout)  # noqa: E731
    else:
        fn = lambda: m_grouped_bf16_gemm_nt_contiguous(a, b, d, layout)  # noqa: E731
    fn()
    torch.npu.synchronize()

    valid_rows = sum(e - s for s, e in built["bounds"])
    flops = 2.0 * valid_rows * N * K
    sizeof = 1 if built["fp8"] else 2
    nbytes = (valid_rows * K * sizeof + len(layout) * N * K * sizeof
              + valid_rows * N * 2 + valid_rows * ((K + 31) // 32) * 4 * int(built["fp8"]))
    us = _rounds_us(fn)
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    mode = "fp8" if built["fp8"] else "bf16"
    print(f"[perf][tilelang] mgroupgemm_{_case_id(cfg)} {mode} M_alloc={m_alloc} "
          f"M_valid={valid_rows} N={N} K={K} G={len(built['bounds'])}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s | "
          f"{flops / (us * 1e-6) / 1e12:.1f} TFLOPS{suffix}")
    del a, b, d
    torch.npu.empty_cache()
    assert us > 0


# ---------------------------------------------------------------------------
# 6. FP8 m-grouped fast-path / grouped_sf 专项 (tilelang-asc PR#48 测试点整合)
#    仅 28 AIC (950PR) 启用 fast path; 其余 SKU 自带 fallback 到启发式路径.
# ---------------------------------------------------------------------------

def _require_28_cores():
    try:
        cores = int(torch.npu.get_device_properties(
            torch.npu.current_device()).cube_core_num)
    except Exception:
        cores = 0
    if cores != 28:
        pytest.skip(f"PR#48 fast-path 需要 28 AIC (950PR), 当前 {cores}")


_FP8_SCHEDULE_CASES = {c["label"]: c for c in PERF_CASES}
# generic 256x256 调度: 搬两个满 4096 宽 SF chunk, 末 512 K 复用第一个 L1 槽
_FP8_SCHEDULE_CASES["fp8-scale-reuse"] = dict(
    label="fp8-scale-reuse", ends=[256], N=256, K=8704, fp8=True)


def test_fp8_dynamic_m_and_groups_reuse_kernels(npu_device, monkeypatch):
    """变 M / 变 G (含跨 tile 宽度) 必须复用同一 GEMM kernel 与 SF 打包 kernel."""
    _require_28_cores()

    def observe(name):
        build = getattr(dg_api, name)
        kernels = []

        def tracked(*args, **kwargs):
            kernel = build(*args, **kwargs)
            kernels.append(kernel)
            return kernel

        monkeypatch.setattr(dg_api, name, tracked)
        return kernels

    gemms = observe("build_fp8_gemm")
    packers = observe("build_grouped_sf")
    layouts = (
        [256],
        [0] * 7 + [256],                                     # 空组前置
        [256 * i for i in range(1, 9)],
        [17, 256, 509],                                      # 4 tiles 由 8 核分半
        [1024],
        [129, 256, 1024],
        [512, 1024],
        [1024, 1281, 1536],                                  # 12 个 split tile + 尾空组
        [1792],                                              # 恰好 4 个满波
        [2304],                                              # 5 满波后小尾巴保持 wide
        [3072],                                              # 恰好 56 个 scale tile
        [3328],                                              # 58 tile → 2 AIV 二次迭代
    )
    for ends in layouts:
        built = _build_grouped(dict(ends=ends, N=N_DEF, K=K_DEF), fp8=True)
        _run_and_check(built, npu_device)
    for kernels in (gemms, packers):
        assert len(kernels) == len(layouts), (len(kernels), len(layouts))
        assert all(kernel is kernels[0] for kernel in kernels)
    print("[reuse] fp8 dynamic M/G 共享同一 GEMM/SF kernel PASS")


def test_fp8_grouped_sf_trailing_padding(npu_device):
    """grouped_sf 打包行级单测: 末组后整段 padding / NaN padding 行 / 0x7F7F 单位对."""
    _require_28_cores()
    pack = dg_api.build_grouped_sf(4096, 48, 56)
    for ends in ([129], [0, 17, 256, 385, 512]):
        bounds, aligned = _group_bounds(ends)
        m = aligned + 256
        a = torch.full((m, 48), float("nan"))
        expected = torch.zeros((24, m), dtype=torch.int16)
        for start, end in bounds:
            a[start:end] = 1.0
            expected[:, start:end] = 0x7F7F  # 两个 UE8M0 单位 scale
        b = torch.ones((len(ends), 4096, 48), device=npu_device)
        sa = torch.full_like(expected, -1, device=npu_device)
        sb = torch.empty((len(ends), 24, 4096), dtype=torch.int16, device=npu_device)
        pack(a.to(npu_device), b,
             torch.tensor(ends, dtype=torch.int32, device=npu_device), sa, sb)
        torch.testing.assert_close(sa.cpu(), expected, rtol=0, atol=0)
    print("[pack] fp8 grouped_sf trailing padding/NaN rows PASS")


@pytest.mark.parametrize("label,ragged", [
    ("fp8-m1024-g1", [789]),
    ("fp8-m8k-g8", [17, 256, 1535, 3050, 4096, 5090, 6160, 8192]),
    ("fp8-m32k-g8", [4017, 8192, 12163, 16384, 20480, 24553, 28672, 32761]),
    ("fp8-scale-reuse", [199]),
], ids=["fp8-m1024-g1", "fp8-m8k-g8", "fp8-m32k-g8", "fp8-scale-reuse"])
def test_fp8_fastpath_exact_oracle(label, ragged, npu_device):
    """精确 oracle: 单位 scale 逐位门 + 原地改 ends/scales + 非均匀 2^k scale + NaN padding."""
    case = _build_grouped(_FP8_SCHEDULE_CASES[label], fp8=True)
    a, b, sa, sb, ends = (case[k].to(npu_device)
                          for k in ("a", "b", "sfa", "sfb", "layout"))
    d = torch.empty_like(case["expected"], device=npu_device, dtype=torch.bfloat16)

    def run():
        d.fill_(float("nan"))
        m_grouped_fp8_gemm_nt_contiguous((a, sa), (b, sb), d, ends)
        return d.cpu().float()

    torch.testing.assert_close(run(), case["expected"], rtol=0, atol=0)
    if label == "fp8-m1024-g1":
        # 固定分配与 JIT 入口, 只把末波从 split 改 wide: 仅前 768 行被调度
        ends.fill_(768)
        torch.testing.assert_close(run()[:768], case["expected"][:768], rtol=0, atol=0)
    bounds, m = _group_bounds(ragged)
    assert m == case["m_alloc"]
    rng = torch.Generator().manual_seed(23)
    # 所有乘积为 1/16 的倍数, FP32 累加小整数精确
    fa, fb = [2.0 ** torch.randint(-2, 1, s.shape, generator=rng).float()
              for s in (sa, sb)]
    valid = torch.zeros(m, dtype=torch.bool)
    for start, end in bounds:
        valid[start:end] = True
    fa[~valid] = float("nan")  # padding 必须在 UE8M0 校验前被忽略
    sa.copy_(fa)
    sb.copy_(fb)
    ends.copy_(torch.tensor(ragged, dtype=torch.int32))
    actual = run()
    for g, (start, end) in enumerate(bounds):
        if start == end:
            continue
        x = case["a"][start:end].float() * fa[start:end].repeat_interleave(32, dim=-1)
        w = case["b"][g].float() * fb[g].repeat_interleave(32, dim=-1)
        expected = (x @ w.T).bfloat16().float()
        torch.testing.assert_close(actual[start:end], expected, rtol=0, atol=0)
    print(f"[oracle] {label} 单位/非均匀 scale + 变更 psum 精确门 PASS")
