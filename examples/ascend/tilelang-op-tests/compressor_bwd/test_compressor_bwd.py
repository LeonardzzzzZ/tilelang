# -*- coding: utf-8 -*-
"""Compressor pooling backward (compressor grad) pytest 测试脚本.

来源参考 (yangsichan/tilelang-asc PR #39, examples/ascend/compressor):
    - kernel 实现:   kernel.py         (逐字, compressor_backward /
                       compressor_backward_zero)
    - 调用封装:      compressor_bwd.py (逐字, 仅包内导入改平铺)
    - 参考实现:      reference.py      (逐字, FP32 backward_math + BF16 舍入
                       对齐版 backward_rounded + compress_forward)

算子契约 (用户规格 + PR README):
    N ∈ [1, 4096] 且 N ≤ T; T ∈ [1, 131072]; H ∈ {4096, 7168} (kernel 允许任意
    %256); D ∈ {128, 512}; r ∈ [2, 128]; c ∈ {1, 2}, cD % 256 == 0.
    场景: C4A=(2,4,512), C4Li=(2,4,128), C128A=(1,128,512) × Flash/Pro.
    输入 x [B,S,H] 或 packed [T,H] (BF16/FP16) + wkv/wgate [cD,H] 同 dtype +
    d_cmp [M,D] (FP32 或同 dtype) + softmax/kv [M, cr, D] FP32 +
    cu_seqlens/out_cu_seqlens/seqused/start_pos 元数据;
    输出 d_x [同 x] / d_wkv / d_wgate (同 dtype, Cube 内 FP32 累加) /
    d_ape [r, cD] FP32; M=0 时四路全零.

精度判据 (上游 ops-transformer 对标口径):
    每路输出 >= 99.5% 元素通过 dtype 级 isclose (BF16 rtol=0.0078125/atol=1e-4,
    FP16 0.02/0.02, FP32 0.005/2.5e-5); 未通过元素归一化相对误差 < 10;
    非有限值不匹配=0; 窗格外 d_x 行为精确零; 重放逐位一致.

运行方式
    pytest compressor_bwd/test_compressor_bwd.py -v -s
    pytest compressor_bwd/test_compressor_bwd.py -v -k "not perf"
    COMPRESSOR_BWD_LARGE=1 pytest compressor_bwd/test_compressor_bwd.py -v -s
"""

import os
import statistics
import sys
from itertools import accumulate

import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import torch
    import torch_npu  # noqa: F401
    import tilelang  # noqa: F401
    from tilelang.profiler import do_bench
    from compressor_bwd import compressor_bwd
    from cb_reference import backward_math, backward_rounded, compress_forward
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

# 上游 PR #39 判据 (BF16/FP32 gate 对齐 ops-transformer 对比口径)
_TOLERANCES = {
    torch.bfloat16: (0.0078125, 0.0001),
    torch.float16: (0.02, 0.02),
    torch.float32: (0.005, 0.000025),
}
_OUTPUTS = ("d_x", "d_wkv", "d_wgate", "d_ape")

PERF_WARMUP = 10
PERF_REPEAT = 50
_IS_LARGE = os.environ.get("COMPRESSOR_BWD_LARGE", os.environ.get("TILELANG_COMPRESSOR_LARGE_TESTS")) == "1"

# ---------------------------------------------------------------------------
# 1. 用例表
# ---------------------------------------------------------------------------

BWD_CASES = [
    # ---- Flash dense (三大场景) ----
    dict(label="flash-c4a-dense-t128", batch=1, seq=128, hidden=4096, head_dim=512, r=4, c=2),
    dict(label="flash-c4a-dense-t256-fp32dcmp", batch=1, seq=256, hidden=4096, head_dim=512,
         r=4, c=2, d_cmp_dtype=torch.float32),
    dict(label="flash-c4li-dense-t128", batch=1, seq=128, hidden=4096, head_dim=128, r=4, c=2),
    dict(label="flash-c128a-dense-t256", batch=1, seq=256, hidden=4096, head_dim=512, r=128, c=1),
    # ---- Pro dense ----
    dict(label="pro-c4a-dense-t128", batch=1, seq=128, hidden=7168, head_dim=512, r=4, c=2),
    dict(label="pro-c4li-dense-t128", batch=1, seq=128, hidden=7168, head_dim=128, r=4, c=2),
    dict(label="pro-c128a-dense-t256", batch=1, seq=256, hidden=7168, head_dim=512, r=128, c=1),
    # ---- dtype / 路径覆盖 ----
    dict(label="fp16-c4a-dense", batch=1, seq=128, hidden=4096, head_dim=512, r=4, c=2,
         dtype=torch.float16),
    dict(label="c4a-dense-t255-generic", batch=1, seq=255, hidden=4096, head_dim=512, r=4, c=2),
    dict(label="c4a-dense-b2-seqused", batch=2, seq=64, hidden=4096, head_dim=512, r=4, c=2,
         seqused=[40, 64]),
    # ---- packed / ragged / 边界 ----
    dict(label="packed-3-5-compact", lengths=[3, 5], hidden=4096, head_dim=512, r=4, c=2, compact=True),
    dict(label="packed-ragged-d512", lengths=[3, 9, 1, 5], hidden=4096, head_dim=512, r=4, c=2, compact=True),
    dict(label="packed-seqused-startpos", lengths=[17, 7], hidden=4096, head_dim=512, r=4, c=2,
         seqused=[5, 0], start_pos=[1, 0], compact=True, dtype=torch.float16),
    dict(label="packed-c128a-compact", lengths=[127, 130], hidden=4096, head_dim=512, r=128, c=1, compact=True),
    dict(label="packed-n4-equal", lengths=[64, 64, 64, 64], hidden=4096, head_dim=128, r=4, c=2),
    dict(label="startpos-c1", lengths=[65], hidden=4096, head_dim=512, r=4, c=1, start_pos=[2]),
    dict(label="r2-min-c2", lengths=[8, 8], hidden=4096, head_dim=128, r=2, c=2),
    dict(label="r3-odd", lengths=[9], hidden=512, head_dim=128, r=3, c=2),
    dict(label="nonstd-h2048", lengths=[128], hidden=2048, head_dim=512, r=4, c=2),
    dict(label="cube-blocks-3", batch=1, seq=512, hidden=256, head_dim=512, r=4, c=1, cube_blocks=3),
    dict(label="zero-m", lengths=[2, 3], hidden=4096, head_dim=512, r=4, c=2, compact=True,
         expect_zero=True),
    # ---- 大精度 (opt-in; CPU golden GEMM 较慢) ----
    dict(label="large-c4a-t8192", batch=1, seq=8192, hidden=4096, head_dim=512, r=4, c=2, large=True),
    dict(label="large-c4li-t8192", batch=1, seq=8192, hidden=4096, head_dim=128, r=4, c=2, large=True),
    dict(label="large-c128a-t8192", batch=1, seq=8192, hidden=4096, head_dim=512, r=128, c=1, large=True),
    dict(label="large-pro-c4a-t8192", batch=1, seq=8192, hidden=7168, head_dim=512, r=4, c=2, large=True),
    dict(label="large-c4a-t8196-tail", batch=1, seq=8196, hidden=4096, head_dim=512, r=4, c=2,
         d_cmp_dtype=torch.float32, large=True),
    # ---- 性能 (无需 CPU golden, device 侧生成保存的窗口张量) ----
    dict(label="perf-flash-c4a-t2048", batch=1, seq=2048, hidden=4096, head_dim=512, r=4, c=2, perf=True),
    dict(label="perf-flash-c4a-t8192", batch=1, seq=8192, hidden=4096, head_dim=512, r=4, c=2, perf=True),
    dict(label="perf-flash-c4li-t8192", batch=1, seq=8192, hidden=4096, head_dim=128, r=4, c=2, perf=True),
    dict(label="perf-flash-c128a-t8192", batch=1, seq=8192, hidden=4096, head_dim=512, r=128, c=1, perf=True),
    dict(label="perf-pro-c4a-t8192", batch=1, seq=8192, hidden=7168, head_dim=512, r=4, c=2, perf=True),
    dict(label="perf-pro-c4li-t8192", batch=1, seq=8192, hidden=7168, head_dim=128, r=4, c=2, perf=True),
    dict(label="perf-pro-c128a-t8192", batch=1, seq=8192, hidden=7168, head_dim=512, r=128, c=1, perf=True),
    dict(label="perf-packed-n4-t8192", lengths=[2047, 1, 2048, 4096], hidden=4096, head_dim=512,
         r=4, c=2, compact=True, perf=True),
    dict(label="perf-flash-c4a-t32768", batch=1, seq=32768, hidden=4096, head_dim=512, r=4, c=2,
         perf=True, large=True),
    dict(label="perf-flash-c4li-t131072", batch=1, seq=131072, hidden=4096, head_dim=128, r=4, c=2,
         perf=True, large=True),
]


def _case_id(cfg: dict) -> str:
    if "lengths" in cfg:
        t = sum(cfg["lengths"])
        n = len(cfg["lengths"])
        packed = f"-t{t}-n{n}"
    else:
        packed = f"-b{cfg['batch']}t{cfg['seq'] * cfg['batch']}"
    return (f"cb_h{cfg['hidden']}-d{cfg['head_dim']}-r{cfg['r']}c{cfg['c']}"
            f"{packed}-{cfg['label']}")


def validate_case_cfg(cfg: dict) -> None:
    tag = _case_id(cfg)
    if cfg["head_dim"] not in (128, 512):
        raise ValueError(f"[{tag}] D={cfg['head_dim']} 不在 {{128, 512}}")
    if cfg["c"] not in (1, 2):
        raise ValueError(f"[{tag}] c={cfg['c']} 不在 {{1, 2}}")
    if (cfg["c"] * cfg["head_dim"]) % 256 != 0:
        raise ValueError(f"[{tag}] cD={cfg['c'] * cfg['head_dim']} 必须被 256 整除")
    if not 2 <= cfg["r"] <= 128:
        raise ValueError(f"[{tag}] r={cfg['r']} 超出 [2, 128]")
    if cfg["hidden"] % 256 != 0 or cfg["hidden"] < 256:
        raise ValueError(f"[{tag}] H={cfg['hidden']} 必须为 256 的正倍数")
    total = sum(cfg["lengths"]) if "lengths" in cfg else cfg["batch"] * cfg["seq"]
    n = len(cfg["lengths"]) if "lengths" in cfg else cfg["batch"]
    if not 1 <= total <= 131072:
        raise ValueError(f"[{tag}] T={total} 超出 [1, 131072]")
    if not 1 <= n <= 4096:
        raise ValueError(f"[{tag}] N={n} 超出 [1, 4096]")


# ---------------------------------------------------------------------------
# 2. 输入生成与判据工具
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


def _make_cpu_base(cfg, seed=0):
    dtype = cfg.get("dtype", torch.bfloat16)
    torch.manual_seed(seed)
    lengths = cfg.get("lengths")
    if lengths is None:
        x = torch.randn(cfg["batch"], cfg["seq"], cfg["hidden"], dtype=dtype)
    else:
        x = torch.randn(sum(lengths), cfg["hidden"], dtype=dtype)
    c, D, H, r = cfg["c"], cfg["head_dim"], cfg["hidden"], cfg["r"]
    scale = H**-0.5
    wkv = torch.randn(c * D, H, dtype=dtype) * scale
    wgate = torch.randn(c * D, H, dtype=dtype) * scale
    ape = torch.randn(r, c * D) * 0.1
    return x, wkv, wgate, ape


def _metadata(cfg, used):
    meta = {}
    if "lengths" in cfg:
        meta["cu_seqlens"] = torch.tensor(list(accumulate(cfg["lengths"], initial=0)), dtype=torch.int32)
    if cfg.get("seqused") is not None:
        meta["seqused"] = list(cfg["seqused"])
    if cfg.get("start_pos") is not None:
        meta["start_pos"] = list(cfg["start_pos"])
    if cfg.get("compact"):
        r = cfg["r"]
        meta["out_cu_seqlens"] = torch.tensor(
            list(accumulate((n // r for n in used), initial=0)), dtype=torch.int32)
    return meta


def _check_output(actual, expected):
    """上游口径: >=99.5% isclose + 归一化相对误差 < 10 + 非有限不匹配=0."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, (f"shape/dtype: got {tuple(actual.shape)} {actual.dtype}, "
                       f"want {tuple(expected.shape)} {expected.dtype}")
    rtol, atol = _TOLERANCES[expected.dtype]
    total = actual.numel()
    if total == 0:
        return True, "fulfill=100.000000% max_rel=0 bad=0"
    count, bad, max_rel = 0, 0, 0.0
    for a, e in zip(actual.reshape(-1).split(1 << 20), expected.reshape(-1).split(1 << 20), strict=True):
        a, e = a.float(), e.float()
        close = torch.isclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
        count += int(close.sum())
        finite = torch.isfinite(a) & torch.isfinite(e)
        err = ~close
        bad += int((err & ~finite).sum())
        failing = err & finite
        if failing.any():
            aa, ee = a[failing], e[failing]
            scale = torch.maximum(aa.abs(), ee.abs()).clamp_min((2**-14) / 0.005)
            max_rel = max(max_rel, float(((aa - ee).abs() / (scale + 1e-9)).max()))
    fulfill = count / total * 100.0
    return bad == 0 and fulfill >= 99.5 and max_rel < 10.0, f"fulfill={fulfill:.6f}% max_rel={max_rel:.6g} bad={bad}"


def _groups_and_window(cfg, used):
    r = cfg["r"]
    return sum(n // r for n in used), cfg["c"] * r


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("COMPRESSOR_BWD_BENCH_BACKEND", "msprof_detail"),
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


# ---------------------------------------------------------------------------
# 3. 静态校验
# ---------------------------------------------------------------------------

def test_case_configs_satisfy_kernel_constraints():
    assert BWD_CASES
    for cfg in BWD_CASES:
        validate_case_cfg(cfg)


def test_reference_matches_autograd():
    """CPU: backward_math 与 autograd (compress_forward 可微) 一致 (上游自检)."""
    torch.manual_seed(0)
    hidden = 16
    cases = [
        dict(batch=2, seq=16, head_dim=8, r=4, c=1),
        dict(batch=1, seq=16, head_dim=8, r=4, c=2, start_pos=[1]),
        dict(batch=2, seq=16, head_dim=4, r=4, c=2, seqused=[8, 16], start_pos=[2, 0]),
    ]
    for case in cases:
        batch, seq = case["batch"], case["seq"]
        D, c = case["head_dim"], case["c"]
        x = torch.randn(batch, seq, hidden)
        wkv = torch.randn(c * D, hidden) / hidden**0.5
        wgate = torch.randn(c * D, hidden) / hidden**0.5
        ape = torch.randn(case["r"], c * D) * 0.1
        xg = x.detach().requires_grad_(True)
        wkvg = wkv.detach().requires_grad_(True)
        wgateg = wgate.detach().requires_grad_(True)
        apeg = ape.detach().requires_grad_(True)
        cmp_, sm, kv = compress_forward(xg, wkvg, wgateg, apeg, case["r"], c,
                                        case.get("seqused"), case.get("start_pos"))
        grad = torch.randn_like(cmp_)
        (cmp_ * grad).sum().backward()
        d_x, d_wkv, d_wgate, d_ape, _, _ = backward_math(
            x, wkv, wgate, grad, sm.detach(), kv.detach(), case["r"], c,
            case.get("seqused"), case.get("start_pos"))
        torch.testing.assert_close(d_x.view_as(x), xg.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(d_wkv, wkvg.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(d_wgate, wgateg.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(d_ape, apeg.grad, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. NPU 精度: 四路梯度 vs backward_rounded 参考
# ---------------------------------------------------------------------------

CORRECTNESS_CASES = [c for c in BWD_CASES if not c.get("perf")]


@pytest.mark.parametrize("cfg", CORRECTNESS_CASES, ids=[_case_id(c) for c in CORRECTNESS_CASES])
def test_compressor_bwd_correctness(cfg, npu_device):
    if cfg.get("large") and not _IS_LARGE:
        pytest.skip("设置 COMPRESSOR_BWD_LARGE=1 启用大 T 精度用例 (CPU golden 较慢)")
    validate_case_cfg(cfg)
    dtype = cfg.get("dtype", torch.bfloat16)
    lengths = cfg.get("lengths")
    used = (cfg["seqused"] if cfg.get("seqused") is not None
            else (lengths if lengths is not None else [cfg["seq"]] * cfg["batch"]))
    x, wkv, wgate, ape = _make_cpu_base(cfg, cfg.get("seed", 0))
    meta = _metadata(cfg, used)
    groups, window = _groups_and_window(cfg, used)

    if cfg.get("expect_zero") and groups == 0:
        cmp_t = torch.empty((0, cfg["head_dim"]), dtype=dtype)
        sm = torch.empty((0, window, cfg["head_dim"]), dtype=torch.float32)
        kv = torch.empty_like(sm)
        expected = (torch.zeros_like(x), torch.zeros_like(wkv), torch.zeros_like(wgate),
                    torch.zeros_like(ape))
    else:
        _, sm, kv = compress_forward(x, wkv, wgate, ape, cfg["r"], cfg["c"], **meta)
        groups = sm.shape[0]
        cmp_t = torch.randn(groups, cfg["head_dim"],
                            dtype=cfg.get("d_cmp_dtype", dtype))
        expected = backward_rounded(x, wkv, wgate, cmp_t, sm, kv, cfg["r"], cfg["c"], **meta)

    dev_meta = {k: (torch.as_tensor(v, dtype=torch.int32).npu() if k != "out_cu_seqlens"
                    and not torch.is_tensor(v) else (v.npu() if torch.is_tensor(v) else v))
                for k, v in meta.items()}
    options = dict(cmp_ratio=cfg["r"], coff=cfg["c"], cube_blocks=cfg.get("cube_blocks"))
    actual = compressor_bwd(x.npu(), wkv.npu(), wgate.npu(), cmp_t.npu(), sm.npu(), kv.npu(),
                            **options, **dev_meta)
    torch.npu.synchronize()
    replay = compressor_bwd(x.npu(), wkv.npu(), wgate.npu(), cmp_t.npu(), sm.npu(), kv.npu(),
                            **options, **dev_meta)

    tag = _case_id(cfg)
    failures = []
    for name, got, ref, again in zip(_OUTPUTS, actual, expected, replay):
        ok, report = _check_output(got.cpu(), ref)
        print(f"[correctness] {tag} {name}: {report} {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{name}: {report}")
        if not torch.equal(got.cpu(), again.cpu()):
            failures.append(f"{name}: 重放结果不一致")

    # 完整活动窗口之外的 token 梯度必须为精确零
    rows = actual[0].reshape(-1, cfg["hidden"])
    offset = 0
    seg_lengths = lengths if lengths is not None else [cfg["seq"]] * cfg["batch"]
    for seg, (length, n_used) in enumerate(zip(seg_lengths, used, strict=True)):
        covered = n_used // cfg["r"] * cfg["r"]
        if torch.count_nonzero(rows[offset + covered: offset + length]):
            failures.append(f"d_x: 段 {seg} 窗格外存在非零梯度")
        offset += length
    assert not failures, "\n".join(failures)
    del actual, replay
    torch.npu.empty_cache()


def test_compressor_bwd_fp32_dcmp_keeps_ape_gradient(npu_device):
    """FP32 d_cmp 直通: 1+2^-9 (BF16 会舍入到 1) 必须在 d_ape 中保留."""
    r, D, c = 4, 128, 2
    x = torch.zeros(1, r, 256, dtype=torch.bfloat16)
    x[0, 0, 0], x[0, 1, 0] = 4, -4
    wkv = torch.zeros(c * D, x.shape[-1], dtype=x.dtype)
    wkv[:, 0] = 1
    wgate = torch.zeros_like(wkv)
    ape = torch.zeros(r, c * D)
    cmp_, sm, kv = compress_forward(x, wkv, wgate, ape, cmp_ratio=r, coff=c)
    dc = 1 + 2**-9
    d_cmp = torch.full_like(cmp_, dc)
    _, _, _, d_ape = compressor_bwd(*[t.npu() for t in (x, wkv, wgate, d_cmp, sm, kv)],
                                    cmp_ratio=r, coff=c)
    expected = torch.zeros_like(ape)
    expected[0, D:], expected[1, D:] = dc, -dc
    torch.testing.assert_close(d_ape.cpu(), expected, rtol=0, atol=0)
    print("[correctness] cb-fp32-dcmp-ape: FP32 d_cmp 精度保留 PASS")


def test_compressor_bwd_rejects_invalid(npu_device):
    """非法契约必须被拒绝: out_cu 前缀不一致 / compress_dim 非 256 倍数 / r 越界."""
    x = torch.randn(5, 256, dtype=torch.bfloat16).npu()
    wkv = torch.randn(256, 256, dtype=x.dtype).npu()
    wgate = torch.randn_like(wkv)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32).npu()
    bad_out_cu = torch.tensor([0, 1, 0], dtype=torch.int32).npu()
    empty = torch.empty((0, 8, 128), dtype=torch.float32).npu()
    with pytest.raises(ValueError, match="complete active windows"):
        compressor_bwd(x, wkv, wgate, torch.empty((0, 128), dtype=torch.float32).npu(),
                       empty, empty.clone(), cmp_ratio=4, coff=2,
                       cu_seqlens=cu, out_cu_seqlens=bad_out_cu)
    x3 = torch.empty((1, 4, 256), dtype=torch.bfloat16).npu()
    weight128 = torch.empty((128, 256), dtype=torch.bfloat16).npu()
    with pytest.raises(ValueError, match="divisible by 256"):
        compressor_bwd(x3, weight128, weight128,
                       torch.empty((1, 128), dtype=torch.float32).npu(),
                       torch.empty((1, 4, 128), dtype=torch.float32).npu(),
                       torch.empty((1, 4, 128), dtype=torch.float32).npu(),
                       cmp_ratio=4)
    with pytest.raises(ValueError, match="cmp_ratio"):
        compressor_bwd(x, wkv, wgate, empty, empty.clone(), empty.clone(), cmp_ratio=129, coff=2)


# ---------------------------------------------------------------------------
# 5. 性能
# ---------------------------------------------------------------------------

PERF_CASES = [c for c in BWD_CASES if c.get("perf")]


@pytest.mark.parametrize("cfg", PERF_CASES, ids=[_case_id(c) for c in PERF_CASES])
def test_compressor_bwd_perf(cfg, npu_device):
    validate_case_cfg(cfg)
    dtype = cfg.get("dtype", torch.bfloat16)
    if cfg.get("large") and not _IS_LARGE:
        pytest.skip("设置 COMPRESSOR_BWD_LARGE=1 启用 T>=32768 性能用例")
    lengths = cfg.get("lengths")
    seg = lengths if lengths is not None else [cfg["seq"]] * cfg["batch"]
    T, N = sum(seg), len(seg)
    r, c, D, H = cfg["r"], cfg["c"], cfg["head_dim"], cfg["hidden"]
    M = sum(n // r for n in seg)
    window = c * r
    tag = _case_id(cfg)

    torch.manual_seed(cfg.get("seed", 20260808))
    shape = (cfg["batch"], cfg["seq"], H) if lengths is None else (T, H)
    x = torch.randn(shape, dtype=dtype, device=npu_device)
    wkv = (torch.randn(c * D, H, device=npu_device) * H**-0.5).to(dtype)
    wgate = (torch.randn(c * D, H, device=npu_device) * H**-0.5).to(dtype)
    d_cmp = torch.randn(M, D, dtype=torch.float32, device=npu_device)
    sm = torch.randn(M, window, D, device=npu_device).softmax(dim=1)
    kv = torch.randn(M, window, D, device=npu_device)
    meta = {}
    if lengths is not None:
        import itertools

        meta["cu_seqlens"] = torch.tensor(list(itertools.accumulate(seg, initial=0)),
                                          dtype=torch.int32, device=npu_device)
        if cfg.get("compact"):
            meta["out_cu_seqlens"] = torch.tensor(
                list(itertools.accumulate((n // r for n in seg), initial=0)),
                dtype=torch.int32, device=npu_device)

    fn = lambda: compressor_bwd(x, wkv, wgate, d_cmp, sm, kv, cmp_ratio=r, coff=c, **meta)
    outs = fn()
    torch.npu.synchronize()
    assert outs[0].shape == x.shape and outs[3].shape == (r, c * D)

    us = _rounds_us(fn)
    flops = 8.0 * T * H * (c * D)
    nbytes = (2 * T * H * 2 * 2 + M * D * 4 + 2 * M * window * D * 4
              + 4 * (c * D) * H * 2 + r * (c * D) * 4)
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] compressor_bwd_{tag} H={H} D={D} r={r} c={c} T={T} N={N} M={M}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s | "
          f"{flops / (us * 1e-6) / 1e12:.1f} TFLOPS{suffix}")
    del x, wkv, wgate, d_cmp, sm, kv, outs
    torch.npu.empty_cache()
    assert us > 0
