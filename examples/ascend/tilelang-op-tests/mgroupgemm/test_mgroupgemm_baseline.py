# -*- coding: utf-8 -*-
"""M-GroupGemm 性能基准: tilelang deepgemm vs ops-transformer gmm/grouped_matmul.

对标算子 (需求指定, cann/ops-transformer gmm/grouped_matmul @6a038b4):
    aclnnGroupedMatmulV5 —— M 轴分组 (groupType=0), 采用文档场景表第 2 行:
    x 单 Tensor [M_total, K] + weight 单 3D Tensor (g, N, K) +
    groupList = 各组 M 的累积和 (groupListType=0, INT64) + splitItem=3 单 Tensor
    输出 y [M_total, N]; 非量化 BF16→BF16 (950PR/DT 支持)。
    torch 侧入口按优先级探测: torch_npu.npu_grouped_matmul →
    torch.ops.npu.npu_grouped_matmul → torch.ops.cann_ops_transformer.grouped_matmul(_v5)
    → 命名空间 grouped/matmul/gemm/mc2 全量 schema dump。

数值口径: native y 是**密集**分组 (ΣM_g 行, 无 256 对齐间隙), tilelang D 是
    psum 对齐布局; 两侧同数据按组切片对比 ([dense_off, +M_g) vs [start_g, end_g))。
    本 perf 用例的 ends 全为 256 的倍数 → dense 与 aligned 重合, 但切片逻辑仍按
    通用方式实现。判据: 3e-2/99.5% fulfill (bf16 双侧舍入) + max_abs 打印。

用法:
    pytest mgroupgemm/test_mgroupgemm_baseline.py -v -s
    MGEMM_OPS_BASELINE=0 pytest ...                       # 强制跳过
    MGEMM_OPS_OP=torch_npu.npu_grouped_matmul 等 pytest ...  # 直接指定入口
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
    import torch_npu
    from tilelang.profiler import do_bench
    from deepgemm import (m_grouped_bf16_gemm_nt_contiguous,
                          m_grouped_fp8_gemm_nt_contiguous)
    from test_mgroupgemm import PERF_CASES, _build_grouped
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

_BASELINE_CASES = PERF_CASES   # 与主测试 perf 表同集 (bf16×2 + fp8×2 + m1024 + large×1)
_SCAN_WORDS = ("grouped", "matmul", "mc2")


# ---------------------------------------------------------------------------
# 入口探测
# ---------------------------------------------------------------------------

def _schema_names(fn):
    """torch.ops packet 的真实参数名 (schema 是 ground truth, inspect.signature 不可靠)."""
    try:
        return [a.name for a in fn.default._schema.arguments]
    except Exception:
        try:
            return [a.name for a in fn._schema.arguments]
        except Exception:
            return None


def _probe():
    """返回 (source_name, callable, schema_arg_names|None) 或 None."""
    if os.environ.get("MGEMM_OPS_BASELINE", "1") == "0":
        return None
    forced = os.environ.get("MGEMM_OPS_OP")
    if forced:
        obj = torch
        for part in forced.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                print(f"[baseline-probe] 指定入口 {forced} 不存在")
                return None
        return forced, obj, _schema_names(obj)
    npu_ns = getattr(torch.ops, "npu", None)
    packet = getattr(npu_ns, "npu_grouped_matmul", None) if npu_ns else None
    if packet is not None:
        names = _schema_names(packet)
        print(f"[baseline-probe] 命中入口: torch.ops.npu.npu_grouped_matmul\n"
              f"  schema args: {names}")
        return "torch.ops.npu.npu_grouped_matmul", packet, names
    fn = getattr(torch_npu, "npu_grouped_matmul", None)
    if fn is not None:
        names = _schema_names(fn)
        print(f"[baseline-probe] 命中入口: torch_npu.npu_grouped_matmul (schema args: {names})")
        return "torch_npu.npu_grouped_matmul", fn, names
    for name in ("grouped_matmul", "grouped_matmul_v5"):
        tns = getattr(torch.ops, "cann_ops_transformer", None)
        obj = getattr(tns, name, None) if tns else None
        if obj is not None:
            names = _schema_names(obj)
            print(f"[baseline-probe] 命中入口: torch.ops.cann_ops_transformer.{name}\n"
                  f"  schema: {obj.default._schema}")
            return f"torch.ops.cann_ops_transformer.{name}", obj, names
    tns = getattr(torch.ops, "cann_ops_transformer", None)
    members = [n for n in dir(tns) if any(w in n.lower() for w in _SCAN_WORDS)] if tns else []
    print(f"[baseline-probe] 未命中已知入口; grouped/matmul/mc2 成员 = {members}")
    return None


# ---------------------------------------------------------------------------
# native 调用适配 (torch.ops schema 为 ground truth; 无 schema 时盲试常见签名族)
# ---------------------------------------------------------------------------

def _make_calls(fn, x2d, x_groups, w3d, w_groups, gl_cumsum, gl_counts, names,
                fp8=False, sfb_groups=None, sfb_3d=None):
    """按 schema 真实参数名生成调用队列; fp8 场景追加 scale 形态变体."""
    out = []
    if not names:
        return out

    def bind(desc, kw):
        spec = {k: v for k, v in kw.items() if k in names}
        if "x" in spec and "weight" in spec:
            out.append((lambda fn=fn, spec=spec: fn(**spec), desc))

    base = dict(bias=None, group_type=0, act_type=0, output_dtype=torch.bfloat16)
    if fp8:
        # 静态量化(T-C/per-channel): scale 与 weight 同长度, FLOAT32; 另试 per-tensor
        bind("fp8-3Dw+pc-scale", {**base, "x": [x2d], "weight": [w3d],
                                  "scale": sfb_3d, "group_list": gl_cumsum,
                                  "group_list_type": 0, "split_item": 3})
        bind("fp8-3Dw+pt-scale", {**base, "x": [x2d], "weight": [w3d],
                                  "scale": [torch.ones(1, 1, dtype=torch.float32,
                                                       device=x2d.device)],
                                  "group_list": gl_cumsum,
                                  "group_list_type": 0, "split_item": 3})
        bind("fp8-multiw+pc", {**base, "x": x_groups, "weight": w_groups,
                               "scale": sfb_groups, "group_list": gl_cumsum,
                               "group_list_type": 0, "split_item": 3})
        return out
    bind("3Dw+split3+odt", {**base, "x": [x2d], "weight": [w3d],
                            "group_list": gl_cumsum, "group_list_type": 0, "split_item": 3})
    bind("3Dw+split2+odt", {**base, "x": [x2d], "weight": [w3d],
                            "group_list": gl_cumsum, "group_list_type": 0, "split_item": 2})
    bind("3Dw+counts+split3", {**base, "x": [x2d], "weight": [w3d],
                               "group_list": gl_counts, "group_list_type": 1, "split_item": 3})
    bind("3Dw+default-split", {**base, "x": [x2d], "weight": [w3d],
                               "group_list": gl_cumsum, "group_list_type": 0})
    bind("multiw+split3", {**base, "x": x_groups, "weight": w_groups,
                           "group_list": gl_cumsum, "group_list_type": 0, "split_item": 3})
    bind("multiw+default", {**base, "x": x_groups, "weight": w_groups,
                            "group_list": gl_cumsum, "group_list_type": 0})
    bind("multiw+counts", {**base, "x": x_groups, "weight": w_groups,
                           "group_list": gl_counts, "group_list_type": 1, "split_item": 3})
    return out
    for desc, spec, kind in attempts:
        try:
            if kind == "kw":
                if not ok(**spec):
                    continue

                def call(fn=fn, spec=spec):
                    return fn(**spec)
            else:
                n = 5 if spec == "pos5" else 6
                args = ([x2d], [w3d], None, gl_cumsum, 0)[:n]
                if n == 6:
                    args = args + (torch.bfloat16,)

                def call(fn=fn, args=args):
                    return fn(*args)
            return call, desc
        except Exception:
            continue
    return None, None


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


@pytest.fixture(scope="module")
def native_entry():
    return _probe()


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("MGEMM_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=10, _n_repeat=50)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _as_matrix(out, m_total, N):
    """归一化输出: 单张量 / 单元素 tuple / 多张量按序拼接 → [m_total, N]."""
    if torch.is_tensor(out):
        return out.reshape(-1, N) if out.numel() == m_total * N else None
    if isinstance(out, (list, tuple)):
        ts = [t for t in out if torch.is_tensor(t)]
        if len(ts) == 1:
            return _as_matrix(ts[0], m_total, N)
        if ts and all(t.shape[-1] == N for t in ts) and sum(t.shape[0] for t in ts) == m_total:
            return torch.cat([t.reshape(-1, N) for t in ts], 0)
    return None


@pytest.mark.parametrize("cfg", _BASELINE_CASES,
                         ids=[f"mgbl_{c['label']}" for c in _BASELINE_CASES])
def test_mgroupgemm_perf_vs_grouped_matmul(cfg, npu_device, native_entry):
    """tilelang m_grouped_bf16_gemm_nt vs aclnnGroupedMatmulV5 (M 轴分组同数据)."""
    tag = f"mgbl_{cfg['label']}"
    if cfg.get("large") and os.environ.get("MGEMM_LARGE") != "1":
        pytest.skip("设置 MGEMM_LARGE=1 启用 m64k 大点对标")
    fp8 = bool(cfg.get("fp8", False))
    built = _build_grouped(cfg, fp8=fp8)
    m_alloc, N, K = built["m_alloc"], built["N"], built["K"]
    bounds = built["bounds"]
    mgs = [e - s for s, e in bounds]
    m_total = sum(mgs)

    a = built["a"].to(npu_device)          # tilelang: aligned 打包 [m_alloc, K]
    b3 = built["b"].to(npu_device)         # [G, N, K]
    layout = built["layout"].to(npu_device)
    d_tl = torch.empty((m_alloc, N), dtype=torch.bfloat16, device=npu_device)
    if fp8:
        sfa = built["sfa"].to(npu_device)
        sfb = built["sfb"].to(npu_device)

        def tl_fn(sfa=sfa, sfb=sfb):
            return m_grouped_fp8_gemm_nt_contiguous((a, sfa), (b3, sfb), d_tl, layout)
    else:
        def tl_fn():
            return m_grouped_bf16_gemm_nt_contiguous(a, b3, d_tl, layout)
    tl_fn()
    torch.npu.synchronize()

    if native_entry is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] mgroupgemm_{tag}: {us:.3f} us (native 入口未命中, 仅 TL)")
        pytest.skip("npu_grouped_matmul / grouped_matmul 入口不可用 (见 [baseline-probe])")
    source, fn, schema_args = native_entry

    # native 输入: 密集打包 (从同一 tilelang A 按有效行拼接)
    a_cpu = built["a"]
    x_dense = torch.cat([a_cpu[s:e] for s, e in bounds if e > s]).contiguous().to(npu_device)

    call, desc, y = None, None, None
    errors = []
    import itertools

    gl_cumsum = torch.tensor(list(itertools.accumulate(mgs)),
                             dtype=torch.int64, device=npu_device)
    gl_counts = torch.tensor(mgs, dtype=torch.int64, device=npu_device)
    x_groups = [x_dense[o:o + mg].contiguous() for o, mg in
                zip(itertools.accumulate([0] + mgs), mgs)]
    if fp8:  # native 静态量化 scale: 单位 per-channel / per-tensor 两种形态
        sfb_groups = [torch.ones(N, dtype=torch.float32, device=npu_device)
                      for _ in mgs]
        sfb_3d = [torch.ones(len(mgs), N, dtype=torch.float32, device=npu_device)]
    else:
        sfb_groups = sfb_3d = None

    for vdesc, w3v, w_groups in (
        ("w3(g,N,K)", b3, [b3[g] for g in range(len(mgs))]),
        ("w3(g,K,N)", b3.transpose(1, 2).contiguous(),
         [b3[g].transpose(0, 1).contiguous() for g in range(len(mgs))]),
    ):
        for cand, kdesc in _make_calls(fn, x_dense, x_groups, w3v, w_groups,
                                       gl_cumsum, gl_counts, schema_args,
                                       fp8=fp8, sfb_groups=sfb_groups, sfb_3d=sfb_3d):
            try:
                out = cand()
                torch.npu.synchronize()
            except Exception as exc:
                errors.append(f"{vdesc}[{kdesc}]: {str(exc)[:400]}")
                continue
            got = _as_matrix(out, m_total, N)
            if got is None:
                shapes = (type(out).__name__ if not torch.is_tensor(out)
                          else tuple(out.shape))
                errors.append(f"{vdesc}[{kdesc}]: 输出无法归一为 ({m_total},{N}): {shapes}")
                continue
            call, y, desc = cand, got, f"{vdesc} [{kdesc}]"
            break
        if call is not None:
            break

    if call is None or y is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] mgroupgemm_{tag}: {us:.3f} us "
              f"(native 变体全失败: {' | '.join(errors[:3]) or '签名不可适配'})")
        pytest.skip(f"{source} 调用适配失败")

    # 分片对照: native 密集 vs tilelang psum 对齐
    problems = []
    doff = 0
    for (s, e) in bounds:
        mg = e - s
        if mg <= 0:
            continue
        seg_n = y[doff:doff + mg].float().cpu()
        seg_t = d_tl[s:e].float().cpu()
        close = torch.isclose(seg_n, seg_t, rtol=3e-2, atol=3e-2)
        frac = float(close.float().mean())
        if frac < 0.995:
            problems.append(f"group[{s},{e}) fulfill={frac:.4f} "
                            f"max_abs={(seg_n - seg_t).abs().max():.4g}")
        doff += mg
    total_note = "OK" if not problems else "; ".join(problems[:3])
    print(f"[baseline] {tag} {source} [{desc}]: 分组对照 {'PASS' if not problems else total_note}")
    if problems:
        pytest.fail(f"native grouped_matmul vs tilelang 不一致:\n" + "\n".join(problems))

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for i in range(rounds):
        if i % 2 == 0:
            tl_us, ops_us = _bench_us(tl_fn), _bench_us(call)
        else:
            ops_us, tl_us = _bench_us(call), _bench_us(tl_fn)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {i + 1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us")
    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops-transformer faster"
    flops = 2.0 * m_total * N * K
    print(f"[perf][tilelang] mgroupgemm_{tag}: {tl:.3f} us | "
          f"{flops / (tl * 1e-6) / 1e12:.1f} TFLOPS")
    print(f"[perf][ops-transformer] mgroupgemm_{tag}: {ops:.3f} us | "
          f"{flops / (ops * 1e-6) / 1e12:.1f} TFLOPS ({source})")
    print(f"[perf][compare] mgroupgemm_{tag}: ops/tilelang = {ratio:.2f}x ({verdict})")
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang mgroupgemm 未优于 ops-transformer: {ratio:.2f}x"
