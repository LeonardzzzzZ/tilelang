# -*- coding: utf-8 -*-
"""M-GroupGemm 性能基准: tilelang vs ops-transformer 分组矩阵乘算子.

注意: 需求单写的对标算子是 "ops-transformer 中的 compressor grad" —— 与 M 分组
GEMM 语义无关, 疑为上一算子条目的笔误。本脚本按 ops-transformer 的分组矩阵乘
家族做探测 (m_grouped_matmul / grouped_matmul / mc2 系列), 并全量 dump 命中
schema; 若确认对标目标另有其算子, 用 MGEMM_OPS_OP=<qualname> 直接指定即可。

探测流程 (同 compressor_bwd/lightning_indexer_bwd 惯例):
    1. importlib 导入 cann_ops_transformer_custom / cann_ops_transformer;
    2. 扫描 torch.ops 相关命名空间中 *grouped*/*matmul*/*gemm*/*mc2* 成员,
       逐个打印 schema;
    3. 候选按别名表 (A/x, B/weight, offset_list/group_list, D/out) 关键字绑定,
       绑定 + 试调用 + 输出契约全过才进入 A/B 计时;
    4. 任一环节失败 → 打印诊断并 skip (tilelang 数字照常输出)。

用法:
    pytest mgroupgemm/test_mgroupgemm_baseline.py -v -s
    MGEMM_OPS_BASELINE=0 pytest ...                 # 强制跳过
    MGEMM_OPS_MODULE=... MGEMM_OPS_OP=... pytest ...  # 覆盖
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
    from tilelang.profiler import do_bench
    from deepgemm import m_grouped_bf16_gemm_nt_contiguous
    from test_mgroupgemm import PERF_CASES, _build_grouped
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

_BASELINE_CASES = [c for c in PERF_CASES if not c.get("large") and not c.get("fp8")]
_SCAN_WORDS = ("grouped", "matmul", "gemm", "mc2")
_KEYWORDS = ("m_grouped_matmul", "grouped_matmul", "m_grouped_gemm", "grouped_gemm")
_ALIASES = {
    "a": "A", "x": "A", "input": "A", "tensorx": "A", "activations": "A",
    "b": "B", "weight": "B", "queryweight": "B", "expertinputs": "B",
    "group_list": "grouped_layout", "offsetlist": "grouped_layout",
    "groupedlayout": "grouped_layout", "grouplist": "grouped_layout",
    "expert_ids": "grouped_layout", "counts": "grouped_layout",
}


def _probe():
    """返回 (module, [(qualified, op, schema)]) 或 None; 全量打印候选 schema."""
    if os.environ.get("MGEMM_OPS_BASELINE", "1") == "0":
        return None
    import importlib

    modules = ([os.environ["MGEMM_OPS_MODULE"]] if os.environ.get("MGEMM_OPS_MODULE")
               else ["cann_ops_transformer_custom", "cann_ops_transformer"])
    forced = os.environ.get("MGEMM_OPS_OP")
    for mod in modules:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            print(f"[baseline-probe] import {mod} 失败: {exc}")
            continue
        found = []
        for ns_name in ("cann_ops_transformer", "custom"):
            ns = getattr(torch.ops, ns_name, None)
            if ns is None:
                continue
            names = [n for n in dir(ns) if any(w in n.lower() for w in _SCAN_WORDS)]
            for name in names:
                if forced and name != forced:
                    continue
                op = getattr(ns, name)
                try:
                    schema = str(op.default._schema)
                except Exception as exc:
                    print(f"[baseline-probe] {ns_name}::{name} schema 失败: {exc}")
                    continue
                found.append((f"{ns_name}::{name}", op, schema))
        for qualified, _op, schema in found:
            print(f"[baseline-probe] {mod} 命中 {qualified}\n  schema: {schema}")
        if found:
            found.sort(key=lambda t: (0 if any(k in t[0] for k in _KEYWORDS) else 1,
                                      "metadata" in t[0], t[0]))
            return mod, found
        print(f"[baseline-probe] {mod}: 无 grouped/gemm/mc2 相关成员")
    return None


def _bind(op, values):
    bound, seen = {}, set()
    for arg in op.default._schema.arguments:
        key = _ALIASES.get(arg.name.replace("_", "").lower())
        if key is None:
            if arg.has_default_value():
                continue
            print(f"[baseline-probe] 无法映射必填参数 {arg.name}: {arg.type}")
            return None
        if key in seen:
            print(f"[baseline-probe] 参数歧义 {arg.name} -> {key}")
            return None
        seen.add(key)
        if key not in values:
            if arg.has_default_value():
                continue
            print(f"[baseline-probe] 缺少语义输入 {key}")
            return None
        bound[arg.name] = values[key]
    return bound


@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


@pytest.fixture(scope="module")
def native_candidates():
    return _probe()


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("MGEMM_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=10, _n_repeat=50)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


@pytest.mark.parametrize("cfg", _BASELINE_CASES,
                         ids=[f"mgbl_{c['label']}" for c in _BASELINE_CASES])
def test_mgroupgemm_perf_vs_ops_transformer(cfg, npu_device, native_candidates):
    """tilelang m_grouped_bf16_gemm_nt vs ops-transformer 分组 matmul (同权重同输入)."""
    tag = f"mgbl_{cfg['label']}"
    built = _build_grouped(cfg)
    m_alloc, N, K = built["m_alloc"], built["N"], built["K"]
    a = built["a"].to(npu_device)
    b = built["b"].to(npu_device)
    layout = built["layout"].to(npu_device)
    d_tl = torch.empty((m_alloc, N), dtype=torch.bfloat16, device=npu_device)
    tl_fn = lambda: m_grouped_bf16_gemm_nt_contiguous(a, b, d_tl, layout)  # noqa: E731
    tl_fn()
    torch.npu.synchronize()

    if native_candidates is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] mgroupgemm_{tag}: {us:.3f} us (native 不可用, 仅 TL)")
        pytest.skip("ops-transformer 分组 matmul 未命中 (见 [baseline-probe])")

    values = dict(A=a, B=b, grouped_layout=layout)
    winner = None
    notes = []
    for qualified, op, _schema in native_candidates:
        bound = _bind(op, values)
        if bound is None:
            notes.append(f"{qualified}: 绑定失败")
            continue

        def nat_fn(bound=bound, op=op):
            return op(**bound)

        try:
            out = nat_fn()
            torch.npu.synchronize()
        except Exception as exc:
            notes.append(f"{qualified}: 调用失败 {str(exc)[:120]}")
            continue
        d = out if torch.is_tensor(out) else (out[0] if isinstance(out, (tuple, list))
                                              and torch.is_tensor(out[0]) else None)
        if d is None or d.shape != d_tl.shape or d.dtype != d_tl.dtype:
            got = None if d is None else (tuple(d.shape), d.dtype)
            notes.append(f"{qualified}: 输出契约 {got} vs {tuple(d_tl.shape)},{d_tl.dtype}")
            continue
        close = torch.isclose(d.float().cpu(), d_tl.float().cpu(), rtol=3e-2, atol=3e-2)
        frac = float(close.float().mean())
        print(f"[baseline] {tag}: {qualified} fulfill={frac * 100:.4f}%")
        if frac < 0.99:
            notes.append(f"{qualified}: 数值不符 ({frac:.3f})")
            continue
        winner = (qualified, nat_fn, d)
        break

    if winner is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] mgroupgemm_{tag}: {us:.3f} us "
              f"(候选全不匹配: {' | '.join(notes[:4])})")
        pytest.skip("无匹配的 native 分组 matmul, 请确认对标算子名 (MGEMM_OPS_OP)")

    qualified, nat_fn, _d = winner
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for i in range(rounds):
        if i % 2 == 0:
            tl_us, ops_us = _bench_us(tl_fn), _bench_us(nat_fn)
        else:
            ops_us, tl_us = _bench_us(nat_fn), _bench_us(tl_fn)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {i + 1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us")
    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops-transformer faster"
    print(f"[perf][tilelang] mgroupgemm_{tag}: {tl:.3f} us")
    print(f"[perf][ops-transformer] mgroupgemm_{tag}: {ops:.3f} us ({qualified})")
    print(f"[perf][compare] mgroupgemm_{tag}: ops/tilelang = {ratio:.2f}x ({verdict})")
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang mgroupgemm 未优于 ops-transformer: {ratio:.2f}x"
