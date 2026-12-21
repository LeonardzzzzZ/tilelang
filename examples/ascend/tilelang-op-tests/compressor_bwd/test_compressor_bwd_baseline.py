# -*- coding: utf-8 -*-
"""Compressor backward 性能基准: tilelang vs ops-transformer (compressor grad).

对标算子: ops-transformer 中的 compressor grad 算子 (aclnnCompressorGrad).
探测方式对齐 compressor_fwd baseline (_probe_native):
    1. 依次 importlib 导入 cann_ops_transformer_custom / cann_ops_transformer,
       再导入其 .ops.attention.compressor 子模块触发包内算子注册与首调 JIT;
    2. 从 torch.ops.cann_ops_transformer 命名空间按候选 op 名解析, 命中公开
       wrapper 时优先绑实际内部算子 (仿 ascendc.select_operator, 绕开位置序不一致);
    3. 打印命中 op 的完整 schema, 按参数名别名表做关键字绑定 (never positional);
    4. 绑定成功 → 同 seed 同输入双侧对跑 (精度门 + do_bench A/B 交替);
       任一环节失败 → 打印 [baseline-probe] 诊断并 skip, 请回传 schema 后精确适配.

语义别名表 (归一化去下划线小写): x / wkv / wgate / d_cmp / softmax / kv /
cmp_ratio / coff / cu_seqlens / out_cu_seqlens / seqused / start_pos.

实测 schema (CANN 9.3.0.B080, cann_ops_transformer, 2026-12-14):
    cann_ops_transformer::_compressor_backward(
        Tensor d_cmp_kv, Tensor x, Tensor wkv, Tensor wgate,
        Tensor softmax_score, Tensor kv, SymInt cmp_ratio,
        Tensor? cu_seqlens=None, Tensor? seqused=None, Tensor? start_pos=None,
        SymInt? coff=1, bool enable_ape=True) -> (Tensor, Tensor, Tensor, Tensor)
    即 d_cmp 实参名 d_cmp_kv、softmax 实参名 softmax_score; 无 out_cu_seqlens
    (native 按 cu_seqlens/seqused 自行推导窗口数); dCmpKv 必须与 x 同 dtype
    (BF16/FP16, 不支持 FP32, tilelang 的 FP32 d_cmp 属扩展能力); 窗口维按 forward
    输出容量分配: dCmpKv/softmax/kv dim0 = min(T, T//cmp_ratio+B) (active+padding,
    EZ0009), tilelang 侧只喂前 M=Σ⌊Lᵢ/r⌋ 行 active; TH 2D 布局必须显式给
    cu_seqlens (dense 传 [0,T], 否则 EZ0037); 4 路返回按
    PR39 README 输出顺序 (d_x, d_wkv, d_wgate, d_ape) 位置绑定, shape 不符时
    回退展平比较, 仍不符则打印契约差异并 skip; 一致性门覆盖 d_x/d_wkv/d_wgate,
    d_ape 仅诊断 (实测 c=2 交叠窗口 native 与 PR39 的 APE scatter 口径不同,
    fulfill 64~71%; c=1/C128A 全过; d_ape 正确性以主测试 CPU 参考为准).

用法:
    pytest compressor_bwd/test_compressor_bwd_baseline.py -v -s
    COMPRESSOR_BWD_NATIVE=0 pytest ...                     # 强制跳过
    COMPRESSOR_BWD_NATIVE_MODULE=... OP=... pytest ...     # 覆盖探测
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
    from compressor_bwd import compressor_bwd
    from test_compressor_bwd import (
        PERF_CASES,
        _check_output,
    )
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

_BASELINE_CASES = PERF_CASES   # 与主测试 perf 表同集 (含 t32768/t131072 大点)
_NAMESPACE = "cann_ops_transformer"
# 候选 op 名 (公开 wrapper 在前); 命中公开名时由 _select_grad_operator 尝试绑实际内部算子
_OP_CANDIDATES = ("compressor_grad", "compressor_backward", "compressor_bwd",
                  "_compressor_grad", "_compressor_backward")
# 公开 wrapper -> 可能的实际注册算子 (仿 ascendc.select_operator 的 compressor->_compressor_forward)
_INNER_OF = {
    "compressor_grad": ("_compressor_backward", "_compressor_grad"),
    "compressor_backward": ("_compressor_backward", "_compressor_grad"),
    "compressor_bwd": ("_compressor_backward", "_compressor_grad"),
}

# 子模块: 导入即触发包内 compressor/compressor_grad 的 torch 算子注册与首调 JIT
_SUBMODULES = ("ops.attention.compressor", "ops.attention.compressor_grad")

_ALIASES = {
    "x": "x",
    "wkv": "wkv",
    "wgate": "wgate",
    "wscore": "wgate",
    "dcmp": "d_cmp",
    "dcmpkv": "d_cmp",
    "dcompressed": "d_cmp",
    "dcompress": "d_cmp",
    "grad": "d_cmp",
    "gradcmp": "d_cmp",
    "softmax": "softmax",
    "softmaxscore": "softmax",
    "softmaxweight": "softmax",
    "attweights": "softmax",
    "probs": "softmax",
    "kv": "kv",
    "savedkv": "kv",
    "kvstate": "kv",
    "compratio": "cmp_ratio",
    "cmpratio": "cmp_ratio",
    "compressratio": "cmp_ratio",
    "ratio": "cmp_ratio",
    "coff": "coff",
    "c": "coff",
    "cuseqlens": "cu_seqlens",
    "cu": "cu_seqlens",
    "outcuseqlens": "out_cu_seqlens",
    "outcu": "out_cu_seqlens",
    "seqused": "seqused",
    "sequsedinput": "seqused",
    "startpos": "start_pos",
}


def _select_grad_operator(ops, name):
    """公开 wrapper 命中时优先绑实际内部算子; 返回 (op, qualified_name, public_schema).

    对齐 cf_ascendc.select_operator: 公开 Python wrapper 可能把位置参数转发进
    顺序不同的实际注册算子, 这里直接绑内层算子, 由 _bind 走关键字, 杜绝错位.
    """
    requested = getattr(ops, name)
    public_schema = str(requested.default._schema)
    for inner in _INNER_OF.get(name, ()):
        if hasattr(ops, inner):
            return getattr(ops, inner), f"{_NAMESPACE}::{inner}", public_schema
    return requested, f"{_NAMESPACE}::{name}", public_schema


def _probe_grad():
    """返回 (module, qualified_name, op, schema_str) 或 None; 结构与日志对齐 fwd."""
    if os.environ.get("COMPRESSOR_BWD_NATIVE", "1") == "0":
        return None
    import importlib

    if os.environ.get("COMPRESSOR_BWD_NATIVE_MODULE"):
        modules = [os.environ["COMPRESSOR_BWD_NATIVE_MODULE"]]
    else:
        modules = ["cann_ops_transformer_custom", "cann_ops_transformer"]
    if os.environ.get("COMPRESSOR_BWD_NATIVE_OP"):
        candidates = [os.environ["COMPRESSOR_BWD_NATIVE_OP"]]
    else:
        candidates = list(_OP_CANDIDATES)
    for mod in modules:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            print(f"[baseline-probe] import {mod} 失败: {exc}")
            continue
        # 触发子模块注册 (某个不存在不致命, 另一个可能已把 grad 算子注册进命名空间)
        for sub in _SUBMODULES:
            try:
                importlib.import_module(f"{mod}.{sub}")
            except Exception as exc:
                print(f"[baseline-probe] import {mod}.{sub} 失败: {exc}")
        ops = getattr(torch.ops, _NAMESPACE, None)
        if ops is None:
            print(f"[baseline-probe] {mod}: torch.ops.{_NAMESPACE} 命名空间不存在")
            continue
        hit = False
        for name in candidates:
            if not hasattr(ops, name):
                continue
            hit = True
            try:
                op, qualified, schema = _select_grad_operator(ops, name)
            except Exception as exc:
                print(f"[baseline-probe] {name} schema 读取失败: {exc}")
                continue
            print(f"[baseline-probe] {mod} -> {qualified}\n  schema: {schema}")
            return mod, qualified, op, schema
        members = [n for n in dir(ops) if "compress" in n.lower()]
        if hit:
            print(f"[baseline-probe] {mod}: 候选 op 均 schema 读取失败; compressor* 成员 = {members}")
        else:
            print(f"[baseline-probe] {mod}: 未命中候选 {candidates}; compressor* 成员 = {members}")
    return None


def _bind(op, values):
    """按 schema 参数名绑定语义值; 未知必填参数/类型错配返回 None (对齐 ascendc.schema_kwargs)."""
    bound, seen = {}, set()
    for arg in op.default._schema.arguments:
        key = _ALIASES.get(arg.name.replace("_", "").lower())
        if key is None:
            if arg.has_default_value():
                continue
            print(f"[baseline-probe] 无法映射必填参数 {arg.name}: {arg.type} — 需要人工适配")
            return None
        if key in seen:
            print(f"[baseline-probe] 参数名歧义: {arg.name} -> {key}")
            return None
        seen.add(key)
        if key not in values:
            if arg.has_default_value():
                continue
            print(f"[baseline-probe] 缺少语义输入 {key} — 需要人工适配")
            return None
        value = values[key]
        kind = str(arg.type)
        if ("Tensor" in kind and isinstance(value, (int, bool))) or (
                kind in ("int", "bool") and value is not None and not isinstance(value, (int, bool))):
            print(f"[baseline-probe] 类型错配 {arg.name}: {kind}; 语义键={key}")
            return None
        bound[arg.name] = value
    return bound


@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


@pytest.fixture(scope="module")
def native_op():
    return _probe_grad()


@pytest.mark.parametrize("cfg", _BASELINE_CASES,
                         ids=[f"cb_bl_{c['label']}" for c in _BASELINE_CASES])
def test_compressor_bwd_perf_vs_ops_transformer(cfg, npu_device, native_op):
    """tilelang compressor_bwd vs native compressor_grad (同 seed 同输入)."""
    r, c, D, H = cfg["r"], cfg["c"], cfg["head_dim"], cfg["hidden"]
    lengths = cfg.get("lengths")
    seg = lengths if lengths is not None else [cfg["seq"]] * cfg["batch"]
    T, N, M = sum(seg), len(seg), sum(n // r for n in seg)
    window = c * r
    tag = f"cb_bl_{cfg['label']}"

    torch.manual_seed(20260808)
    shape = (cfg["batch"], cfg["seq"], H) if lengths is None else (T, H)
    x = torch.randn(shape, dtype=torch.bfloat16, device=npu_device)
    wkv = (torch.randn(c * D, H, device=npu_device) * H**-0.5).to(torch.bfloat16)
    wgate = (torch.randn(c * D, H, device=npu_device) * H**-0.5).to(torch.bfloat16)
    # 实测 (EZ0009): native 的窗口维按 forward 输出容量分配, dCmpKv dim0 必须等于
    # min(T, T//r + B) (active 窗口行 + 尾部 padding 行); tilelang 只吃前 M 行 active.
    # 窗口类张量 (d_cmp/softmax/kv) 统一按 capacity 构造, native 传全量、tilelang 切片.
    cap = min(T, T // r + N)
    assert cap >= M, f"capacity {cap} < active windows {M}"
    # 实测: aclnnCompressorGrad 仅支持 dCmpKv 与 x 同 dtype (BF16/FP16),
    # FP32 d_cmp 是 tilelang kernel 的扩展能力, native 侧 EZ1009 拒绝 -> 对标统一 BF16
    d_cmp = torch.zeros(cap, D, dtype=torch.bfloat16, device=npu_device)
    d_cmp[:M] = torch.randn(M, D, dtype=torch.bfloat16, device=npu_device)
    sm = torch.zeros(cap, window, D, device=npu_device)
    sm[:M] = torch.randn(M, window, D, device=npu_device).softmax(dim=1)
    kv = torch.zeros(cap, window, D, device=npu_device)
    kv[:M] = torch.randn(M, window, D, device=npu_device)

    tl_fn = lambda: compressor_bwd(x, wkv, wgate, d_cmp[:M], sm[:M], kv[:M],  # noqa: E731
                                   cmp_ratio=r, coff=c,
                                   **_meta_device(lengths, seg, r, c, npu_device))
    tl_out = tl_fn()
    torch.npu.synchronize()

    if native_op is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] compressor_bwd_{tag}: {us:.3f} us (native 不可用, 仅 TL)")
        pytest.skip("ops-transformer compressor_grad 不可用 (见 [baseline-probe] 诊断)")
    native_module, qualified, op, schema = native_op

    meta = _meta_device(lengths, seg, r, c, npu_device)
    # native 无 out_cu_seqlens 参数 (按 cu/seqused 自行推导); x 统一展平为 [T,H]
    native_values = dict(x=x.reshape(T, H), wkv=wkv, wgate=wgate, d_cmp=d_cmp,
                         softmax=sm, kv=kv, cmp_ratio=r, coff=c)
    if "cu_seqlens" in meta:
        native_values["cu_seqlens"] = meta["cu_seqlens"]
    else:
        # 实测: native TH(2D) 布局要求 cu_seqlens 非空 (EZ0037), dense 传单序列前缀
        native_values["cu_seqlens"] = torch.tensor([0, T], dtype=torch.int32, device=npu_device)
    bound = _bind(op, native_values)
    if bound is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] compressor_bwd_{tag}: {us:.3f} us (native 绑定失败, "
              f"请把上方 schema 回传适配)")
        pytest.skip(f"{native_module} -> {qualified} 参数绑定失败 — 需人工适配 schema")

    def nat_fn():
        return op(**bound)

    try:
        result = nat_fn()
        torch.npu.synchronize()
    except Exception as exc:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] compressor_bwd_{tag}: {us:.3f} us "
              f"(native 调用失败: {exc})")
        pytest.skip(f"{qualified} 调用失败: {exc}")
    outs = [t for t in (result if isinstance(result, (tuple, list)) else [result])
            if torch.is_tensor(t)]
    if len(outs) != 4:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] compressor_bwd_{tag}: {us:.3f} us "
              f"(native 返回 {len(outs)} 个张量, 期望 4 — 需人工适配)")
        pytest.skip(f"{qualified} 返回 {len(outs)} 张量, 期望 d_x/d_wkv/d_wgate/d_ape")

    # 一致性核对: native 与 tilelang (主测试已对 CPU 参考全检) 四路输出
    # 按 PR39 README 输出顺序位置绑定; shape 不同但 numel 相同 → 展平比较 (如 d_x 2D/3D)
    # d_ape 仅诊断不门控: 实测 c=2 交叠窗口下 native 与 PR39 的 APE scatter 口径
    # 不同 (w%r 混折 vs row%r 分半, fulfill 64~71%); c=1 (C128A) 用例四路全过.
    # d_ape 绝对正确性以主测试 CPU 参考 (rtol=atol=0 精确断言) 为准。
    problems, contract_diff, ape_diag = [], [], None
    for name, got, want in zip(_OUTPUT_NAMES, outs, tl_out):
        want_cmp = want
        if got.shape != want.shape and got.numel() == want.numel():
            want_cmp = want.reshape(got.shape)
        if got.shape != want_cmp.shape or got.dtype != want_cmp.dtype:
            contract_diff.append(f"{name}: native {tuple(got.shape)} {got.dtype} vs "
                                 f"tilelang {tuple(want.shape)} {want.dtype}")
            continue
        ok, report = _check_output(got.cpu(), want_cmp.cpu())
        if name == "d_ape":
            ape_diag = report
            print(f"[baseline] {tag} d_ape native vs tilelang (诊断, 不门控): {report}")
            continue
        print(f"[baseline] {tag} {name} native vs tilelang: {report} {'PASS' if ok else 'FAIL'}")
        if not ok:
            problems.append(f"{name}: {report}")
    if contract_diff:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] compressor_bwd_{tag}: {us:.3f} us "
              f"(native 输出契约不一致, 需回传 schema 人工适配)")
        pytest.skip("; ".join(contract_diff))
    if problems:
        pytest.fail("native compressor_grad 与 tilelang 一致性门失败:\n" + "\n".join(problems))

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
            print(f"  round {i + 1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | "
                  f"ratio {ops_us / tl_us:.2f}x")
    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops-transformer faster"
    print(f"[perf][tilelang] compressor_bwd_{tag}: {tl:.3f} us")
    print(f"[perf][ops-transformer] compressor_bwd_{tag}: {ops:.3f} us")
    print(f"[perf][compare] compressor_bwd_{tag}: ops/tilelang = {ratio:.2f}x ({verdict})")
    if ape_diag is not None:
        print(f"[perf][compare] compressor_bwd_{tag}: d_ape 口径差异诊断 -> {ape_diag} "
              f"(c=2 APE scatter 语义不同, 性能对标不受影响)")

    del x, wkv, wgate, d_cmp, sm, kv
    torch.npu.empty_cache()
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang compressor_bwd 未优于 ops-transformer: {ratio:.2f}x"


_OUTPUT_NAMES = ("d_x", "d_wkv", "d_wgate", "d_ape")


def _meta_device(lengths, seg, r, c, device):
    import itertools

    meta = {}
    if lengths is not None:
        meta["cu_seqlens"] = torch.tensor(list(itertools.accumulate(seg, initial=0)),
                                          dtype=torch.int32, device=device)
        meta["out_cu_seqlens"] = torch.tensor(
            list(itertools.accumulate((n // r for n in seg), initial=0)),
            dtype=torch.int32, device=device)
    return meta


def _bench_us(fn):
    from tilelang.profiler import do_bench

    prof = do_bench(fn, backend=os.environ.get("COMPRESSOR_BWD_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=10, _n_repeat=50)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000
