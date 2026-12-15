# -*- coding: utf-8 -*-
"""Lightning Indexer bwd 性能基准: tilelang vs ops-transformer (indexer grad).

对标算子: ops-transformer 中的 Lightning Indexer 反向算子 (接口未知, 探测式,
同 compressor_bwd/RMSNorm baseline 惯例):
    1. 依次 importlib 导入 cann_ops_transformer_custom / cann_ops_transformer,
       尝试常见子模块路径触发算子注册;
    2. 在 torch.ops.cann_ops_transformer 命名空间扫描 *indexer*/*lightning*/*grad*
       成员并全部打印 (含 schema), 命中候选则做别名关键字绑定;
    3. 绑定/调用成功 → 同 seed 同输入双侧对跑 (3e-2/99.5% 一致门 + do_bench A/B);
       否则打印诊断并 skip, 请回传诊断输出精确适配.

fwd 对标经验: 量化 Lightning Indexer 走的是 libopapi_transformer.so 的
aclnnQuantLightningIndexerV2 (native_acl.py ctypes 直绑, 见 lightning_indexer/).
bwd 若同样只有 C 符号无 torch 注册, 可先在服务器执行:
    nm -D $(python -c "import ctypes.util;print('libopapi_transformer.so')") \
      2>/dev/null || nm -D /usr/local/Ascend/*/lib/libopapi_transformer.so | grep -i indexer
把符号列表发我来做 ctypes 直绑适配.

用法:
    pytest lightning_indexer_bwd/test_lightning_indexer_bwd_baseline.py -v -s
    LIWD_OPS_BASELINE=0 pytest ...                     # 强制跳过
    LIWD_OPS_MODULE=... LIWD_OPS_OP=... pytest ...     # 覆盖探测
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
    from lib_kernel import STATIC_D, STATIC_H, STATIC_K, lightning_indexer_sparse_bwd
    from test_lightning_indexer_bwd import PERF_CASES, _make_inputs
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

_NAMESPACE = "cann_ops_transformer"
_BASELINE_CASES = [c for c in PERF_CASES if not c.get("large")]
_NATIVE_RTOL = float(os.environ.get("LIWD_OPS_RTOL", "3e-2"))
_NATIVE_ATOL = float(os.environ.get("LIWD_OPS_ATOL", "3e-2"))

_SUBMODULES = ("ops.attention.lightning_indexer", "ops.indexer.lightning_indexer",
               "ops.attention.lightning_indexer_grad")
# 优先探测的纯反向候选 (KL-loss 融合算子语义不同, 排在通用 grad 之后)
_PREFERRED = ("sparse_lightning_indexer_grad", "lightning_indexer_grad",
              "sparse_lightning_indexer_backward", "lightning_indexer_bwd",
              "sparse_lightning_indexer_kl_loss_grad",
              "lightning_indexer_kl_loss_grad")

_ALIASES = {
    "q": "q", "query": "q",
    "k": "k", "key": "k",
    "w": "w", "weights": "w", "headweights": "w",
    "indices": "indices", "idx": "indices", "selectindices": "indices",
    "topkindices": "indices", "indexids": "indices",
    "di": "dI", "dindex": "dI", "dgrad": "dI", "dout": "dI", "grad": "dI",
    "dindexout": "dI", "gradindex": "dI",
    "scale": "scale", "softmaxscale": "scale", "alphascale": "scale",
    "numcores": "num_cores", "aicorenum": "num_cores",
}


def _probe_op():
    """返回 (module, [(qualified, op, schema), ...]) 按纯反向语义排序; 全量打印 schema."""
    if os.environ.get("LIWD_OPS_BASELINE", "1") == "0":
        return None
    import importlib

    modules = ([os.environ["LIWD_OPS_MODULE"]] if os.environ.get("LIWD_OPS_MODULE")
               else ["cann_ops_transformer_custom", "cann_ops_transformer"])
    forced = os.environ.get("LIWD_OPS_OP")
    for mod in modules:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            print(f"[baseline-probe] import {mod} 失败: {exc}")
            continue
        for sub in _SUBMODULES:
            try:
                importlib.import_module(f"{mod}.{sub}")
                print(f"[baseline-probe] 子模块 {mod}.{sub} 注册完成")
            except Exception:
                pass
        ops = getattr(torch.ops, _NAMESPACE, None)
        if ops is None:
            print(f"[baseline-probe] {mod}: torch.ops.{_NAMESPACE} 命名空间不存在")
            continue
        members = [n for n in dir(ops)
                   if any(w in n.lower() for w in ("indexer", "lightning"))
                   and "metadata" not in n]
        if forced:
            members = [forced]
        ranked = ([m for m in _PREFERRED if m in members]
                  + [m for m in members if any(w in m for w in ("grad", "bwd", "backward"))
                     and m not in _PREFERRED]
                  + [m for m in members if m not in _PREFERRED])
        seen, cands = set(), []
        for name in ranked:
            if name in seen:
                continue
            seen.add(name)
            op = getattr(ops, name, None)
            if op is None:
                continue
            try:
                schema = str(op.default._schema)
            except Exception as exc:
                print(f"[baseline-probe] {name} schema 读取失败: {exc}")
                continue
            print(f"[baseline-probe] {_NAMESPACE}::{name}\n  schema: {schema}")
            cands.append((f"{_NAMESPACE}::{name}", op, schema))
        if cands:
            print(f"[baseline-probe] {mod}: 候选 {len(cands)} 个, 按优先序尝试绑定")
            return mod, cands
    return None


def _bind(op, values):
    """schema 关键字绑定 + Tensor/int/float 类型守卫 (同 compressor_bwd 模式)."""
    bound, seen = {}, set()
    for arg in op.default._schema.arguments:
        key = _ALIASES.get(arg.name.replace("_", "").lower())
        if key is None:
            if arg.has_default_value():
                continue
            print(f"[baseline-probe] 无法映射必填参数 {arg.name}: {arg.type} — 需人工适配")
            return None
        if key in seen:
            print(f"[baseline-probe] 参数名歧义: {arg.name} -> {key}")
            return None
        seen.add(key)
        if key not in values:
            if arg.has_default_value():
                continue
            print(f"[baseline-probe] 缺少语义输入 {key} — 需人工适配")
            return None
        value = values[key]
        kind = str(arg.type)
        if ("Tensor" in kind and isinstance(value, (int, bool, float))) or (
                kind in ("int", "bool", "float") and value is not None
                and not isinstance(value, (int, float, bool))):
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
def native_binding():
    return _probe_op()


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("LIBWD_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=10, _n_repeat=50)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _close_frac_gate(a, b, rtol=3e-2, atol=3e-2):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    close = torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    return (float(close.float().mean()), float((a - b).abs().max()))


@pytest.mark.parametrize("cfg", _BASELINE_CASES,
                         ids=[f"libwd_{c['label']}" for c in _BASELINE_CASES])
def test_lightning_indexer_bwd_perf_vs_ops_transformer(cfg, npu_device, native_binding):
    """tilelang lightning_indexer_sparse_bwd vs native indexer grad (同场景)."""
    import math

    tag = f"libwd_{cfg['label']}"
    scale = 1.0 / math.sqrt(STATIC_D)
    q, k, w, idx, dI = _make_inputs(cfg, seed=20260808)
    dev = tuple(t.to("npu") for t in (q, k, w, idx, dI))
    tl_fn = lambda: lightning_indexer_sparse_bwd(*dev, scale=scale)  # noqa: E731
    tl_out = tl_fn()
    torch.npu.synchronize()

    if native_binding is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] lightning_indexer_bwd_{tag}: {us:.3f} us (native 不可用, 仅 TL)")
        pytest.skip("ops-transformer indexer grad 不可用 (见 [baseline-probe] 诊断)")
    native_module, candidates = native_binding

    values = dict(q=dev[0], k=dev[1], w=dev[2], indices=dev[3], dI=dev[4], scale=scale)
    winner = None          # (qualified, nat_fn)
    reject_notes = []
    for qualified, op, _schema in candidates:
        bound = _bind(op, values)
        if bound is None:
            reject_notes.append(f"{qualified}: 绑定失败")
            continue

        def nat_fn(bound=bound, op=op):
            return op(**bound)

        try:
            result = nat_fn()
            torch.npu.synchronize()
        except Exception as exc:
            reject_notes.append(f"{qualified}: 调用失败 {type(exc).__name__}")
            continue
        outs = [t for t in (result if isinstance(result, (tuple, list)) else [result])
                if torch.is_tensor(t)]
        if len(outs) != 3:
            reject_notes.append(f"{qualified}: 返回 {len(outs)} 张量 != 3")
            continue
        if any(o.shape != w_.shape or o.dtype != w_.dtype
               for o, w_ in zip(outs, tl_out)):
            shapes = "; ".join(f"{n} native{tuple(o.shape)}{o.dtype} vs tl{tuple(w_.shape)}{w_.dtype}"
                               for n, o, w_ in zip(("dq", "dk", "dw"), outs, tl_out))
            reject_notes.append(f"{qualified}: 契约不一致 [{shapes}]")
            continue
        fracs = [_close_frac_gate(o.cpu(), w_.cpu(), _NATIVE_RTOL, _NATIVE_ATOL)[0]
                 for o, w_ in zip(outs, tl_out)]
        if min(fracs) < 0.90:
            reject_notes.append(f"{qualified}: 语义不符 (fulfill={['%.3f' % f for f in fracs]})")
            continue
        print(f"[baseline] {tag}: 选定 {qualified} (fulfill dq={fracs[0]:.4f} "
              f"dk={fracs[1]:.4f} dw={fracs[2]:.4f})")
        winner = (qualified, nat_fn, outs)
        break

    if winner is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] lightning_indexer_bwd_{tag}: {us:.3f} us "
              f"(全部候选不匹配: {' | '.join(reject_notes)})")
        pytest.skip(f"无 native 候选匹配 (module={native_module}): {' | '.join(reject_notes)}")

    qualified, nat_fn, outs = winner
    problems = []
    for name, got, want in zip(("dq", "dk", "dw"), outs, tl_out):
        frac, max_abs = _close_frac_gate(got.cpu(), want.cpu(), _NATIVE_RTOL, _NATIVE_ATOL)
        ok = frac >= 0.995
        print(f"[baseline] {tag} {name} native vs tilelang: fulfill={frac * 100:.4f}% "
              f"max_abs={max_abs:.4g} {'PASS' if ok else 'FAIL'}")
        if not ok:
            problems.append(f"{name}: fulfill={frac:.4%} max_abs={max_abs:.4g}")
    if problems:
        pytest.fail(f"native {qualified} 与 tilelang 一致性门失败:\n" + "\n".join(problems))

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
    print(f"[perf][tilelang] lightning_indexer_bwd_{tag}: {tl:.3f} us")
    print(f"[perf][ops-transformer] lightning_indexer_bwd_{tag}: {ops:.3f} us")
    print(f"[perf][compare] lightning_indexer_bwd_{tag}: ops/tilelang = {ratio:.2f}x ({verdict})")

    del dev, tl_out
    torch.npu.empty_cache()
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang indexer bwd 未优于 ops-transformer: {ratio:.2f}x"
