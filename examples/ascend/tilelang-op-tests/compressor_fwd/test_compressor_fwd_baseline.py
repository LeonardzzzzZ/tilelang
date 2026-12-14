# -*- coding: utf-8 -*-
"""Compressor forward 性能基准: tilelang vs ops-transformer (aclnnCompressor).

对标算子: ops-transformer (cann-ops-transformer-custom wheel) 的 compressor 算子,
经 PR #35 自带的 ascendc.py 适配器按注册 schema 关键字绑定 (逐字复用, 仅包内
导入平铺), 与上游 run_compressor --providers ascendc 同口径:
    - 输入: x/wkv/wgate BF16, ape/state FP32, paged-linear cache (mode=1),
      start_pos=int32(processed_lens), grad_enabled=False
    - 输出: BF16 compressed (诊断容差 1e-2) + 就地更新的 FP32 merged cache
      (1e-3, 未写行逐位不变)

性能对标点全部来自 PR performance.csv (v11_hardware) 且已被主测试 perf 覆盖
(baseline ⊆ 主测试 perf), 运行时打印 CSV 参考值便于核对。

用法:
    pytest compressor_fwd/test_compressor_fwd_baseline.py -v -s
    COMPRESSOR_FWD_NATIVE_MODULE=cann_ops_transformer pytest ...   # 覆盖 wheel 模块名
    COMPRESSOR_FWD_NATIVE=0 pytest ...                             # 强制跳过
"""

import os
import statistics
import sys
import types

import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import torch
    import torch_npu  # noqa: F401
    from cf_api import prepare_compressor
    from cf_reference import official_golden
    from test_compressor_fwd import (
        PERF_CASES,
        _bench_us,
        _case_id,
        _cpu_inputs,
        _upstream_case,
    )
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

# performance.csv (v11) 参考: case label -> (tilelang_us, ascendc_us)
CSV_REF = {
    "perf-h7168-d128-r4-t128-n1": (14.011, 27.680),
    "perf-h7168-d128-r4-t512-n4": (29.716, 32.248),
    "perf-h7168-d128-r4-t2048-n1": (75.805, 92.641),
    "perf-h7168-d128-r4-t8192-n4": (222.971, 231.579),
    "perf-h7168-d512-r4-t8192-n1": (788.222, 810.525),
    "perf-h7168-d512-r128-t512-n1": (40.164, 46.180),
    "perf-h4096-d512-r4-t8192-n1": (458.358, 479.273),
    "perf-h4096-d128-r4-t512-n4": (28.424, 35.722),
    "perf-h4096-d512-r128-t512-n1": (35.086, 41.655),
}
BASELINE_CASES = [c for c in PERF_CASES if c["label"] in CSV_REF]

_RO = ("x", "w_kv", "w_score", "ape", "cu_seqlens", "processed_lens", "kv_state", "score_state")


def _probe_native():
    """返回 (module_name, op qualified_name) 或 None; 失败时打印诊断."""
    if os.environ.get("COMPRESSOR_FWD_NATIVE", "1") == "0":
        return None
    import importlib

    import cf_ascendc as ascendc

    if os.environ.get("COMPRESSOR_FWD_NATIVE_MODULE"):
        modules = [os.environ["COMPRESSOR_FWD_NATIVE_MODULE"]]
    else:
        modules = ["cann_ops_transformer_custom", "cann_ops_transformer"]
    op_name = os.environ.get("COMPRESSOR_FWD_NATIVE_OP", "cann_ops_transformer::compressor")
    for mod in modules:
        try:
            importlib.import_module(mod)
            importlib.import_module(mod + ".ops.attention.compressor")
        except Exception as exc:
            print(f"[baseline-probe] import {mod} 失败: {exc}")
            continue
        try:
            _, qualified, schema = ascendc.select_operator(torch, op_name)
            print(f"[baseline-probe] {mod} -> {qualified}\n  schema: {schema}")
            return mod, qualified
        except Exception as exc:
            ns = op_name.split("::")[0]
            ops = getattr(torch.ops, ns, None)
            members = [n for n in dir(ops) if "compress" in n.lower()] if ops else []
            print(f"[baseline-probe] op {op_name} 解析失败: {exc}; 候选成员: {members}")
    return None


@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


@pytest.fixture(scope="module")
def native_binding():
    return _probe_native()


@pytest.mark.parametrize(
    "cfg", BASELINE_CASES, ids=[_case_id(c) for c in BASELINE_CASES])
def test_compressor_fwd_perf_vs_ops_transformer(cfg, npu_device, native_binding):
    """tilelang compressor_fwd vs native compressor (同 seed 同输入, A/B 交替)."""
    upstream_case, cpu_inputs = _cpu_inputs(cfg, 20260808)
    dev = {name: tensor.npu() for name, tensor in zip(_RO, cpu_inputs)}
    golden = official_golden(*cpu_inputs, r=cfg["r"], c=cfg["c"])

    runner = prepare_compressor(*[dev[n] for n in _RO], r=cfg["r"], c=cfg["c"], D=cfg["D"])
    tl_fn = lambda: runner()
    tl_fn()
    torch.npu.synchronize()

    tag = _case_id(cfg)
    if native_binding is None:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] compressor_fwd_{tag}: {us:.3f} us (native 不可用, 仅 TL)")
        pytest.skip("ops-transformer compressor 不可用 (见 [baseline-probe] 诊断)")

    import cf_ascendc as ascendc

    native_module, op_name = native_binding
    args = types.SimpleNamespace(
        ascendc_module=native_module, ascendc_op=op_name,
        ascendc_atol=1e-2, ascendc_rtol=1e-2,
    )
    case = dict(upstream_case, native_cache_mode="linear")
    reason = ascendc.unsupported_reason(case)
    if reason:
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] compressor_fwd_{tag}: {us:.3f} us (native 不支持: {reason})")
        pytest.skip(reason)

    cpu = dict(zip(_RO, cpu_inputs))
    run, snapshot, setup, initial = ascendc.build(torch, args, case, dev, cpu)
    run()
    torch.npu.synchronize()
    info = ascendc.check(torch, case, snapshot(), golden, initial,
                        args.ascendc_atol, args.ascendc_rtol, cpu=cpu)
    print(f"[baseline] {tag}: native 精度检查通过 "
          f"(compressed max_abs={info['compressed_max_abs_error']:.3e}, "
          f"valid={info['valid_rows_from_golden_not_native_output']}, "
          f"op={setup['operator']}, cache_mode={setup['cache_mode']})")

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for i in range(rounds):
        if i % 2 == 0:
            tl_us, ops_us = _bench_us(tl_fn), _bench_us(run)
        else:
            ops_us, tl_us = _bench_us(run), _bench_us(tl_fn)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {i + 1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | "
                  f"ratio {ops_us / tl_us:.2f}x")
    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops-transformer faster"
    ref = CSV_REF.get(cfg["label"])
    ref_note = f" | csv_ref TL/Native = {ref[0]:.1f}/{ref[1]:.1f} us" if ref else ""
    print(f"[perf][tilelang] compressor_fwd_{tag}: {tl:.3f} us")
    print(f"[perf][ops-transformer] compressor_fwd_{tag}: {ops:.3f} us")
    print(f"[perf][compare] compressor_fwd_{tag}: ops/tilelang = {ratio:.2f}x ({verdict}){ref_note}")

    # 计时后复核: 共享只读输入逐位不变 (PR ascendc.benchmark 同口径)
    for name in _RO:
        assert torch.equal(dev[name].cpu().contiguous().view(torch.uint8),
                           cpu[name].contiguous().view(torch.uint8)), \
            f"native 修改了共享只读输入: {name}"

    del runner, dev
    torch.npu.empty_cache()
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang compressor_fwd 未优于 ops-transformer: {ratio:.2f}x"
