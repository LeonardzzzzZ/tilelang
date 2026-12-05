# -*- coding: utf-8 -*-
"""GQA vs FIA 对标子进程 worker (每个 case 独立新进程运行).

为什么需要子进程:
    FIA (aclnnFusedInferAttentionScoreV5) 的 ctypes 绑定要求:
      - 在进程内**第一次 NPU 操作之前**进入 FIA context (fia_op.FIA.__init__
        会检查 torch.npu.is_initialized());
      - 一个进程只能绑定一组 vendor/CANN;
    因此本 worker 在全新进程中: import fia_online_build (纯 Python, 不 import
    torch) -> with FIA(...) -> import torch/torch_npu -> 执行 GPU 操作。

对标口径 (与上游 compare_gqa_fia.py 一致):
    - tilelang 侧: 本地 test_gqa.gqa 构建的 GQA kernel, Q/K/V 展平
      Q [S1*G, 128], K/V [S2, 128], BF16, scale = 1/sqrt(D);
    - FIA 侧:    BSND 布局 q (1, S1, G, D), k/v (1, S2, 1, D), B=1, KV head=1;
    - 输入:      CPU FP32 randn -> BF16 -> NPU (同 seed, 双侧逐位相同);
    - 精度:      逐元素 |tilelang - fia| <= atol + rtol*|fia|, 默认 1.6e-2;
    - 性能:      do_bench msprof(30w/20r), 多轮 A/B 交替后取中位数;
    - 输出:      [correctness] / [perf][tilelang] / [perf][fia] / [perf][compare] 行,
      供 pytest 包装层与汇总工具解析。

用法 (由 test_gqa_baseline.py 子进程调用, 也可手动调试):
    python gqa/fia_compare_worker.py --s1 7168 --g 32 --s2 7168 \
        --num-blocks 28 [--vendor <vendor_root>] [--device 0]
    env: OPST_VENDOR_ROOT (缺省 vendor), ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME (CANN)
"""

import argparse
import math
import os
import statistics
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

TL_WARMUP = 10    # 与主测试 test_gqa.py perf 口径一致 (10w/50r), [perf][tilelang]
TL_REPEAT = 50    # 数字可与主测试 perf 直接对齐
FIA_WARMUP = 10   # 上游 compare_gqa_fia.py 口径 (FIA 侧)
FIA_REPEAT = 20
TL_BACKEND = None  # None = 跟随 GQA_BENCH_BACKEND (默认 msprof_detail, 与主测试一致)


def error_metrics(torch, actual, expected, atol, rtol):
    """分块计算逐元素判据, 避免在 NPU 侧产生大临时张量."""
    if actual.shape != expected.shape:
        raise ValueError(f"输出形状不一致: {tuple(actual.shape)} vs {tuple(expected.shape)}")
    elements = actual.numel()
    failed = 0
    max_abs = 0.0
    finite = True
    for start in range(0, actual.shape[0], 4096):
        a = actual[start:start + 4096].double()
        b = expected[start:start + 4096].double()
        valid = torch.isfinite(a) & torch.isfinite(b)
        finite = finite and bool(valid.all().item())
        diff = (a - b).abs()
        failed += int(((diff > atol + rtol * b.abs()) | ~valid).sum().item())
        if bool(valid.any().item()):
            max_abs = max(max_abs, float(diff[valid].max().item()))
    return {"passed": finite and failed == 0, "finite": finite, "failed": failed,
            "elements": elements, "max_abs": max_abs}


def resolve_vendor(argument):
    if argument:
        import pathlib
        return str(pathlib.Path(argument).expanduser().resolve())
    return os.environ.get("OPST_VENDOR_ROOT")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1", type=int, required=True)
    parser.add_argument("--g", type=int, required=True)
    parser.add_argument("--s2", type=int, required=True)
    parser.add_argument("--num-blocks", type=int, default=None)
    parser.add_argument("--vendor", default=None, help="FIA vendor 根目录; 缺省读 OPST_VENDOR_ROOT")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--atol", type=float, default=1.6e-2)
    parser.add_argument("--rtol", type=float, default=1.6e-2)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--no-perf", action="store_true")
    parser.add_argument("--case-id", default="")
    args = parser.parse_args(argv)

    label = args.case_id or f"s1-{args.s1}_g-{args.g}_s2-{args.s2}"
    if args.num_blocks:
        label += f"_nb{args.num_blocks}"
    label = "gqa_fia_" + label

    # 入口最优先 import 纯 Python 的 FIA 绑定 (不能先 import torch).
    from fia_online_build.fia_op import FIA

    vendor = resolve_vendor(args.vendor)
    if not vendor:
        raise RuntimeError("未提供 FIA vendor: 用 --vendor 或环境变量 OPST_VENDOR_ROOT 指定")
    if not math.isfinite(args.atol) or not math.isfinite(args.rtol) or args.atol < 0 or args.rtol < 0:
        raise RuntimeError("atol/rtol 必须是有限非负数")

    with FIA(vendor) as fia:
        import torch
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            raise RuntimeError("NPU 不可用")
        torch.npu.set_device(args.device)
        torch.set_grad_enabled(False)

        s1, g, s2 = args.s1, args.g, args.s2
        d = 128
        scale = d ** -0.5
        flops = 4.0 * s1 * g * s2 * d

        # 同一 seed 生成输入, 双侧逐位相同: Q [S1*G, D], K/V [S2, D]
        generator = torch.Generator().manual_seed(args.seed)
        q = torch.randn(s1 * g, d, generator=generator).to(torch.bfloat16).to("npu").contiguous()
        k = torch.randn(s2, d, generator=generator).to(torch.bfloat16).to("npu").contiguous()
        v = torch.randn(s2, d, generator=generator).to(torch.bfloat16).to("npu").contiguous()

        # FIA 调用 (BSND, B=1, KV head=1)
        fia_output = fia(q.view(1, s1, g, d), k.view(1, s2, 1, d), v.view(1, s2, 1, d), scale=scale)
        torch.npu.synchronize()

        # tilelang GQA kernel (复用本地 test_gqa.gqa, 与主测试同一源码)
        from test_gqa import gqa, resolve_num_blocks
        cfg = dict(S1=s1, G=g, S2=s2, num_blocks=args.num_blocks)
        nb = resolve_num_blocks(cfg)
        import tilelang
        kernel = tilelang.compile(
            gqa(S1=s1, S2=s2, G=g, D_val=d, softmax_scale=scale, num_blocks=nb),
            out_idx=-1, target="ascend", execution_backend="tvm_ffi",
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        )
        tl_output = kernel(q, k, v)
        torch.npu.synchronize()

        expected_shape = (s1 * g, d)
        if tuple(tl_output.shape) != expected_shape or tl_output.dtype != torch.bfloat16:
            raise RuntimeError(f"tilelang 输出元数据错误: {tuple(tl_output.shape)}, {tl_output.dtype}")
        if tuple(fia_output.shape) != (1, s1, g, d) or fia_output.dtype != torch.bfloat16:
            raise RuntimeError(f"FIA 输出元数据错误: {tuple(fia_output.shape)}, {fia_output.dtype}")

        metrics = error_metrics(torch, tl_output.cpu(),
                                fia_output.reshape(s1 * g, d).cpu(), args.atol, args.rtol)
        verdict = "PASS" if metrics["passed"] else "FAIL"
        print(f"[correctness] {label}: {verdict} (atol={args.atol:g}, rtol={args.rtol:g}) "
              f"max_abs={metrics['max_abs']:.6e}, failed={metrics['failed']}/{metrics['elements']}",
              flush=True)

        if args.no_perf:
            return 0 if metrics["passed"] else 1

        from tilelang.profiler import do_bench
        calls = {
            "tilelang": lambda: kernel(q, k, v),
            "fia": lambda: fia(q.view(1, s1, g, d), k.view(1, s2, 1, d),
                               v.view(1, s2, 1, d), scale=scale),
        }
        timings = {name: [] for name in calls}
        tl_backend = TL_BACKEND or os.environ.get("GQA_BENCH_BACKEND", "msprof_detail")
        for r in range(args.rounds):
            order = ("tilelang", "fia") if r % 2 == 0 else ("fia", "tilelang")
            for name in order:
                w = TL_WARMUP if name == "tilelang" else FIA_WARMUP
                n = TL_REPEAT if name == "tilelang" else FIA_REPEAT
                bench_backend = tl_backend if name == "tilelang" else "msprof"
                prof = do_bench(calls[name], backend=bench_backend, _n_warmup=w, _n_repeat=n)
                us = (float(prof.dur_ns) / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000
                timings[name].append(us)

        tl_med = statistics.median(timings["tilelang"])
        fia_med = statistics.median(timings["fia"])
        speedup = fia_med / tl_med if tl_med > 0 else float("inf")
        print(f"[perf][tilelang] {label}: {tl_med:.3f} us | "
              f"{flops / (tl_med * 1e-6) / 1e12:.1f} TFLOPS | 中位数 ({TL_WARMUP}w/{TL_REPEAT}r)", flush=True)
        print(f"[perf][fia] {label}: {fia_med:.3f} us | "
              f"{flops / (fia_med * 1e-6) / 1e12:.1f} TFLOPS | 中位数 ({FIA_WARMUP}w/{FIA_REPEAT}r)", flush=True)
        print(f"[perf][compare] {label}: FIA / TileLang = {speedup:.2f}x "
              f"({'tilelang faster' if speedup >= 1 else 'FIA faster'}) [case_id={label}]", flush=True)
        return 0 if metrics["passed"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)