# -*- coding: utf-8 -*-
"""FlashMLA (bwd) 性能基准: tilelang sparse_attention_bwd vs ops-transformer
sparse_flash_mla_grad.

对标算子: cann_ops_transformer (或 cann_ops_transformer_custom).ops.sparse_flash_mla_grad
(AscendC SparseFlashMlaGrad; PR #36 的对比对象: attention/sparse_flash_mla_grad/
op_kernel/arch35, commit 31790e99 — PR 实测 ops 侧 5257us @ 4096x4096 topk=640,
tilelang 2257us, 2.33x)

对标口径 (用户规格): H=64 静态, H_kv=1, D=512, scaling=1/sqrt(512), sink=True,
无 causal (Indices 控制, causal-like 输入); nq/nk ∈ [1,64k] 无整除约束,
topk ∈ [64,2048] %64==0; 双侧同一份 BF16 输入 (seed 一致), O/LSE 随机生成
(数值不影响设备侧耗时, 双侧一致口径)。

基准点 (PR #36 对标表的 4 个核心点, 全部与主测试 perf 用例镜像):
    4096x4096 topk=640   (PR 基准, 2.33x)
    4096x4096 topk=2048  (topk 上界, 1.82x)
    4096x8192 topk=2048  (nq<nk 非方阵, 2.17x)
    4017x4019 topk=640   (非对齐 sequence-packing, 2.27x)

计时口径: 双侧 do_bench(msprof_detail, warmup=5, repeat=10) 同口径公平对比
(对齐 PR example 与主测试 perf 口径); tilelang 侧 fn 含 dKV_accum/dSink 清零
(atomic 语义); PERF_ROUNDS 多轮 A/B 交替取中位数 (抗热节流);
ratio = ops_us / tilelang_us, > 1 表示 tilelang 更快。

ops 接口适配说明
    sparse_flash_mla_grad 的 Python 签名未知 (PR 对比在 AscendC 层)。
    本脚本按 inspect.signature 动态匹配参数名 (q/kv/o/do/lse/indices/sink
    等常见命名 + 别名表), 匹配失败时打印签名并 skip — 首次运行请把
    "[ops][probe]" 段的签名输出发回, 即可完成精确适配。

用法:
    pytest flashmla/test_flashmla_bwd_baseline.py -v -s
    PERF_ROUNDS=3 pytest flashmla/test_flashmla_bwd_baseline.py -v -s
    PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest flashmla/test_flashmla_bwd_baseline.py -v -s
    FLASHMLA_GRAD_BASELINE=0 强制跳过
"""

import inspect
import math
import os
import statistics
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import pytest

try:
    import torch
    import torch_npu  # noqa: F401  导入即注册 npu 设备
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

from test_flashmla_bwd import (
    SCALE,
    _case_id,
    build_flashmla_bwd_kernel,
    make_causal_inputs,
    make_workspaces,
)

TL_WARMUP = 5    # 与主测试 perf 及 PR example 口径一致
TL_REPEAT = 10
OPS_WARMUP = 5   # 双侧同口径公平对比
OPS_REPEAT = 10

# 性能基准点 (PR #36 对标表核心点, 与主测试 perf 镜像)
BASELINE_CASES = [
    dict(nq=4096, nk=4096, topk=640),    # PR 基准
    dict(nq=4096, nk=4096, topk=2048),   # topk 上界
    dict(nq=4096, nk=8192, topk=2048),   # nq < nk 非方阵
    dict(nq=4017, nk=4019, topk=640),    # 非对齐 sequence-packing
]

# ops 参数名别名表 (kernel 契约张量 -> ops 可能的参数名, 按优先级)
_OPS_PARAM_ALIASES = {
    "q": ("q", "query", "Q"),
    "kv": ("kv", "key_value", "k", "KV"),
    "o": ("o", "out", "output", "attn_out", "O"),
    "do": ("do", "dout", "grad_out", "d_o", "dO"),
    "lse": ("lse", "softmax_lse", "se", "LSE"),
    "indices": ("indices", "index", "indices_in_kvcache", "Indices"),
    "sink": ("sink", "sinks", "attention_sink", "Sink"),
    "scale": ("scale", "softmax_scale", "sm_scale"),
}


def _case_id_bl(cfg) -> str:
    return f"flashmla_bwd_grad_q{cfg['nq']}-k{cfg['nk']}-t{cfg['topk']}".lower()


def _load_ops_grad():
    """加载 ops-transformer 的 sparse_flash_mla_grad."""
    for name in ("cann_ops_transformer", "cann_ops_transformer_custom"):
        try:
            module = __import__(f"{name}.ops", fromlist=["sparse_flash_mla_grad"])
        except ModuleNotFoundError:
            continue
        fn = getattr(module, "sparse_flash_mla_grad", None)
        if fn is not None:
            return fn
    raise ImportError(
        "sparse_flash_mla_grad 未找到 (需安装 cann_ops_transformer 或 cann_ops_transformer_custom)"
    )


def _match_ops_kwargs(fn, tensors, verbose=True):
    """按签名动态匹配参数名; 返回 kwargs (未匹配项在诊断中列出)."""
    sig = inspect.signature(fn)
    if verbose:
        print(f"[ops][probe] signature: {fn.__name__}{sig}", flush=True)
        doc = (fn.__doc__ or "").strip()
        if doc:
            print(f"[ops][probe] docstring (前 500 字):\n{doc[:500]}", flush=True)

    available = set(sig.parameters)
    kwargs = {}
    unmatched = []
    for key, names in _OPS_PARAM_ALIASES.items():
        if key not in tensors:
            continue
        for cand in names:
            if cand in available:
                kwargs[cand] = tensors[key]
                break
        else:
            unmatched.append(key)

    # 其余无默认值的必需参数 (未匹配的张量之外) 一并列出
    missing_required = [
        p.name for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and p.name not in kwargs
    ]
    if verbose and (unmatched or missing_required):
        print(f"[ops][probe] 未匹配张量: {unmatched}, 未覆盖必需参数: {missing_required}", flush=True)
    return kwargs


def _bench_us(fn, warmup, repeat):
    from tilelang.profiler import do_bench

    backend = os.environ.get("FLASHMLA_BENCH_BACKEND", "msprof_detail")
    prof = do_bench(fn, _n_warmup=warmup, _n_repeat=repeat, backend=backend,
                    device=torch.device("npu"), early_stop_baseline=None)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


@pytest.fixture(scope="module")
def npu_device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize("cfg", BASELINE_CASES, ids=[_case_id_bl(c) for c in BASELINE_CASES])
def test_flashmla_bwd_perf_vs_ops(cfg, npu_device):
    """FlashMLA bwd 性能: tilelang vs ops-transformer sparse_flash_mla_grad.

    ratio > 1 表示 tilelang 更快; ops 接口不匹配时打印签名诊断并 skip
    (tilelang 侧数字仍输出, 与主测试 perf 可对齐)。
    """
    if os.environ.get("FLASHMLA_GRAD_BASELINE", "1") == "0":
        pytest.skip("FLASHMLA_GRAD_BASELINE=0")

    nq, nk, topk = cfg["nq"], cfg["nk"], cfg["topk"]
    tag = _case_id_bl(cfg)

    # ---- 双侧同一份输入 (seed 一致; O/LSE 随机, 双侧一致, 不影响耗时) ----
    q_c, kv_c, idx_c, do_c, sink_c = make_causal_inputs(nq, nk, topk, seed=20260808)
    q, kv, do, indices, sink_t = (t.to(npu_device) for t in (q_c, kv_c, do_c, idx_c, sink_c))
    o = (torch.randn((nq, 64, 512), dtype=torch.bfloat16) * 0.25).to(npu_device)
    lse = torch.zeros((nq, 64), dtype=torch.float32, device=npu_device)

    print(f"\n[baseline] {tag}: nq={nq}, nk={nk}, topk={topk}, H=64, D=512, sink=True (BF16)")

    # ---- tilelang 侧 (与主测试 perf 同口径) ----
    kernel_cfg = dict(shapes=[(nq, nk, topk)])
    kernel = build_flashmla_bwd_kernel(kernel_cfg, nq, nk, topk)
    delta, lse_tot, dkv_accum = make_workspaces(nq, nk, npu_device)
    dq = torch.empty_like(q)
    dkv = torch.empty_like(kv)
    dsink = torch.zeros((64,), dtype=torch.float32, device=npu_device)

    def tilelang_fn():
        dkv_accum.zero_()
        dsink.zero_()
        kernel(q, kv, o, do, indices, lse, sink_t, delta, lse_tot, dq, dkv_accum, dkv, dsink)

    # ---- ops 侧 (动态适配; 失败 skip) ----
    try:
        ops_grad = _load_ops_grad()
    except ImportError as exc:
        pytest.skip(f"未安装 cann_ops_transformer: {exc}")

    tensors = {
        "q": q, "kv": kv, "o": o, "do": do,
        "lse": lse, "indices": indices, "sink": sink_t,
        "scale": SCALE,
    }
    kwargs = _match_ops_kwargs(ops_grad, tensors)

    def ops_fn():
        return ops_grad(**kwargs)

    try:
        tilelang_fn()
        ops_fn()
        torch.npu.synchronize()
    except Exception as exc:
        # 接口/平台不匹配: 输出 tilelang 侧数字后 skip (签名诊断已在 probe 打印)
        rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
        tl_us = statistics.median([_bench_us(tilelang_fn, TL_WARMUP, TL_REPEAT) for _ in range(rounds)])
        flops = 5.0 * 2.0 * nq * 64.0 * topk * 512.0
        print(f"[perf][tilelang] {tag}: {tl_us:.3f} us | {flops / (tl_us * 1e-6) / 1e12:.1f} TFLOPS")
        pytest.skip(f"sparse_flash_mla_grad 调用失败 (接口适配待确认?): {exc}")

    # ---- A/B 交替多轮 (抗热节流), 双侧同口径 ----
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl_us = _bench_us(tilelang_fn, TL_WARMUP, TL_REPEAT)
            ops_us = _bench_us(ops_fn, OPS_WARMUP, OPS_REPEAT)
        else:
            ops_us = _bench_us(ops_fn, OPS_WARMUP, OPS_REPEAT)
            tl_us = _bench_us(tilelang_fn, TL_WARMUP, TL_REPEAT)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {r+1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | "
                  f"ratio {ops_us/tl_us:.2f}x")

    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops faster"
    flops = 5.0 * 2.0 * nq * 64.0 * topk * 512.0

    print(f"[perf][tilelang] {tag}: {tl:.3f} us | {flops / (tl * 1e-6) / 1e12:.1f} TFLOPS")
    print(f"[perf][ops]      {tag}: {ops:.3f} us")
    print(f"[perf][compare]  {tag}: ops / tilelang = {ratio:.2f}x ({verdict})")

    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang FlashMLA bwd 未优于 sparse_flash_mla_grad: ratio={ratio:.2f}x"
