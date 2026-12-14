# -*- coding: utf-8 -*-
"""MiniMax M3 Paged Sparse GQA (fwd) pytest 测试脚本.

来源参考 (yangsichan/tilelang-asc PR #37, examples/ascend/m3_sparse_gqa):
    - kernel 实现:  m3_kernel.py  (逐字, 原名 kernel.py; qgroup_schedule_program /
                      attention_qtile_program 动态 shape kernel)
    - 编译/运行时:  m3_prefill.py (逐字, 原名 prefill.py; 平铺导入, prepare_prefill
                      动态 kernel cache)
    - 输入/参考:    m3_testing.py (逐字, 原名 testing.py; 平铺导入; CPU FP32 参考)

算子契约 (用户规格 = PR README):
    num_heads_q=32, num_heads_kv=2 (group 16), head_dim=128, page_size=128,
    scaling=1/sqrt(128) 静态; causal 由 Prefix+Seq 控制 (visible=clamp(prefix+
    q_offset+1, 0, seq_len)), 页级稀疏由 Idx/Table 控制 (无效槽 -1, 重复选页
    +log(mult) 偏置).
    topk ∈ {16, 64} 等 (独立编译缓存); dtype ∈ {BF16, FP16, FP8_E4M3FN};
    kv_layout ∈ {NHD, HND}.
    batch [1,64] 动态无整除约束; total_q [1,64k]; max_q [1,64k];
    pages [1,4096]; columns [1,1024] (<=32 融合调度 / >32 紧凑调度自动分桶).
    输入: Q [total_q,32,128] + KV cache [pages,2,128,256](末维 K||V, HND 物理连续
    / NHD 转置视图) + Idx [2,total_q,topk] i32 + Table [batch,columns] i32 +
    Cu [batch+1] i32 + Seq [batch] i32 + Prefix [batch] i32 + max_q 标量.
    输出: O [total_q,32,128] (与 Q 同 dtype).

精度判据 (上游 testing.check_output 口径, vs CPU FP32 参考):
    BF16 atol=4e-3/rtol=2e-2; FP16 atol=2e-3/rtol=1.5e-2; FP8 atol=0.0625/rtol=0.20;
    边界采样行 (页对齐边界/首尾/中点) 或全量行; 输出全有限.

运行方式
    pytest m3_sparse_gqa/test_m3_sparse_gqa.py -v -s
    pytest m3_sparse_gqa/test_m3_sparse_gqa.py -v -k "not perf"
    M3GQA_LARGE=1 pytest m3_sparse_gqa/test_m3_sparse_gqa.py -v -s   # 规格上界 perf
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
    from m3_prefill import clear_kernel_cache
    from m3_testing import (
        ALL_CASES,
        bind_board,
        board_tensors,
        check_output,
        check_rows,
        edge_inputs,
        make_inputs,
    )
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

PAGE = 128
BATCH_MAX, TOTALQ_MAX, PAGES_MAX, COLUMNS_MAX = 64, 64 * 1024, 4096, 1024
DTYPES = ("bfloat16", "float16", "float8_e4m3fn")
LAYOUTS = ("NHD", "HND")

PERF_WARMUP = 10
PERF_REPEAT = 50
_IS_LARGE = os.environ.get("M3GQA_LARGE") == "1"
_IS_EDGE = os.environ.get("M3GQA_CHECK_ALL") != "0"   # 默认对小 case 全量核行


def _cores():
    try:
        return int(torch.npu.get_device_properties(
            torch.npu.current_device()).cube_core_num)
    except Exception:
        return 28


# ---------------------------------------------------------------------------
# 1. 用例表
# ---------------------------------------------------------------------------

M3_CASES = [
    # ---- dtype × layout (上游回归矩阵) ----
    dict(label="bf16-NHD", queries=[64, 48], kvls=[512, 384], topk=16,
         dtype="bfloat16", layout="NHD"),
    dict(label="bf16-HND", queries=[64, 48], kvls=[512, 384], topk=16,
         dtype="bfloat16", layout="HND"),
    dict(label="fp16-NHD", queries=[64, 48], kvls=[512, 384], topk=16,
         dtype="float16", layout="NHD"),
    dict(label="fp8-NHD", queries=[64, 48], kvls=[512, 384], topk=16,
         dtype="float8_e4m3fn", layout="NHD"),
    dict(label="fp8-HND", queries=[64, 48], kvls=[512, 384], topk=16,
         dtype="float8_e4m3fn", layout="HND"),
    dict(label="fp8-bf16cast", queries=[64, 48], kvls=[512, 384], topk=16,
         dtype="float8_e4m3fn", layout="NHD", fp8_mode="bf16-cast"),
    # ---- ragged 边界 (空选择/重复页/越界 idx/未分配 table 槽) ----
    dict(label="edge-bf16", edge=True, dtype="bfloat16", layout="NHD"),
    dict(label="edge-fp8-native", edge=True, dtype="float8_e4m3fn", layout="NHD"),
    dict(label="edge-fp8-cast", edge=True, dtype="float8_e4m3fn", layout="NHD",
         fp8_mode="bf16-cast"),
    # ---- 调度分桶 (columns>32 紧凑: LUT<=64 / linear>64) ----
    dict(label="compact-lut-40cols", queries=[32], kvls=[40 * PAGE], topk=16,
         dtype="bfloat16", layout="NHD"),
    dict(label="compact-linear-68cols", queries=[32], kvls=[68 * PAGE], topk=16,
         dtype="bfloat16", layout="NHD"),
    # ---- topK ----
    dict(label="topk64", queries=[32], kvls=[2048], topk=64,
         dtype="bfloat16", layout="NHD"),
    dict(label="topk16-cols1", queries=[16], kvls=[128], topk=16,
         dtype="bfloat16", layout="NHD"),          # topk > columns 钳位
    # ---- 规格边界 / 泛化 ----
    dict(label="batch64", queries=[16] * 64, kvls=[256] * 64, topk=16,
         dtype="bfloat16", layout="NHD", check_all=False),
    dict(label="empty-requests", queries=[0, 32, 0, 16], kvls=[0, 512, 128, 256],
         topk=16, dtype="bfloat16", layout="NHD"),
    dict(label="ragged-nonalign", queries=[7, 51], kvls=[300, 199], topk=16,
         dtype="bfloat16", layout="NHD"),          # prefix=kv-q 全非对齐
    dict(label="long-single-q", queries=[512], kvls=[2048], topk=16,
         dtype="bfloat16", layout="NHD"),
    dict(label="fp16-HND", queries=[96, 16], kvls=[256, 129], topk=16,
         dtype="float16", layout="HND"),
    # ---- 性能 (上游 14 spec + 规格上界 LARGE) ----
    dict(label="B1-Q1024-KV1024-T16-bfloat16-NHD", queries=[1024], kvls=[1024],
         topk=16, dtype="bfloat16", layout="NHD", perf=True),
    dict(label="B1-Q1024-KV1024-T16-float8_e4m3fn-NHD", queries=[1024], kvls=[1024],
         topk=16, dtype="float8_e4m3fn", layout="NHD", perf=True),
    dict(label="B1-Q4096-KV4096-T16-bfloat16-NHD", queries=[4096], kvls=[4096],
         topk=16, dtype="bfloat16", layout="NHD", perf=True),
    dict(label="B8-Q1024-KV4096-T16-bfloat16-NHD", queries=[1024] * 8,
         kvls=[4096] * 8, topk=16, dtype="bfloat16", layout="NHD", perf=True),
    dict(label="B8-Q1024-KV4096-T16-float8_e4m3fn-NHD", queries=[1024] * 8,
         kvls=[4096] * 8, topk=16, dtype="float8_e4m3fn", layout="NHD", perf=True),
    dict(label="B16-Q512-KV4096-T16-bfloat16-NHD", queries=[512] * 16,
         kvls=[4096] * 16, topk=16, dtype="bfloat16", layout="NHD", perf=True),
    dict(label="B1-Q8192-KV8192-T16-bfloat16-NHD", queries=[8192], kvls=[8192],
         topk=16, dtype="bfloat16", layout="NHD", perf=True),
    dict(label="B4-Q2048-KV2048-T16-bfloat16-HND", queries=[2048] * 4,
         kvls=[2048] * 4, topk=16, dtype="bfloat16", layout="HND", perf=True),
    dict(label="B4-Q2048-KV2048-T16-bfloat16-NHD", queries=[2048] * 4,
         kvls=[2048] * 4, topk=16, dtype="bfloat16", layout="NHD", perf=True),
    dict(label="B8-Q1024-KV1024-T16-bfloat16-NHD", queries=[1024] * 8,
         kvls=[1024] * 8, topk=16, dtype="bfloat16", layout="NHD", perf=True),
    dict(label="B4-Q2048-KV2048-T16-float8_e4m3fn-HND", queries=[2048] * 4,
         kvls=[2048] * 4, topk=16, dtype="float8_e4m3fn", layout="HND", perf=True),
    dict(label="B4-Q2048-KV2048-T16-float8_e4m3fn-NHD", queries=[2048] * 4,
         kvls=[2048] * 4, topk=16, dtype="float8_e4m3fn", layout="NHD", perf=True),
    dict(label="B4-Q2048-KV2048-T16-float16-NHD", queries=[2048] * 4,
         kvls=[2048] * 4, topk=16, dtype="float16", layout="NHD", perf=True),
    dict(label="B4-Q2048-KV2048-T64-bfloat16-NHD", queries=[2048] * 4,
         kvls=[2048] * 4, topk=64, dtype="bfloat16", layout="NHD", perf=True),
    dict(label="B8-Q8192-KV16384-T16-bfloat16-NHD", queries=[8192] * 8,
         kvls=[16384] * 8, topk=16, dtype="bfloat16", layout="NHD",
         perf=True, large=True),                    # total_q/pages 规格上界
    dict(label="B64-Q1024-KV1024-T16-bfloat16-NHD", queries=[1024] * 64,
         kvls=[1024] * 64, topk=16, dtype="bfloat16", layout="NHD",
         perf=True, large=True),                    # batch 上界, total_q 64k
]


def _case_id(cfg: dict) -> str:
    return f"m3gqa_{cfg['label']}"


def validate_case_cfg(cfg: dict) -> None:
    tag = _case_id(cfg)
    if cfg.get("edge"):
        return
    queries, kvls = cfg["queries"], cfg["kvls"]
    if cfg["topk"] not in (16, 64):
        raise ValueError(f"[{tag}] topk={cfg['topk']} 不在 {{16, 64}}")
    if cfg["dtype"] not in DTYPES:
        raise ValueError(f"[{tag}] dtype={cfg['dtype']} 不在 {DTYPES}")
    if cfg["layout"] not in LAYOUTS:
        raise ValueError(f"[{tag}] layout={cfg['layout']} 不在 {LAYOUTS}")
    batch = len(queries)
    total_q = sum(queries)
    if not 1 <= batch <= BATCH_MAX:
        raise ValueError(f"[{tag}] batch={batch} 超出 [1, {BATCH_MAX}]")
    if not 1 <= total_q <= TOTALQ_MAX:
        raise ValueError(f"[{tag}] total_q={total_q} 超出 [1, {TOTALQ_MAX}]")
    pages = sum(-(-n // PAGE) for n in kvls)
    columns = max(-(-n // PAGE) for n in kvls)
    if not 1 <= pages <= PAGES_MAX:
        raise ValueError(f"[{tag}] pages={pages} 超出 [1, {PAGES_MAX}]")
    if not 1 <= columns <= COLUMNS_MAX:
        raise ValueError(f"[{tag}] columns={columns} 超出 [1, {COLUMNS_MAX}]")
    if any(k < q for q, k in zip(queries, kvls)):
        raise ValueError(f"[{tag}] 存在 kv < q (prefix 为负)")


# ---------------------------------------------------------------------------
# 2. 工具
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


def _inputs_for(cfg, seed=17):
    dtype = getattr(torch, cfg["dtype"])
    if cfg.get("edge"):
        return edge_inputs(dtype, seed)
    return make_inputs(cfg["queries"], cfg["kvls"], cfg["topk"], dtype, seed)


def _run_and_verify(inputs, max_q, *, layout="NHD", mode="auto", fp8_mode="native",
                    check_all=True):
    on_device = board_tensors(inputs, layout=layout)
    snapshots = [t.cpu().contiguous().view(torch.uint8).clone()
                 for t in (inputs[0], inputs[1], *inputs[2:])]
    launch, out = bind_board(on_device, max_q=max_q, cores=_cores(), mode=mode,
                             fp8_mode=fp8_mode)
    launch()
    torch.npu.synchronize()
    host = out.cpu()
    assert torch.isfinite(host.float()).all(), "non-finite output detected"
    rows = check_rows(inputs[4], inputs[6], check_all=check_all)
    max_abs, rel_rms = check_output(host, inputs, rows)
    # 输入只读契约
    for name, snap, cpu in zip(("q", "cache", "idx", "table", "cu", "seq", "prefix"),
                               snapshots,
                               (inputs[0].contiguous(), inputs[1].contiguous(),
                                *[t.contiguous() for t in inputs[2:]])):
        assert torch.equal(cpu.view(torch.uint8), snap), f"输入 {name} 被修改"
    return launch, max_abs, rel_rms


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("M3GQA_BENCH_BACKEND", "msprof_detail"),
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


def _flops_bytes(cfg):
    if cfg.get("edge"):
        return 0, 0
    queries, kvls, topk = cfg["queries"], cfg["kvls"], cfg["topk"]
    total_q, batch = sum(queries), len(queries)
    avg_cols = sum(min(topk, -(-k // PAGE)) for k in kvls) / batch
    flops = 4.0 * total_q * 32 * 128 * topk * PAGE      # QK+PV, 32 q-heads
    sizeof = 1 if cfg["dtype"] == "float8_e4m3fn" else 2
    nbytes = (2 * total_q * 32 * 128 * sizeof           # Q 读 + O 写
              + total_q * avg_cols * PAGE * 2 * 2 * 128 * sizeof)  # 选页 KV 读(粗略, 无复用)
    return flops, nbytes


# ---------------------------------------------------------------------------
# 3. 静态校验
# ---------------------------------------------------------------------------

def test_case_configs_satisfy_kernel_constraints():
    assert M3_CASES
    for cfg in M3_CASES:
        validate_case_cfg(cfg)


def test_perf_table_covers_upstream_all_cases():
    """perf 用例表完整覆盖上游 ALL_CASES 14 个 spec (bench 对齐口径)."""
    perf_labels = {c["label"] for c in M3_CASES if c.get("perf")}
    upstream = {f"B{c.batch}-Q{c.query}-KV{c.kv}-T{c.topk}-{c.dtype}-{c.layout}"
                for c in ALL_CASES}
    assert upstream <= perf_labels, f"缺上游 spec 镜像: {sorted(upstream - perf_labels)}"


# ---------------------------------------------------------------------------
# 4. NPU 精度
# ---------------------------------------------------------------------------

CORRECTNESS_CASES = [c for c in M3_CASES if not c.get("perf")]


@pytest.mark.parametrize("cfg", CORRECTNESS_CASES, ids=[_case_id(c) for c in CORRECTNESS_CASES])
def test_m3_sparse_gqa_correctness(cfg, npu_device):
    validate_case_cfg(cfg)
    inputs = _inputs_for(cfg, cfg.get("seed", 17))
    max_q = 5 if cfg.get("edge") else max(cfg["queries"])
    launch, max_abs, rel_rms = _run_and_verify(
        inputs, max_q,
        layout=cfg["layout"], mode=cfg.get("mode", "auto"),
        fp8_mode=cfg.get("fp8_mode", "native"),
        check_all=cfg.get("check_all", _IS_EDGE),
    )
    print(f"[correctness] {_case_id(cfg)}: {launch.resolved_mode} "
          f"fp32_max_abs={max_abs:.4g} rel_rms={rel_rms:.4g} PASS")


def test_tile_mode_q4_q8_agree(npu_device):
    """columns<=32 场景强制 tile-q4 / tile-q8 双调度结果一致."""
    inputs = make_inputs([32, 24], [1024, 768], 16, torch.bfloat16, 17)
    outs = {}
    for mode in ("tile-q4", "tile-q8"):
        on_device = board_tensors(inputs, layout="NHD")
        launch, out = bind_board(on_device, max_q=32, cores=_cores(), mode=mode)
        launch()
        torch.npu.synchronize()
        outs[mode] = out.cpu()
    a, b = outs["tile-q4"].float(), outs["tile-q8"].float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    ok = torch.isclose(a, b, rtol=1e-2, atol=1e-2)
    assert bool(ok.all()), f"q4/q8 输出不一致元素 {int((~ok).sum())}"
    print("[correctness] m3gqa_tile-q4-vs-q8: 双调度全量一致 PASS")


def test_dynamic_shape_kernel_cache_reuse(npu_device):
    """动态 shape: 首个组合编译 (miss), 后续不同 batch/q/kv 复用 (hit)."""
    clear_kernel_cache()
    first = make_inputs([16], [256], 16, torch.bfloat16, 17)
    launch1, _, _ = _run_and_verify(first, 16, layout="NHD", check_all=True)
    assert "dyn:miss" in launch1.resolved_mode
    second = make_inputs([48, 32, 24], [1024, 768, 512], 16, torch.bfloat16, 19)
    launch2, _, _ = _run_and_verify(second, 48, layout="NHD", check_all=True)
    assert "dyn:hit" in launch2.resolved_mode
    print("[correctness] m3gqa_dyn-cache: miss -> hit PASS")


def test_fp8_native_vs_bf16cast(npu_device):
    """FP8 双路径 (native FP8 QK GEMM vs 外部 BF16 cast) 输出一致容差."""
    inputs = make_inputs([32], [512], 16, torch.float8_e4m3fn, 17)
    outs = {}
    for fp8_mode in ("native", "bf16-cast"):
        on_device = board_tensors(inputs, layout="NHD")
        launch, out = bind_board(on_device, max_q=32, cores=_cores(), fp8_mode=fp8_mode)
        launch()
        torch.npu.synchronize()
        outs[fp8_mode] = out.cpu().float()
    diff = (outs["native"] - outs["bf16-cast"]).abs().max().item()
    assert diff <= 0.125, f"FP8 双路径差异过大: {diff}"
    print(f"[correctness] m3gqa_fp8-dual-path: max_abs={diff:.4g} PASS")


# ---------------------------------------------------------------------------
# 5. 性能 (上游 14 spec + LARGE 上界; launch 含 compact 调度 kernel)
# ---------------------------------------------------------------------------

PERF_CASES = [c for c in M3_CASES if c.get("perf")]


@pytest.mark.parametrize("cfg", PERF_CASES, ids=[_case_id(c) for c in PERF_CASES])
def test_m3_sparse_gqa_perf(cfg, npu_device):
    validate_case_cfg(cfg)
    if cfg.get("large") and not _IS_LARGE:
        pytest.skip("设置 M3GQA_LARGE=1 启用规格上界性能用例")
    inputs = _inputs_for(cfg, 17)
    max_q = max(cfg["queries"])
    on_device = board_tensors(inputs, layout=cfg["layout"])
    launch, out = bind_board(on_device, max_q, cores=_cores(),
                             fp8_mode=cfg.get("fp8_mode", "native"))
    launch()
    torch.npu.synchronize()
    assert torch.isfinite(out.float()).all()

    us = _rounds_us(lambda: launch())
    flops, nbytes = _flops_bytes(cfg)
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    total_q = sum(cfg["queries"])
    print(f"[perf][tilelang] m3_sparse_gqa_{_case_id(cfg)} "
          f"B={len(cfg['queries'])} Q={cfg['queries'][0]} KV={cfg['kvls'][0]} "
          f"topk={cfg['topk']} {cfg['dtype']}/{cfg['layout']}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s | "
          f"{flops / (us * 1e-6) / 1e12:.1f} TFLOPS | q_rows={total_q}{suffix}")
    del launch, out, on_device
    torch.npu.empty_cache()
    assert us > 0
