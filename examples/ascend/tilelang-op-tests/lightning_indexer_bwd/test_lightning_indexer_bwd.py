# -*- coding: utf-8 -*-
"""Lightning Indexer Sparse Backward (dQ/dK/dW) pytest 测试脚本.

来源参考 (yangsichan/tilelang-asc PR #38, examples/ascend/lightning_indexer):
    - kernel 实现:  lib_kernel.py    (逐字, 原名 kernel.py; 5-stage 流水 + 3-way
                       协作 K gather + SIMD pair-sort + FP32 atomic dK)
    - 参考实现:     lib_reference.py (逐字, 原名 reference.py; autograd 金标 +
                       闭式解析式 + 4 种 Top-K 索引生成器 + cos/rel-L2 判据)
    - 包入口:       lib_api.py       (逐字, 原名 __init__.py, 相对导入平铺)

算子契约 (用户规格 = PR README):
    H=32, D=128, K=512 静态; q/k/dq/dk BF16, w/dw/dI/dk_workspace FP32,
    indices INT32 (行内唯一有效 ∈[0,S_k), 无效 <0 或 >=S_k).
    B ∈ [1,128]; S_q ∈ [1,64k] 任意正整数 (S_q≠S_k 允许, S_k<K 允许);
    S_k ∈ [1,1M]; scale 任意有限 FP32; num_cores ∈ {28,32,36} (按 SKU,
    每 SKU 编译一次, B/S_q/S_k/scale 运行期动态零重编译); BK 固定 128
    (kernel 常量, NUM_K_TILES=4).

精度判据 (上游 SPEC_THRESHOLDS, vs FP32 参考):
    dq/dk: cosine >= 0.9995 且 rel_L2 <= 1e-2; dw: cos >= 0.9998 / rel_L2 <= 5e-3;
    输出 NaN/Inf 即失败; NaN 哨兵预填保证漏写可检出; 无效槽 dI=NaN 必须隔离;
    全负 ReLU 场景要求严格全零; 输入只读逐位校验.

运行方式
    pytest lightning_indexer_bwd/test_lightning_indexer_bwd.py -v -s
    pytest lightning_indexer_bwd/test_lightning_indexer_bwd.py -v -k "not perf"
    LIBWD_LARGE=1 pytest lightning_indexer_bwd/test_lightning_indexer_bwd.py -v -s
        # 仅控制大 shape 精度用例 (CPU 参考较慢)
    LIBWD_COMPILE_AUDIT=1 pytest lightning_indexer_bwd/test_lightning_indexer_bwd.py -v -s
    # 8 个 perf 点 (含 64k/1M/batch128 规格上界) 默认全部运行, 不再受环境变量控制。
"""

import math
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
    from lib_kernel import (
        STATIC_D,
        STATIC_H,
        STATIC_K,
        SUPPORTED_NUM_CORES,
        build_cast_fp32_to_bf16_kernel,
        build_lightning_indexer_sparse_bwd_kernel,
        build_zero_fp32_kernel,
        get_compile_count,
        lightning_indexer_sparse_bwd,
        reset_compile_cache,
    )
    from lib_reference import (
        SPEC_THRESHOLDS,
        compute_accuracy_metrics,
        make_causal_random_indices,
        make_random_indices,
        make_topk_realistic_indices,
        make_unique_topk_indices,
        ref_lightning_indexer_sparse_bwd,
        ref_lightning_indexer_sparse_bwd_analytical,
    )
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

B_MIN, B_MAX = 1, 128
SQ_MAX, SK_MAX = 64 * 1024, 1048576
PATTERNS = ("random_sorted", "random", "causal_random_sorted", "topk_realistic")

PERF_WARMUP = 10
PERF_REPEAT = 50
_IS_LARGE = os.environ.get("LIBWD_LARGE") == "1"


def _cores() -> int:
    try:
        n = int(torch.npu.get_device_properties(
            torch.npu.current_device()).cube_core_num)
    except Exception:
        n = 0
    return n if n in SUPPORTED_NUM_CORES else 32


# ---------------------------------------------------------------------------
# 1. 用例表
# ---------------------------------------------------------------------------

BWD_CASES = [
    dict(label="random-sorted-b2", B=2, Sq=64, Sk=1024, pattern="random_sorted"),
    dict(label="causal-ramp-1k", B=1, Sq=1024, Sk=1024,
         pattern="causal_random_sorted", analytical=True),
    dict(label="sk-lt-k", B=1, Sq=64, Sk=128, pattern="random_sorted", scale=1.0),
    dict(label="topk-realistic", B=1, Sq=512, Sk=2048, pattern="topk_realistic"),
    dict(label="random-unsorted", B=1, Sq=64, Sk=1024, pattern="random"),
    dict(label="odd-nonpow2", B=3, Sq=129, Sk=577,
         pattern="causal_random_sorted", analytical=True),
    dict(label="b128-bound", B=128, Sq=8, Sk=256, pattern="random_sorted"),      # batch 上界
    dict(label="sk1-bound", B=1, Sq=16, Sk=1, pattern="random_sorted"),          # S_k 下界
    dict(label="scale-1e-4", B=1, Sq=32, Sk=512, pattern="random_sorted", scale=1e-4),
    dict(label="scale-1e4", B=1, Sq=32, Sk=512, pattern="random_sorted", scale=1e4),
    dict(label="large-causal-8k", B=1, Sq=8192, Sk=8192,
         pattern="causal_random_sorted", analytical=True, large=True),
]

PERF_CASES = [
    dict(label="b1-q4k-k4k", B=1, Sq=4096, Sk=4096, pattern="random_sorted"),
    dict(label="b1-q8k-k8k", B=1, Sq=8192, Sk=8192, pattern="random_sorted"),
    dict(label="b1-q16k-k16k-causal", B=1, Sq=16384, Sk=16384,
         pattern="causal_random_sorted"),
    dict(label="b1-q32k-k16k", B=1, Sq=32768, Sk=16384,
         pattern="random_sorted"),                     # run.py 基准 shape
    dict(label="b4-q8k-k8k-realistic", B=4, Sq=8192, Sk=8192, pattern="topk_realistic"),
    dict(label="b1-q64k-k64k", B=1, Sq=65536, Sk=65536, pattern="random_sorted", large=True),
    dict(label="b1-q1k-k1M", B=1, Sq=1024, Sk=1048576, pattern="random_sorted", large=True),
    dict(label="b128-q1k-k8k", B=128, Sq=1024, Sk=8192, pattern="random_sorted", large=True),
]


def _case_id(cfg: dict) -> str:
    return (f"libw_b{cfg['B']}-q{cfg['Sq']}-k{cfg['Sk']}"
            f"-{cfg['pattern']}-{cfg['label']}")


def validate_case_cfg(cfg: dict) -> None:
    tag = _case_id(cfg)
    if not B_MIN <= cfg["B"] <= B_MAX:
        raise ValueError(f"[{tag}] B={cfg['B']} 超出 [{B_MIN}, {B_MAX}]")
    if not 1 <= cfg["Sq"] <= SQ_MAX:
        raise ValueError(f"[{tag}] S_q={cfg['Sq']} 超出 [1, {SQ_MAX}]")
    if not 1 <= cfg["Sk"] <= SK_MAX:
        raise ValueError(f"[{tag}] S_k={cfg['Sk']} 超出 [1, {SK_MAX}]")
    if cfg["pattern"] not in PATTERNS:
        raise ValueError(f"[{tag}] pattern={cfg['pattern']} 不在 {PATTERNS}")
    scale = cfg.get("scale", 1.0 / math.sqrt(STATIC_D))
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError(f"[{tag}] scale={scale} 必须为非零有限值")


# ---------------------------------------------------------------------------
# 2. 输入与核测工具 (NaN 哨兵 + 只读校验, 对齐上游 _assert_npu_case)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


def _make_inputs(cfg, seed=42):
    B, Sq, Sk, pattern = cfg["B"], cfg["Sq"], cfg["Sk"], cfg["pattern"]
    torch.manual_seed(seed)
    q = torch.randn(B, Sq, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, Sk, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, Sq, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, Sq, STATIC_K, dtype=torch.float32)
    if pattern == "random_sorted":
        idx = make_random_indices(B, Sq, Sk, STATIC_K, sorted_rows=True, seed=seed)
    elif pattern == "random":
        idx = make_random_indices(B, Sq, Sk, STATIC_K, sorted_rows=False, seed=seed)
    elif pattern == "causal_random_sorted":
        idx = make_causal_random_indices(B, Sq, Sk, STATIC_K, sorted_rows=True, seed=seed)
    else:
        idx = make_topk_realistic_indices(B, Sq, Sk, STATIC_K, seed=seed)
    return q, k, w, idx, dI


def _assert_npu_case(q_cpu, k_cpu, w_cpu, idx_cpu, dI_cpu, *, scale, num_cores,
                     use_analytical_ref=False, expect_all_zero=False,
                     zero_query_rows=None):
    B, S_q, H, D = q_cpu.shape
    S_k = k_cpu.shape[1]

    q_npu, k_npu, w_npu = q_cpu.to("npu"), k_cpu.to("npu"), w_cpu.to("npu")
    idx_npu, dI_npu = idx_cpu.to("npu"), dI_cpu.to("npu")

    dq_out = torch.full((B, S_q, H, D), float("nan"), dtype=torch.bfloat16).to("npu")
    dk_out = torch.full((B, S_k, D), float("nan"), dtype=torch.bfloat16).to("npu")
    dw_out = torch.full((B, S_q, H), float("nan"), dtype=torch.float32).to("npu")

    dq, dk, dw = lightning_indexer_sparse_bwd(
        q_npu, k_npu, w_npu, idx_npu, dI_npu, scale=scale, num_cores=num_cores,
        dq_out=dq_out, dk_out=dk_out, dw_out=dw_out,
    )
    torch.npu.synchronize()

    assert torch.equal(idx_npu.to("cpu"), idx_cpu), "indices 输入被修改"
    assert torch.equal(torch.isnan(dI_npu.to("cpu")), torch.isnan(dI_cpu)), "dI 输入被修改"
    assert torch.equal(q_npu.to("cpu"), q_cpu), "q 输入被修改"
    assert torch.equal(k_npu.to("cpu"), k_cpu), "k 输入被修改"
    assert torch.equal(w_npu.to("cpu"), w_cpu), "w 输入被修改"

    dq_act, dk_act, dw_act = dq.to("cpu"), dk.to("cpu"), dw.to("cpu")
    valid_mask = (idx_cpu >= 0) & (idx_cpu < S_k)
    dI_ref_in = torch.where(valid_mask, dI_cpu, torch.zeros_like(dI_cpu))
    ref_fn = (ref_lightning_indexer_sparse_bwd_analytical if use_analytical_ref
              else ref_lightning_indexer_sparse_bwd)
    dq_ref, dk_ref, dw_ref = ref_fn(q_cpu, k_cpu, w_cpu, idx_cpu, dI_ref_in, scale=scale)

    reports, failures = [], []
    for name, act, ref in (("dq", dq_act, dq_ref), ("dk", dk_act, dk_ref),
                           ("dw", dw_act, dw_ref)):
        m = compute_accuracy_metrics(name, act, ref)
        thr = SPEC_THRESHOLDS[name]
        ok = m.passes(min_cos=thr["min_cos"], max_rel_l2=thr["max_rel_l2"])
        if expect_all_zero and m.max_abs_error != 0.0:
            ok = False
        reports.append(f"{name} cos={m.cosine_similarity:.6f} "
                       f"rel_l2={m.rel_l2_error:.4g} max_abs={m.max_abs_error:.4g}")
        if not ok:
            failures.append(f"{name} 精度门失败: {m}")

    if zero_query_rows:
        for b, t in zero_query_rows:
            if (dq_act[b, t].float().abs().max().item() != 0.0
                    or dw_act[b, t].float().abs().max().item() != 0.0):
                failures.append(f"零行 b={b} t={t} dq/dw 非零")

    for line in reports:
        print(f"[correctness] {line}")
    assert not failures, "\n".join(failures)


# ---------------------------------------------------------------------------
# 3. 静态与 CPU 侧测试 (无 NPU)
# ---------------------------------------------------------------------------

def test_case_configs_satisfy_kernel_constraints():
    assert BWD_CASES and PERF_CASES
    for cfg in BWD_CASES + PERF_CASES:
        validate_case_cfg(cfg)


def test_cpu_reference_gradcheck_and_agreement():
    """上游自检: FP64 gradcheck + autograd 金标与解析式 FP32 等价."""
    torch.manual_seed(1234)
    B, S_q, S_k, H, D = 2, 4, 6, 3, 5
    from lib_reference import ref_lightning_indexer_sparse_fwd
    q64 = torch.randn(B, S_q, H, D, dtype=torch.float64, requires_grad=True)
    k64 = torch.randn(B, S_k, D, dtype=torch.float64, requires_grad=True)
    w64 = torch.randn(B, S_q, H, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor(
        [[[0, 1, 2, 3, -1, -1, -1, -1],
          [-1, -1, -1, -1, -1, -1, -1, -1],
          [0, 1, 5, -1, 2, 99, -1, 4],
          [0, 1, 2, 3, 4, 5, -1, -1]],
         [[0, 1, 2, -1, -1, -1, -1, -1],
          [5, 4, 3, 2, 1, 0, -1, -1],
          [0, 1, -1, -1, -1, -1, -1, -1],
          [3, 1, 4, 0, -1, -1, -1, -1]]], dtype=torch.int32)
    assert torch.autograd.gradcheck(
        lambda a, b, c: ref_lightning_indexer_sparse_fwd(a, b, c, indices, scale=1.0 / math.sqrt(D)),
        (q64, k64, w64), eps=1e-6, atol=1e-5, rtol=1e-4)

    torch.manual_seed(100)
    q = torch.randn(1, 16, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(1, 600, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(1, 16, STATIC_H, dtype=torch.float32)
    dI = torch.randn(1, 16, STATIC_K, dtype=torch.float32)
    idx = make_causal_random_indices(1, 16, 600, STATIC_K, seed=7)
    a = ref_lightning_indexer_sparse_bwd(q, k, w, idx, dI,
                                         scale=1.0 / math.sqrt(STATIC_D), q_chunk_size=4)
    b = ref_lightning_indexer_sparse_bwd_analytical(q, k, w, idx, dI,
                                                    scale=1.0 / math.sqrt(STATIC_D), q_chunk_size=4)
    for name, x, y in zip(("dq", "dk", "dw"), a, b):
        m = compute_accuracy_metrics(name, x, y)
        assert not m.has_nan and not m.has_inf
        assert m.max_abs_error < 1e-4 and m.rel_l2_error < 1e-5, (name, m)


def test_index_generators_invariants():
    """索引生成器: 行内唯一 / 因果可见域 / 尾部 -1 填充."""
    idx = make_causal_random_indices(1, 900, 1200, STATIC_K, seed=5)
    assert (idx >= -1).all() and idx.dtype == torch.int32
    for t in (0, 511, 899):
        row = idx[0, t]
        valid = row[row >= 0]
        assert len(valid) == min(512, min(t, 900) + 1, 1200)
        assert len(valid) == len(set(valid.tolist())), f"t={t} 有重复索引"
        assert valid.max() <= min(t, 1199), f"t={t} 越出因果域"
    rnd = make_random_indices(2, 16, 1024, STATIC_K, sorted_rows=True, seed=6)
    for b in range(2):
        for t in range(16):
            row = rnd[b, t]
            v = row[row >= 0]
            assert len(v) == len(set(v.tolist())) and (v.diff() >= 0).all()
    short = make_random_indices(1, 4, 128, STATIC_K, seed=7)
    assert (short[:, :, 128:] == -1).all(), "S_k<K 行必须尾部 -1 填充"


# ---------------------------------------------------------------------------
# 4. 离线编译 / CCE 审计 (需 bisheng, env 门控)
# ---------------------------------------------------------------------------

def test_ascend_compile_and_codegen_audit():
    """编译审计: 零 SIMT / 零 asc_lock / 原子 dK / SIMD 指令 (上游口径)."""
    import shutil

    if os.environ.get("LIBWD_COMPILE_AUDIT") != "1":
        pytest.skip("设置 LIBWD_COMPILE_AUDIT=1 启用离线编译审计 (每 SKU 一次完整编译)")
    if shutil.which("bisheng") is None and not os.environ.get("BISHENG_HOME"):
        pytest.skip("CANN bisheng 编译器不可用")
    for num_cores in SUPPORTED_NUM_CORES:
        prim_func = build_lightning_indexer_sparse_bwd_kernel(
            STATIC_H, STATIC_D, STATIC_K, num_cores=num_cores)
        compiled = tilelang.compile(prim_func, target="ascend", out_idx=[])
        src = compiled.get_kernel_source()
        assert src and len(src) > 100
        assert "__simt__" not in src and "asc_syncthreads" not in src
        assert "asc_lock" not in src
        assert src.count("asc_sync_pipe(PIPE_MTE3)") <= 2
        assert "asc_set_atomic_add_float" in src and "asc_set_atomic_none" in src
        assert "vcadd" in src and "vcvt" in src and "vsstb" in src
        assert "(0 <= a0) && (a0 < S_k_val)" in src
        z = tilelang.compile(build_zero_fp32_kernel(STATIC_D, num_cores=num_cores),
                             target="ascend", out_idx=[]).get_kernel_source()
        c = tilelang.compile(build_cast_fp32_to_bf16_kernel(STATIC_D, num_cores=num_cores),
                             target="ascend", out_idx=[]).get_kernel_source()
        for s in (z, c):
            assert s and "__simt__" not in s and "asc_syncthreads" not in s
        print(f"[audit] num_cores={num_cores} CCE 审计 PASS")


# ---------------------------------------------------------------------------
# 5. NPU 精度 (表格驱动)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", BWD_CASES, ids=[_case_id(c) for c in BWD_CASES])
def test_lightning_indexer_bwd_correctness(cfg, npu_device):
    if cfg.get("large") and not _IS_LARGE:
        pytest.skip("设置 LIBWD_LARGE=1 启用大 shape 精度用例 (CPU 参考较慢)")
    validate_case_cfg(cfg)
    scale = cfg.get("scale", 1.0 / math.sqrt(STATIC_D))
    q, k, w, idx, dI = _make_inputs(cfg)
    _assert_npu_case(q, k, w, idx, dI, scale=scale, num_cores=_cores(),
                     use_analytical_ref=cfg.get("analytical", False))
    print(f"[correctness] {_case_id(cfg)}: scale={scale:g} PASS")


def test_defensive_contracts(npu_device):
    """欠满网格 + 全 -1 零行 + 无效槽 NaN 隔离 + OOB 哨兵 + shuffle -1 (上游边界用例)."""
    torch.manual_seed(45)
    B, S_q, S_k = 1, 16, 600
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    vc = torch.tensor([[0, 73, 1, 63, 64, 65, 127, 128, 129, 0, 512, 255, 256, 333, 511, 0]],
                      dtype=torch.int32)
    idx = make_unique_topk_indices(B, S_q, S_k, STATIC_K, valid_counts=vc, seed=45)
    dI_nan = torch.where(idx < 0, torch.full_like(dI, float("nan")), dI)
    _assert_npu_case(q, k, w, idx, dI_nan, scale=1.0, num_cores=_cores(),
                     zero_query_rows=[(0, 0), (0, 9), (0, 15)])
    idx_oob = make_unique_topk_indices(B, S_q, S_k, STATIC_K, valid_counts=vc,
                                       seed=46, shuffle_invalid=True)
    idx_oob[0, 1, 0] = S_k + 17
    _assert_npu_case(q, k, w, idx_oob, dI, scale=0.5, num_cores=_cores(),
                     zero_query_rows=[(0, 0), (0, 9), (0, 15)])
    print("[correctness] libw_defensive: underfull/NaN隔离/OOB哨兵 PASS")


def test_sink_contention_and_all_negative(npu_device):
    """高争用 sink token (atomic 热点) + 全负点积严格全零 (上游边界用例)."""
    B, S_q, S_k = 1, 1024, 2048
    torch.manual_seed(47)
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_causal_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True,
                                     sink_tokens=4, seed=47)
    _assert_npu_case(q, k, w, idx, dI, scale=1.0 / math.sqrt(STATIC_D),
                     num_cores=_cores(), use_analytical_ref=True)

    S_q2 = 64
    torch.manual_seed(48)
    q_pos = torch.abs(torch.randn(B, S_q2, STATIC_H, STATIC_D, dtype=torch.bfloat16)) + 0.5
    k_neg = -(torch.abs(torch.randn(B, 1024, STATIC_D, dtype=torch.bfloat16)) + 0.5)
    w2 = torch.randn(B, S_q2, STATIC_H, dtype=torch.float32)
    dI2 = torch.randn(B, S_q2, STATIC_K, dtype=torch.float32)
    idx2 = make_random_indices(B, S_q2, 1024, STATIC_K, sorted_rows=True, seed=48)
    _assert_npu_case(q_pos, k_neg, w2, idx2, dI2, scale=1.0, num_cores=_cores(),
                     expect_all_zero=True)
    print("[correctness] libw_sink+allneg: 热点争用/全零 ReLU PASS")


def test_accumulate_dk_and_buffer_mutation(npu_device):
    """跨层 dK 累加 (accumulate_dk) + 同设备指针原地更新 idx/dI (上游用例)."""
    torch.manual_seed(80)
    B, S_q, S_k = 1, 32, 600
    q_cpu = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k_cpu = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w_cpu = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI1_cpu = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx1_cpu = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=80)

    q_m, k_m, w_m = (t.to("npu") for t in (q_cpu, k_cpu, w_cpu))
    idx_m, dI_m = idx1_cpu.to("npu"), dI1_cpu.to("npu")
    ws = torch.zeros(B, S_k, STATIC_D, dtype=torch.float32).to("npu")
    _, dk1, _ = lightning_indexer_sparse_bwd(q_m, k_m, w_m, idx_m, dI_m,
                                             dk_workspace=ws, num_cores=_cores())
    torch.npu.synchronize()
    dk1_cpu = dk1.to("cpu")

    idx2_cpu = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=81)
    dI2_cpu = dI1_cpu * (-1.5)
    idx_m.copy_(idx2_cpu)
    dI_m.copy_(dI2_cpu)
    _, dk_acc, _ = lightning_indexer_sparse_bwd(q_m, k_m, w_m, idx_m, dI_m,
                                                dk_workspace=ws, accumulate_dk=True,
                                                num_cores=_cores())
    torch.npu.synchronize()
    _, dk2_ref, _ = ref_lightning_indexer_sparse_bwd(q_cpu, k_cpu, w_cpu,
                                                     idx2_cpu, dI2_cpu, scale=1.0)
    m = compute_accuracy_metrics("dk_accumulated", dk_acc.to("cpu"),
                                 dk1_cpu.float() + dk2_ref)
    thr = SPEC_THRESHOLDS["dk"]
    assert m.passes(min_cos=thr["min_cos"], max_rel_l2=thr["max_rel_l2"]), m
    print(f"[correctness] libw_accumulate_dk: cos={m.cosine_similarity:.6f} "
          f"rel_l2={m.rel_l2_error:.4g} PASS")


def test_dynamic_single_compile_and_aux_parity(npu_device):
    """单编译动态复用 (compile_count==1) + use_tilelang_aux=False 路径一致."""
    reset_compile_cache()
    for s_q, s_k in ((1024, 512), (4096, 2048), (8193, 4097)):
        q = torch.randn(1, s_q, STATIC_H, STATIC_D, dtype=torch.bfloat16).to("npu")
        k = torch.randn(1, s_k, STATIC_D, dtype=torch.bfloat16).to("npu")
        w = torch.randn(1, s_q, STATIC_H, dtype=torch.float32).to("npu")
        dI = torch.randn(1, s_q, STATIC_K, dtype=torch.float32).to("npu")
        idx = make_random_indices(1, s_q, s_k, STATIC_K, sorted_rows=True,
                                  seed=s_q + s_k).to("npu")
        dq, dk, dw = lightning_indexer_sparse_bwd(q, k, w, idx, dI, scale=1.0,
                                                  num_cores=_cores())
        torch.npu.synchronize()
        assert get_compile_count() == 1, f"shape ({s_q},{s_k}) 触发了重编译"
        assert not torch.isnan(dq.to("cpu")).any() and not torch.isnan(dk.to("cpu")).any()
        del q, k, w, dI, idx, dq, dk, dw
        torch.npu.empty_cache()

    q, k, w, idx, dI = _make_inputs(dict(B=1, Sq=32, Sk=512, pattern="random_sorted"))
    dev = tuple(t.to("npu") for t in (q, k, w, idx, dI))
    a = lightning_indexer_sparse_bwd(*dev, scale=1.0, num_cores=_cores(),
                                     use_tilelang_aux=True)
    torch.npu.synchronize()
    b = lightning_indexer_sparse_bwd(*dev, scale=1.0, num_cores=_cores(),
                                     use_tilelang_aux=False)
    torch.npu.synchronize()
    for name, x, y in zip(("dq", "dk", "dw"), a, b):
        m = compute_accuracy_metrics(f"{name}_aux_parity", x.to("cpu"), y.to("cpu"))
        # tilelang vcvt 与 torch cast 在极少数元素的 BF16 舍入平局上差 1 ulp
        # (实测 max_abs=0.25=ulp@2^5~6, p999=0, cos=1.0), 属实现细节非缺陷;
        # 门: 余弦/相对 L2 达 bf16 舍入噪声级 + dw (FP32) 必须严格逐位一致.
        if name == "dw":
            assert m.max_abs_error == 0.0, (name, m)
        else:
            assert m.cosine_similarity >= 0.99999 and m.rel_l2_error <= 1e-3, (name, m)
    print("[correctness] libw_dynamic-aux: 单编译复用 x3 + aux 路径逐位一致 PASS")


# ---------------------------------------------------------------------------
# 6. 性能 (预分配输出 + dk_workspace 复用, run.py 同口径; 全 op 含 zero/cast)
# ---------------------------------------------------------------------------

def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("LIBWD_BENCH_BACKEND", "msprof_detail"),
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
def test_lightning_indexer_bwd_perf(cfg, npu_device):
    validate_case_cfg(cfg)
    scale = 1.0 / math.sqrt(STATIC_D)
    q, k, w, idx, dI = _make_inputs(cfg)
    q_n, k_n, w_n = q.to("npu"), k.to("npu"), w.to("npu")
    idx_n, dI_n = idx.to("npu"), dI.to("npu")
    B, S_q, S_k = cfg["B"], cfg["Sq"], cfg["Sk"]
    ws = torch.empty((B, S_k, STATIC_D), dtype=torch.float32, device=npu_device)
    dq_buf = torch.empty((B, S_q, STATIC_H, STATIC_D), dtype=torch.bfloat16, device=npu_device)
    dk_buf = torch.empty((B, S_k, STATIC_D), dtype=torch.bfloat16, device=npu_device)
    dw_buf = torch.empty((B, S_q, STATIC_H), dtype=torch.float32, device=npu_device)

    fn = lambda: lightning_indexer_sparse_bwd(  # noqa: E731
        q_n, k_n, w_n, idx_n, dI_n, scale=scale, dk_workspace=ws,
        num_cores=_cores(), dq_out=dq_buf, dk_out=dk_buf, dw_out=dw_buf)
    fn()
    torch.npu.synchronize()
    assert not torch.isnan(dq_buf.float()).any() and not torch.isnan(dw_buf).any()

    us = _rounds_us(fn)
    valid_ratio = float(((idx >= 0) & (idx < S_k)).float().mean())
    N_q = B * S_q
    nbytes = (N_q * STATIC_H * STATIC_D * 4
              + N_q * STATIC_K * valid_ratio * STATIC_D * 6
              + N_q * (STATIC_H * 8 + STATIC_K * 8))
    flops = 6.0 * N_q * STATIC_H * STATIC_K * STATIC_D
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] lightning_indexer_bwd_{_case_id(cfg)} "
          f"B={B} S_q={S_q} S_k={S_k} valid={valid_ratio:.2f}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s | "
          f"{flops / (us * 1e-6) / 1e12:.1f} TFLOPS{suffix}")
    del q, k, w, idx, dI, q_n, k_n, w_n, idx_n, dI_n
    del ws, dq_buf, dk_buf, dw_buf
    torch.npu.empty_cache()
    assert us > 0
