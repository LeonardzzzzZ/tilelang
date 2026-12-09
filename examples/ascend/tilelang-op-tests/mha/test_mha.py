# -*- coding: utf-8 -*-
"""MHA (Multi-Head Attention) 算子 pytest 测试脚本 (自包含, 不依赖原测试工程).

来源参考 (yangsichan/tilelang-asc PR #42, commit 2b8f419, core_mha.py; 前身
DenseMHAFwdOp 的源实现):
    - kernel 实现:   examples/ascend/flash_attention/core_mha.py      (flash_attention_fwd)
    - 封装与合并:    examples/ascend/flash_attention/example_mha.py   (_merge_partials / compile_mha)
    仓库地址: https://github.com/zhangwenhao91/tilelang-asc/tree/e848d86d1d6ff5431d25c2c1d169963a957511d6/examples/ascend/flash_attention/
    前身 PR:     https://github.com/yyttt6/TileOPs/pull/157 (zhangwenhao91 e848d86)
    PR:         https://github.com/yangsichan/tilelang-asc/pull/42

说明
    O = softmax(Q @ K^T / sqrt(D)) @ V, Q/K/V: [seq, D]。
    2026-12-09 kernel 升级为 PR #42 (query-lanes + return_lse, 见 PR #157 前身):
    - 转置 score GEMM: K 流式进 L0A, Q 驻留 L0B, L0C 产 [key, query] 块;
    - query-lane online softmax (转置布局按 key 行 / query lane 列规约);
    - 紧凑 NZ 概率存储 (vsstb 直写, PV GEMM 无转换消费);
    - 不平衡 query 网格 split-KV: (M tiles × KV blocks) 任务均分到
      cube_core_num 核, 部分输出 + LSE 由 _merge_partials 加权合并
      (运行时自动判定: q_tiles > cores 且不整除且 kv_len > 256);
    - 静态 q_len 允许非 128 对齐 (GM 尾部 clamp + L1 零填充), 动态
      T.dynamic 一次编译多 shape 复用不变; kv_len 仍要求 128 对齐;
    - [编译标志] TL_DEVICE_COMPILE_FLAGS: ["-fno-jump-tables"] (PR 6af01a1
      口径, forward/merge 共用): stages=2 流水线下生成的 jump table 标量跳转
      在本环境 aicore 崩溃, 禁用后正常; kernel 本体与上游 100% 逐字一致。

运行环境
    - Ascend NPU 服务器: CANN + torch_npu + tilelang (tilelang.ascend)
    - 实际测试卡为 28 个 cube 核心
    - 建议配合 TILELANG_DISABLE_CACHE=1 保证每次重新编译 (可选)

运行方式
    pytest mha/test_mha.py -v -s                 # 全部用例 (correctness + perf)
    pytest mha/test_mha.py -v -k "not perf"      # 跳过性能用例
    pytest mha/test_mha.py -v -k "dyn"           # 只跑动态 shape 用例
    pytest mha/test_mha.py -v -k "q4097"         # 按 case id / shape 过滤

kernel 约束 (不满足会在用例表中直接报错)
    1. D 固定为 128 (SIMD softmax NZ 打包路径限制);
    2. kv_len 必须为正且能被 block_kv = 128 整除 (动态/静态均要求);
    3. q_len 仅要求为正: 静态编译允许非 128 对齐 (clamp + 零填充, 上游
       新能力); 本测试规格仍约定非对齐 sq 由动态路径承载 (对齐 PR
       DenseMHAFwdOp 运行时策略: q%128!=0 走动态编译);
    4. num_blocks 显式指定时: 非 split 路径要求静态 q_len 且 M tiles
       (ceil(q_len/128)) 整除; split-KV 路径允许不整除 (kernel 内判定);
       默认 None = 运行时取 cube_core_num;
    5. 输入 dtype 固定 bfloat16 (fp32 累加); out_dtype 支持
       float32 (PR DenseMHAFwdOp 口径, split 路径仅支持) /
       bfloat16 / float16 (仅 direct 路径)。

测试规格 (通过用例默认值承载, 需变更时在单个 case 中显式指定):
    dtype = bfloat16, out_dtype = float32 (fork MHA 口径),
    精度容差 atol = rtol = 5e-2 (MHA 规格, 对齐 fork test_mha 的 rel<0.05 判据口径)。

环境变量
    MHA_BENCH_BACKEND    性能计时 backend, 默认 msprof_detail, 可换 wall 等
    MHA_BENCH_TORCH      性能用例是否附带 torch SDPA 基准, 默认 1 (开启)

shape 泛化用例表 (MHA_CASES) 按用户规格覆盖:
    num_heads=1 (静态), head_dim=128 (静态), scaling=0.0884 (≈1/sqrt(128), kernel 默认),
    causal 无 (全量双向注意力), dropout=0; sq ∈ [128, 64k], T ∈ [128, 64k] 且
    T%128==0; Q/K/V BF16 [sq|T, 128], O FP32 [sq, 128]。
    "sq/T 动态" 指 shape 为变维度: 静态编译的对齐点 (q_len%128==0) 与动态编译
    (T.dynamic 一次编译多 shape 复用) 均在规格内; 非对齐 sq 仅由动态路径承载。
"""

import math
import os
import statistics
import sys
from dataclasses import dataclass
from functools import lru_cache

import pytest

try:
    import torch
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S
    from tilelang.layout import make_ascend_compact_nz_layout
    from tilelang.profiler import do_bench
except ImportError as exc:  # pragma: no cover - 仅在依赖缺失的环境触发
    pytest.skip(f"缺少运行依赖 (tilelang / torch), 跳过 MHA 测试: {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. Kernel 实现
#    逐字复制自 zhangwenhao91/TileOPs PR #157 (feat/ascend/dense-mha,
#    _mha_query_lanes.py, = zhangwenhao91/tilelang-asc core_mha.py @ e848d86
#    = DenseMHAFwdOp 源), 包括 FwdTiling 与 flash_attention_fwd
#    (query-lanes 版: 转置 score GEMM + Q 驻留 L0B + split_kv 部分输出路径)。
#    kernel 本体与上游 100% 逐字一致 (num_stages=2, versions=2 原样);
#    stages=2 生成的 jump table 标量指令在本环境 aicore 崩溃 (bisect 复现,
#    AIC "scalar instruction is abnormal"), 上游 PR 后续 commit (6af01a1)
#    以 TL_DEVICE_COMPILE_FLAGS: ["-fno-jump-tables"] 根治 —— 见 Section 2
#    compile_mha 的 pass_configs。如需同步上游 kernel 更新, 整段替换本节即可。
#    注意: 与 gqa/test_gqa.py 中的 kernel 是不同版本 (GQA 是 Q@K^T 朝向的
#    旧 SIMD softmax-packing 路径), 勿混用。
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FwdTiling:
    block_q: int = 128
    block_kv: int = 128
    num_stages: int = 2


def flash_attention_fwd(
    q_len,
    kv_len,
    head_dim=128,
    *,
    out_dtype="bfloat16",
    softmax_scale=None,
    num_blocks=None,
    tiling=None,
    return_lse=False,
    split_kv=False,
):
    tiling = tiling or FwdTiling()

    # Expand config into compile-time local scalars so the hygienic T.macro
    # definitions below capture plain values, not dataclass attribute reads.
    BR = tiling.block_q
    BC = tiling.block_kv
    PIPELINE_STAGES = tiling.num_stages
    ROWS = BR // 2
    VL = 64  # Ascend fp32 SIMD lane count
    D = head_dim
    dtype = "bfloat16"
    accum_dtype = "float32"
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)

    # Implementation constraints of the SIMD softmax-packing path. These are
    # real limits of the current kernel, not tunables — validate explicitly
    # rather than advertise flexibility the code does not have.
    assert head_dim == 128, "The SIMD packing path requires head_dim == 128."
    assert BR == BC == 2 * VL
    if isinstance(q_len, int):
        assert q_len > 0 and q_len % BR == 0
    if isinstance(kv_len, int):
        assert kv_len > 0 and kv_len % BC == 0

    # Ascend copies clamp GM tails and zero-pad partial L1 tiles.
    NUM_M_TILES = (q_len + BR - 1) // BR
    NUM_KV_BLOCKS = kv_len // BC
    if num_blocks is None:
        NUM_BLOCKS = NUM_M_TILES
        M_TILES_PER_BLOCK = 1
    else:
        NUM_BLOCKS = num_blocks
        assert NUM_BLOCKS > 0
        if not split_kv and isinstance(q_len, int):
            assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."
        M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS

    is_cast_out = out_dtype != accum_dtype
    assert out_dtype in (accum_dtype, "bfloat16", "float16"), (
        f"out_dtype must be {accum_dtype} (no cast) or a 16-bit type (bfloat16/float16); got {out_dtype!r}."
    )

    assert math.isfinite(scale) and scale > 0
    if split_kv:
        assert num_blocks is not None and not is_cast_out

    # -- shared T.macros (capture the compile-time locals above) -------------

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        with T.SimdVF(latency=318):
            rescale_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                alpha = S.vld(alpha_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    prev = S.vld(O_ub[i, c], "NORM")
                    cur = S.vld(O_tmp_ub[i, c], "NORM")
                    updated = S.vadd(S.vmul(alpha, prev, rescale_mask), cur, rescale_mask)
                    S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")

    @T.macro
    def kv_query_lanes(
        kv,
        K,
        V,
        K_shared,
        V_shared,
        P_shared,
        k_l0a,
        q_l0b,
        pv_a_l0,
        pv_b_l0,
        qk_acc_l0c,
        pv_acc_l0c,
        S_ub,
        P_nz_ub,
        O_tmp_ub,
        O_ub,
        m_ub,
        l_ub,
        alpha_ub,
    ):
        T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared)
        T.copy(K_shared, k_l0a)
        T.gemm(k_l0a, q_l0b, qk_acc_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(qk_acc_l0c, S_ub, unit_flag_ctrl=3)

        with T.SimdVF(latency=1000):
            mask = S.pset(32, "PAT_ALL")
            previous_max = S.vld(m_ub[0], "NORM")
            packed_mask = S.pset(16, "PAT_VL64")
            probability_ptr = S.make_ubuf_ptr(T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS), "bfloat16")
            maximum = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                maximum[i] = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    score = S.vld(S_ub[j + i, 0], "NORM")
                    maximum[i] = S.vmax(maximum[i], score, mask)
            maximum01 = S.vmax(maximum[0], maximum[1], mask)
            maximum23 = S.vmax(maximum[2], maximum[3], mask)
            scaled_max = S.vmuls(S.vmax(maximum01, maximum23, mask), T.float32(scale), mask)
            next_max = S.vmax(previous_max, scaled_max, mask)
            alpha = S.vexpdif(previous_max, next_max, mask)
            S.vsts(m_ub[0], next_max, mask, "NORM_B32")
            S.vsts(alpha_ub[0], alpha, mask, "NORM_B32")
            sums = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                sums[i] = S.vdup(T.float32(0), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    value = S.vmuls(S.vld(S_ub[j + i, 0], "NORM"), T.float32(scale), mask)
                    probability = S.vexpdif(value, next_max, mask)
                    sums[i] = S.vadd(sums[i], probability, mask)
                    cast = S.vcvt(probability, "bfloat16", mask, part=0)
                    packed_bits = S.vpack(T.reinterpret(cast, "uint32x64"), part=0)
                    probability_ptr = S.vsstb(
                        T.reinterpret(packed_bits, "bfloat16x128"),
                        probability_ptr,
                        T.int32(BC + 1 << 16 | 1),
                        packed_mask,
                        update=True,
                    )
            sum01 = S.vadd(sums[0], sums[1], mask)
            sum23 = S.vadd(sums[2], sums[3], mask)
            block_sum = S.vadd(sum01, sum23, mask)
            denominator = S.alloc_var(accum_dtype)
            denominator = S.vld(l_ub[0], "NORM")
            S.vmadd(denominator, alpha, block_sum, mask)
            S.vsts(l_ub[0], denominator, mask, "NORM_B32")

        T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared)
        T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared)
        T.copy(P_shared, pv_a_l0)
        T.copy(V_shared, pv_b_l0)
        T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_A=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(pv_acc_l0c, O_tmp_ub, unit_flag_ctrl=3)
        accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def init_m_l(m_ub, l_ub):
        with T.SimdVF(latency=400):
            init_mask = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)
            initial_m = S.vdup(-T.infinity(accum_dtype), accum_dtype, init_mask)
            S.vsts(l_ub[0], zero, init_mask, "NORM_B32")
            S.vsts(m_ub[0], initial_m, init_mask, "NORM_B32")

    @T.macro
    def clear_O_ub(O_ub):
        with T.SimdVF(latency=142):
            clear_mask = S.pset(32, "PAT_ALL")
            output_zero = S.vdup(T.float32(0.0), accum_dtype, clear_mask)
            for i in range(ROWS):
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], output_zero, clear_mask, "NORM_B32")

    @T.macro
    def finalize_fp32(mt, O, O_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def finalize_cast(mt, O, O_ub, O_cast_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        with T.SimdVF(latency=193):
            cast_full = S.pset(32, "PAT_ALL")
            for r in range(ROWS):
                for c in range(0, D, VL):
                    ob = S.vcvt(S.vld(O_ub[r, c], "NORM"), out_dtype, cast_full)
                    S.vsts(O_cast_ub[r, c], ob, cast_full, "PK_B32")
        T.dual_copy(O_cast_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def store_lse(mt, LSE, m_ub, l_ub, lse_ub):
        with T.SimdVF(latency=256):
            lse_mask = S.pset(32, "PAT_ALL")
            lse = S.vadd(S.vln(S.vld(l_ub[0], "NORM"), lse_mask), S.vld(m_ub[0], "NORM"), lse_mask)
            S.vsts(lse_ub[0], lse, lse_mask, "NORM_B32")
        T.dual_copy(lse_ub[0:ROWS], LSE[mt * BR : (mt + 1) * BR])

    TOTAL_TASKS = NUM_M_TILES * NUM_KV_BLOCKS
    PARTIAL_ROWS = (NUM_M_TILES + NUM_BLOCKS - 1) * BR
    if split_kv:
        PARTIAL_SLOTS = T.ceildiv(T.ceildiv(TOTAL_TASKS, NUM_BLOCKS), NUM_KV_BLOCKS) + 1

    @T.macro
    def forward(Q, K, V, O, LSE):
        with T.Kernel(NUM_BLOCKS) as bx:
            Q_shared = T.alloc_l1((BR, D), dtype)
            K_shared = T.alloc_l1((BC, D), dtype)
            V_shared = T.alloc_l1((BC, D), dtype)
            P_shared = T.alloc_l1((BC, BR), dtype)

            qk_a_l0 = T.alloc_l0a((BC, D), dtype)
            qk_b_l0 = T.alloc_l0b((BR, D), dtype)
            pv_a_l0 = T.alloc_l0a((BC, BR), dtype)
            pv_b_l0 = T.alloc_l0b((BC, D), dtype)
            qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)
            pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)

            S_ub = T.alloc_shared((BC, ROWS), accum_dtype)
            P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)
            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
            O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
            O_ub = T.alloc_shared((ROWS, D), accum_dtype)
            m_ub = T.alloc_shared((ROWS,), accum_dtype)
            l_ub = T.alloc_shared((ROWS,), accum_dtype)
            alpha_ub = T.alloc_shared((ROWS,), accum_dtype)
            if split_kv or return_lse:
                lse_ub = T.alloc_shared((ROWS,), accum_dtype)
            T.annotate_buffer_versions(
                {
                    K_shared: 2,
                    V_shared: 2,
                    qk_acc_l0c: 2,
                    pv_acc_l0c: 2,
                    S_ub: 2,
                    P_nz_ub: 2,
                    alpha_ub: 3,
                    O_tmp_ub: 2,
                }
            )

            if split_kv:
                flat_begin = bx * TOTAL_TASKS // NUM_BLOCKS
                flat_end = (bx + 1) * TOTAL_TASKS // NUM_BLOCKS
                first_tile = flat_begin // NUM_KV_BLOCKS
                tile_count = PARTIAL_SLOTS
            else:
                first_tile = bx * M_TILES_PER_BLOCK
                tile_count = M_TILES_PER_BLOCK

            for local_mt in T.serial(tile_count):
                mt = first_tile + local_mt
                if split_kv:
                    kv_begin = T.max(flat_begin - mt * NUM_KV_BLOCKS, 0)
                    kv_end = T.min(flat_end - mt * NUM_KV_BLOCKS, NUM_KV_BLOCKS)
                else:
                    kv_begin = 0
                    kv_end = NUM_KV_BLOCKS
                if not split_kv or kv_begin < kv_end:
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])

                    T.copy(Q_shared, qk_b_l0)

                    init_m_l(m_ub, l_ub)
                    clear_O_ub(O_ub)

                    for kv in T.Pipelined(
                        kv_end - kv_begin,
                        num_stages=PIPELINE_STAGES,
                        annotations={"enable_offset": True},
                    ):
                        kv_query_lanes(
                            kv_begin + kv,
                            K,
                            V,
                            K_shared,
                            V_shared,
                            P_shared,
                            qk_a_l0,
                            qk_b_l0,
                            pv_a_l0,
                            pv_b_l0,
                            qk_acc_l0c,
                            pv_acc_l0c,
                            S_ub,
                            P_nz_ub,
                            O_tmp_ub,
                            O_ub,
                            m_ub,
                            l_ub,
                            alpha_ub,
                        )

                    out_tile = mt + bx if split_kv else mt
                    if split_kv or return_lse:
                        store_lse(out_tile, LSE, m_ub, l_ub, lse_ub)
                    if is_cast_out:
                        # Byte reinterpretation only: aliases O_ub, consumes no extra
                        # UB capacity or buffer versions.
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                        finalize_cast(out_tile, O, O_ub, O_cast_ub, l_ub)
                    else:
                        finalize_fp32(out_tile, O, O_ub, l_ub)

    if split_kv:

        @T.prim_func
        def partial(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((PARTIAL_ROWS, D), accum_dtype),
            LSE: T.Buffer((PARTIAL_ROWS,), accum_dtype),
        ):
            forward(Q, K, V, O, LSE)

        return partial

    if not return_lse:

        @T.prim_func
        def main(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((q_len, D), out_dtype),
        ):
            forward(Q, K, V, O, O)

        return main

    @T.prim_func
    def main_with_lse(
        Q: T.Buffer((q_len, D), dtype),
        K: T.Buffer((kv_len, D), dtype),
        V: T.Buffer((kv_len, D), dtype),
        O: T.Buffer((q_len, D), out_dtype),
        LSE: T.Buffer((q_len,), accum_dtype),
    ):
        forward(Q, K, V, O, LSE)

    return main_with_lse


# ---------------------------------------------------------------------------
# 2. MHA 封装与 torch 参考实现
#    基于 fork example_mha.py: _merge_partials 逐字复制; compile_mha 在
#    fork 原始签名 (q_len, kv_len, *, num_blocks) 基础上仅扩展 out_dtype
#    参数 (用例表规格承载; fork / PR DenseMHAFwdOp 固定 out_dtype="float32",
#    split-KV 路径 kernel 侧仅支持 fp32 输出, 非 fp32 用例自动只走 direct)。
#    fork 原始封装 mha(D, SEQ_LEN=4096) 等价于 compile_mha(4096, 4096)。
# ---------------------------------------------------------------------------


def _merge_partials(q_len, kv_len, cores):
    S = T.simd
    rows, dim, tile = 64, 128, 128
    q_tiles = T.ceildiv(q_len, tile)
    kv_tiles = kv_len // tile
    tasks = q_tiles * kv_tiles
    # The binder cannot recover q_len from the padded workspace extent.
    partial_rows = T.dynamic("partial_rows") if not isinstance(q_len, int) else (q_tiles + cores - 1) * tile

    @T.prim_func
    def merge(
        P: T.Buffer((partial_rows, dim), "float32"),
        LSE: T.Buffer((partial_rows,), "float32"),
        K: T.Buffer((kv_len, dim), "bfloat16"),
        O: T.Buffer((q_len, dim), "float32"),
    ):
        with T.Kernel(T.ceildiv(q_len, rows)) as bx:
            accum = T.alloc_shared((rows, dim), "float32")
            part = T.alloc_shared((rows, dim), "float32")
            merged_lse = T.alloc_shared((rows,), "float32")
            part_lse = T.alloc_shared((rows,), "float32")
            mt = bx // 2
            first = ((mt * kv_tiles + 1) * cores - 1) // tasks
            last = ((mt + 1) * kv_tiles * cores - 1) // tasks
            start = (mt + first) * tile + bx % 2 * rows
            T.copy(P[start : start + rows, 0:dim], accum)
            # Each core owns at least one Q tile's worth of KV blocks, so
            # a tile can span at most two consecutive cores.
            if first != last:
                step = start + tile
                T.copy(P[step : step + rows, 0:dim], part)
                T.copy(LSE[start : start + rows], merged_lse)
                T.copy(LSE[step : step + rows], part_lse)
                with T.SimdVF():
                    mask = S.pset(32)
                    a = S.vld(merged_lse[0])
                    b = S.vld(part_lse[0])
                    common = S.vmax(a, b, mask)
                    wa = S.vexpdif(a, common, mask)
                    wb = S.vexpdif(b, common, mask)
                    S.vsts(part_lse[0], S.vdiv(wb, S.vadd(wa, wb, mask), mask), mask)
                    S.mem_bar("VST_VLD")
                    for r in range(rows):
                        weight = S.vld(part_lse[r], "BRC_B32")
                        for c in range(0, dim, rows):
                            previous = S.vld(accum[r, c])
                            delta = S.vsub(S.vld(part[r, c]), previous, mask)
                            S.vsts(accum[r, c], S.vadd(previous, S.vmul(weight, delta, mask), mask), mask)
            T.copy(accum, O[bx * rows : (bx + 1) * rows, 0:dim])

    return merge


def compile_mha(q_len=None, kv_len=None, *, num_blocks=None, num_stages=2, out_dtype="float32"):
    """Build a launcher with a direct path and a balanced split-KV path.

    [PR #42 2b8f419 口径] 静态 q_len/kv_len 必须 128 对齐 (非对齐走动态编译);
    num_stages 可调 (默认 2); split 判定含 Q 尾部; launch_cores 在
    q_tiles >= cores 时固定核数。out_dtype 为本测试框架的参数化扩展
    (上游固定 float32; split 路径仅支持 fp32)。
    """
    # [PR 6af01a1 口径] -fno-jump-tables: stages=2 流水线下 AutoSchedule 生成的
    # jump table 标量跳转在本环境 aicore 崩溃 ("The scalar instruction is
    # abnormal", bisect 复现; stages=3 亦可绕过, 见 git 历史 155ca9b); 上游
    # PR #157 后续 commit 用设备编译标志根治, forward/merge 共用。
    if q_len is not None and (q_len <= 0 or q_len % 128):
        raise ValueError("Static Q length must be a positive multiple of 128.")
    if kv_len is not None and (kv_len <= 0 or kv_len % 128):
        raise ValueError("Static KV length must be a positive multiple of 128.")
    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["-fno-jump-tables"],
    }
    q_dim = T.dynamic("q_len") if q_len is None else q_len
    kv_dim = T.dynamic("kv_len") if kv_len is None else kv_len

    @lru_cache(maxsize=None)
    def compile_path(cores, split):
        program = flash_attention_fwd(
            q_dim,
            kv_dim,
            out_dtype=out_dtype,
            num_blocks=cores,
            tiling=FwdTiling(num_stages=num_stages),
            split_kv=split,
        )
        forward = tilelang.compile(program, out_idx=None if split else -1, pass_configs=pass_configs)
        merge = tilelang.compile(_merge_partials(q_dim, kv_dim, cores), pass_configs=pass_configs) if split else None
        return forward, merge

    def run(Q, K, V):
        if Q.shape[0] <= 0 or (q_len is not None and Q.shape[0] != q_len):
            raise ValueError("Q length must be positive and match the static length when specified.")
        if K.shape[0] <= 0 or K.shape[0] % 128 or (kv_len is not None and K.shape[0] != kv_len):
            raise ValueError("KV length must be a positive multiple of 128 and match the static length when specified.")
        q_tiles = (Q.shape[0] + 127) // 128
        cores = num_blocks if num_blocks is not None else torch.npu.get_device_properties(Q.device.index).cube_core_num
        if cores < 1:
            raise ValueError("num_blocks must be positive")
        # [PR #42] split = Q 尾部或 tiles 不均; 框架扩展: split 路径仅 fp32 输出
        split = (
            q_tiles > cores and (Q.shape[0] % 128 != 0 or q_tiles % cores != 0)
            and out_dtype == "float32"
        )
        launch_cores = cores if split or q_tiles >= cores else None
        forward, merge = compile_path(launch_cores, split)
        if merge is None:
            return forward(Q, K, V)

        partial_rows = (q_tiles + cores - 1) * 128
        partial = torch.empty((partial_rows, Q.shape[1]), dtype=torch.float32, device=Q.device)
        lse = torch.empty((partial_rows,), dtype=torch.float32, device=Q.device)
        forward(Q, K, V, partial, lse)
        output = torch.empty(Q.shape, dtype=torch.float32, device=Q.device)
        merge(partial, lse, K, output)
        return output

    return run


def ref_program(Q, K, V):
    """torch SDPA 参考实现 (MHA, 输出转 float32, 与 fork 一致)."""
    return torch.nn.functional.scaled_dot_product_attention(
        Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0)
    ).squeeze(0).to(torch.float32)


# ---------------------------------------------------------------------------
# 3. shape 泛化用例表 (用户规格: num_heads=1, head_dim=128, scaling=0.0884,
#    无 causal / 无 dropout; sq ∈ [128, 64k], T ∈ [128, 64k] 且 T%128==0;
#    Q/K/V BF16, O FP32。静态对齐点与动态编译均在规格内, 非对齐 sq 走动态)。
#    字段说明 (dtype / out_dtype / 容差由默认值承载测试规格, 需变更时在
#    单个 case 中显式覆盖):
#        dynamic            默认 False; True 时用 T.dynamic 编译一次,
#                           shapes 中各 shape 共用同一 kernel
#        shapes             [(q_len, kv_len), ...], 至少 1 组;
#                           kv_len 必须 128 对齐 (动态/静态均要求);
#                           静态模式按测试规格仍要求 q_len 128 对齐
#                           (新 kernel 已支持静态非对齐 clamp, 但规格约定
#                           非对齐 sq 走动态, 与 PR DenseMHAFwdOp 策略一致)
#        out_dtype          输出类型, 默认 float32 (规格 O 为 FP32, PR 契约),
#                           可选 bfloat16 / float16 (仅 direct 路径)
#        num_blocks         核数划分, 默认 None (运行时取 cube_core_num;
#                           split-KV 路径自动按任务均分 + LSE 合并);
#                           显式指定要求静态且 (非 split 时) 整除 M tiles
#        rtol / atol        精度容差, 默认 5e-2 (MHA 规格)
#        seed               随机数据种子, 默认 42
#        perf               是否纳入性能用例, 默认 False
# ---------------------------------------------------------------------------

BLOCK_Q = 128       # FwdTiling.block_q, 静态 q_len 必须被其整除
BLOCK_KV = 128      # FwdTiling.block_kv, kv_len 必须被其整除 (动态/静态均要求)
DEFAULT_RTOL = 5e-2  # 精度规格: 逐元素判据 |out-ref| <= atol + rtol*|ref|
DEFAULT_ATOL = 5e-2  # 精度规格: 绝对容差
PERF_WARMUP = 30    # 性能计时预热次数 (fork example_mha 口径)
PERF_REPEAT = 500   # 性能计时重复次数 (fork example_mha 口径)

# MHA 形状泛化规格 (用户提供):
#     num_heads=1 (静态), head_dim=128 (静态), scaling=0.0884 (=1/sqrt(128) 舍入,
#     kernel 默认 softmax_scale 即 1/sqrt(128)), causal 无 (全量双向), dropout=0;
#     sq ∈ [128, 64k] (变维度, 非对齐值走动态编译), T ∈ [128, 64k] 且 T%128==0;
#     Q/K/V BF16 [sq|T, 128], O FP32 [sq, 128]。
SQ_MIN = 128        # 规格 sq 下界
SQ_MAX = 65536      # 规格 sq 上界 (64k)
KV_MIN = 128        # 规格 T 下界
KV_MAX = 65536      # 规格 T 上界 (64k)

MHA_CASES = [
    # -- 静态: 冒烟/小 shape (sq=T=128 规格下界) --
    dict(shapes=[(128, 128)], perf=True),     # M tiles=1 (flash_attn 基准镜像)
    dict(shapes=[(256, 256)]),                # M tiles=2
    dict(shapes=[(1024, 1024)], perf=True),   # M tiles=8 (flash_attn 基准镜像)
    # -- 静态: fork 原始基准 shape / 28 核适配 --
    dict(shapes=[(4096, 4096)], perf=True),          # M tiles=32
    dict(shapes=[(3584, 3584)]),                      # M tiles=28, 默认调度天然 28 核
    dict(shapes=[(7168, 7168)], num_blocks=28, perf=True),  # M tiles=56, 每 block 2 tiles
    # -- 动态: fork test_mha 的 dynamic 用例 (q_len 含非对齐 4097, kv 须对齐) --
    dict(dynamic=True, shapes=[(4096, 128), (4097, 128), (4097, 256)]),
    # -- 动态: 单 shape 独立用例 (每条 perf 输出一行, 汇总表逐点可对齐;
    #    动态编译缓存键与 shape 无关, 拆分不增加编译次数) --
    dict(dynamic=True, shapes=[(4097, 4096)], perf=True),        # 非对齐 sq (split-KV 路径)
    dict(dynamic=True, shapes=[(4097, 256)], perf=True),         # 尾部 direct (PR q-tail-direct: kv<=256 不值得 split)
    dict(dynamic=True, shapes=[(8192, 16384)], perf=True),       # sq<T 非方阵 (flash_attn 基准镜像)
    dict(dynamic=True, shapes=[(16384, 8192)], perf=True),       # sq>T 非方阵
    dict(dynamic=True, shapes=[(4096, 65536)]),
    dict(dynamic=True, shapes=[(65535, 65536)]),
    dict(dynamic=True, shapes=[(32768, 32768)], perf=True),      # 大 (flash_attn 基准镜像)
    dict(dynamic=True, shapes=[(65536, 65536)], perf=True),      # sq=T 上界 (flash_attn 基准镜像)
    # -- 动态: 中档方形 (fork 动态大 shape; 动态编译 perf 对照) --
    dict(dynamic=True, shapes=[(4096, 4096)], perf=True),
    dict(dynamic=True, shapes=[(7168, 7168)], perf=True),
]


# ---------------------------------------------------------------------------
# 4. 用例校验 / kernel 编译缓存
# ---------------------------------------------------------------------------

def _case_id(cfg: dict) -> str:
    """生成可读且可用于 pytest -k 过滤的 case id (小写)."""
    mode = "dyn" if cfg.get("dynamic") else "static"
    shapes = "_".join(f"q{q}-k{k}" for q, k in cfg["shapes"])
    parts = [f"mha_{mode}_{shapes}"]
    if cfg.get("out_dtype", "float32") != "float32":
        parts.append(str(cfg["out_dtype"]))
    if cfg.get("num_blocks"):
        parts.append(f"nb{cfg['num_blocks']}")
    return "_".join(parts).lower()


def validate_case(cfg: dict) -> None:
    """静态校验 shape 配置满足 kernel 硬性约束与泛化规格范围, 不满足时给出中文报错."""
    tag = _case_id(cfg)
    dynamic = bool(cfg.get("dynamic", False))
    shapes = cfg.get("shapes")

    if not shapes:
        raise ValueError(f"[{tag}] shapes 不能为空")
    for q_len, kv_len in shapes:
        if q_len <= 0 or kv_len <= 0:
            raise ValueError(f"[{tag}] q_len/kv_len 必须为正: ({q_len}, {kv_len})")
        if kv_len % BLOCK_KV != 0:
            raise ValueError(
                f"[{tag}] kv_len={kv_len} 必须能被 block_kv={BLOCK_KV} 整除 (动态/静态均要求)"
            )
        if not dynamic and q_len % BLOCK_Q != 0:
            # 新 kernel 静态编译已支持非对齐 q_len (clamp + 零填充),
            # 但测试规格约定非对齐 sq 走动态路径 (与 PR DenseMHAFwdOp
            # 运行时策略一致: q%128!=0 → 动态编译)。
            raise ValueError(
                f"[{tag}] 静态模式 q_len={q_len} 按测试规格要求 128 对齐 "
                f"(非对齐 sq 请用 dynamic=True 走动态编译路径)"
            )
        if not SQ_MIN <= q_len <= SQ_MAX:
            raise ValueError(
                f"[{tag}] sq={q_len} 超出泛化规格范围 [{SQ_MIN}, {SQ_MAX}] (128..64k)"
            )
        if not KV_MIN <= kv_len <= KV_MAX:
            raise ValueError(
                f"[{tag}] T={kv_len} 超出泛化规格范围 [{KV_MIN}, {KV_MAX}] (128..64k)"
            )

    nb = cfg.get("num_blocks")
    if nb is not None:
        if dynamic:
            raise ValueError(f"[{tag}] 显式 num_blocks 要求静态 q_len (kernel 约束: 动态不支持)")
        for q_len, _ in shapes:
            m_tiles = -(-q_len // BLOCK_Q)
            if m_tiles % nb != 0:
                raise ValueError(
                    f"[{tag}] num_blocks={nb} 必须整除 M tiles (ceil(q_len/{BLOCK_Q})={m_tiles})"
                )
    if cfg.get("out_dtype", "float32") not in ("float32", "bfloat16", "float16"):
        raise ValueError(
            f"[{tag}] out_dtype 仅支持 float32/bfloat16/float16, 当前 {cfg.get('out_dtype')!r}"
        )


_KERNEL_CACHE = {}


def build_mha_kernel(cfg: dict, q_len: int, kv_len: int):
    """构建 (并缓存) MHA launcher; 动态模式整个 case 共用一个 launcher,
    静态按 shape 缓存。

    返回的 run(Q, K, V) 内部自动选择 direct / split-KV 路径 (对齐上游
    compile_mha 调度: q_tiles > cores 且不整除且 kv_len > 256 且 fp32 输出
    时 split), 调用方 (correctness / perf / baseline) 无感知。
    """
    dynamic = bool(cfg.get("dynamic", False))
    out_dtype = cfg.get("out_dtype", "float32")
    nb = cfg.get("num_blocks")
    key = (
        "dyn" if dynamic else "sta",
        None if dynamic else q_len,
        None if dynamic else kv_len,
        out_dtype,
        nb,
    )
    if key not in _KERNEL_CACHE:
        validate_case(cfg)
        print(
            f"[compile] {_case_id(cfg)} 编译 shape: q_len={q_len}, kv_len={kv_len}"
            f"{' (dynamic, 一次编译多 shape 复用)' if dynamic else ''}, num_blocks={nb} ...",
        )
        _KERNEL_CACHE[key] = compile_mha(
            None if dynamic else q_len,
            None if dynamic else kv_len,
            num_blocks=nb,
            out_dtype=out_dtype,
        )
    return _KERNEL_CACHE[key]


def make_inputs(q_len: int, kv_len: int, device, seed: int = 42):
    """生成 bf16 随机输入 (种子固定, 保证可复现)."""
    torch.manual_seed(seed)
    Q = torch.randn(q_len, 128, dtype=torch.bfloat16, device=device)
    K = torch.randn(kv_len, 128, dtype=torch.bfloat16, device=device)
    V = torch.randn(kv_len, 128, dtype=torch.bfloat16, device=device)
    return Q, K, V


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401  # 导入即注册 npu 设备
    except Exception:
        pass
    return hasattr(torch, "npu") and torch.npu.is_available()


# 由用例表派生的 pytest 参数化数据 (需放在上面 helper 函数定义之后)
CASE_IDS = [_case_id(c) for c in MHA_CASES]
PERF_CASES = [c for c in MHA_CASES if c.get("perf")]
PERF_IDS = [_case_id(c) for c in PERF_CASES]


# ---------------------------------------------------------------------------
# 5. pytest 用例
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    if not _npu_available():
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


def test_case_configs_satisfy_kernel_constraints():
    """静态校验 MHA_CASES 用例表满足 kernel 硬性约束 (无需 NPU, 秒级)."""
    assert MHA_CASES, "MHA_CASES 用例表不能为空"
    for cfg in MHA_CASES:
        validate_case(cfg)


@pytest.mark.parametrize("cfg", MHA_CASES, ids=CASE_IDS)
def test_mha_correctness(cfg, npu_device):
    """正确性用例: tilelang kernel 输出 vs torch SDPA 参考 (bf16 输入)。

    判据 (逐元素): |out - ref| <= atol + rtol * |ref|, 默认 atol = rtol = 5e-2 (MHA 规格);
    动态 case 逐 shape 复用同一编译产物, 静态 case 按 shape 各自编译。
    """
    rtol = cfg.get("rtol", DEFAULT_RTOL)
    atol = cfg.get("atol", DEFAULT_ATOL)
    for q_len, kv_len in cfg["shapes"]:
        kernel = build_mha_kernel(cfg, q_len, kv_len)
        Q, K, V = make_inputs(q_len, kv_len, npu_device, cfg.get("seed", 42))
        O = kernel(Q, K, V)
        torch.npu.synchronize()

        expected = ref_program(Q, K, V)
        out_f, ref_f = O.cpu().float(), expected.cpu().float()
        max_abs = (out_f - ref_f).abs().max().item()

        assert torch.isfinite(out_f).all(), f"kernel 输出包含 NaN/Inf (q_len={q_len}, kv_len={kv_len})"
        assert torch.allclose(out_f, ref_f, rtol=rtol, atol=atol), (
            f"MHA 数值超出容差: 存在元素 |out-ref| > atol + rtol*|ref| "
            f"(atol={atol:g}, rtol={rtol:g})\n"
            f"  shape: q_len={q_len}, kv_len={kv_len}, "
            f"out_dtype={cfg.get('out_dtype', 'float32')}, "
            f"dynamic={bool(cfg.get('dynamic', False))}, "
            f"num_blocks={cfg.get('num_blocks')}\n"
            f"  max_abs_diff={max_abs:.4e}"
        )
        print(
            f"[correctness] {_case_id(cfg)} q_len={q_len} kv_len={kv_len}: "
            f"max_abs={max_abs:.4e} (atol={atol:g}, rtol={rtol:g}) PASS"
        )


def _bench_us(fn):
    """单次 do_bench 计时, 返回微秒 (兼容 msprof 统计对象与 float 两种返回)."""
    prof = do_bench(fn, backend=os.environ.get("MHA_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _rounds_us(fn):
    """PERF_ROUNDS 全局变量控制多轮 do_bench 取中位数 (默认 1 轮 = fork 口径)。

    中间轮输出 '[perf] round i/N' (不带 [perf][tilelang] 前缀, 不影响汇总解析);
    最终中位数由调用方打印为 [perf][tilelang] 行 —— 汇总表以中位数为准。
    """
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for r in range(rounds):
        us = _bench_us(fn)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {r + 1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


@pytest.mark.parametrize("cfg", PERF_CASES, ids=PERF_IDS)
def test_mha_perf(cfg, npu_device):
    """性能用例: 平均时延 / TFLOPS, 可选对比 torch SDPA 基准 (不校验数值)。

    可用 -k "not perf" 跳过; backend 由环境变量 MHA_BENCH_BACKEND 控制
    (默认 msprof_detail); 计时参数采用 fork example_mha 口径 (30 次预热 / 500 次重复)。
    """
    backend = os.environ.get("MHA_BENCH_BACKEND", "msprof_detail")
    for q_len, kv_len in cfg["shapes"]:
        kernel = build_mha_kernel(cfg, q_len, kv_len)
        Q, K, V = make_inputs(q_len, kv_len, npu_device, cfg.get("seed", 42))
        kernel(Q, K, V)  # 预热 (首次调用包含初始化)
        torch.npu.synchronize()

        flops = 4.0 * q_len * kv_len * 128
        tl_us = _rounds_us(lambda: kernel(Q, K, V))
        n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
        suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
        print(f"[perf][tilelang] {_case_id(cfg)} q_len={q_len} kv_len={kv_len}: "
              f"{tl_us:.3f} us | {flops / (tl_us * 1e-6) / 1e12:.1f} TFLOPS{suffix}")

        if os.environ.get("MHA_BENCH_TORCH", "1") != "0":
            try:
                # 预 reshape, 计时 lambda 内只含 SDPA 本身 (与 fork bench_torch_mha 一致)
                q_sdpa = Q.unsqueeze(0).unsqueeze(0)
                k_sdpa = K.unsqueeze(0).unsqueeze(0)
                v_sdpa = V.unsqueeze(0).unsqueeze(0)
                softmax_scale = 1.0 / math.sqrt(128)
                torch_us = _rounds_us(
                    lambda: torch.nn.functional.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa, scale=softmax_scale
                    )
                )
                print(f"[perf][torch]    {_case_id(cfg)} q_len={q_len} kv_len={kv_len}: "
                      f"{torch_us:.3f} us | {flops / (torch_us * 1e-6) / 1e12:.1f} TFLOPS{suffix}")
                if torch_us > 0 and tl_us > 0:
                    ratio = torch_us / tl_us
                    verdict = f"speedup: {ratio:.2f}x" if ratio >= 1 else f"torch is {1 / ratio:.2f}x faster"
                    print(
                        f"[perf][compare] {_case_id(cfg)} q_len={q_len} kv_len={kv_len}: "
                        f"tilelang {tl_us:.3f} us vs torch {torch_us:.3f} us, {verdict}"
                    )
            except Exception as exc:  # torch 基准失败不影响 tilelang 性能结论
                print(f"[perf][torch] SDPA 基准执行失败, 跳过对比: {exc}")

        assert tl_us > 0, "性能计时结果异常 (<= 0 us)"
