# -*- coding: utf-8 -*-
"""GQA (Grouped-Query Attention) 算子 pytest 测试脚本 (自包含, 不依赖原测试工程).

来源参考 (tilelang-asc 仓库, commit 7098a68):
    - kernel 实现:   examples/ascend/flash_attention/core.py   (flash_attention_fwd)
    - 封装与参考实现: examples/ascend/flash_attention/example_gqa.py
    - 正确性用例:    examples/ascend/flash_attention/test_gqa.py
    仓库地址: https://github.com/HelloWorld07-7/tilelang-asc/tree/7098a6879910c93970ea5150ecd023d53b926049/examples/ascend/flash_attention/

kernel 更新记录:
    2026-12-05 从 tilelang-asc commit 7098a68 同步:
    QK GEMM 改为 DN 朝向 (K 流过 L0A, Q 驻留 L0B, L0C 产出 [key, query]),
    softmax 归约从水平 lane 缩减改为 per-lane 垂直四链累加,
    概率按 key-major NZ 打包、PV GEMM 经转置 L1->L0A 载入恢复 query-major 输出;
    接口签名 (q_len/kv_len/head_dim/out_dtype/softmax_scale/num_blocks/...) 不变,
    测试契约不变, 仅 kernel 内部数据流重组。

说明
    Q / O 使用展平布局 [S1 * G, D], K / V 为所有 query group 共享 [S2, D]。
    MHA 是 G=1 / q_len==kv_len 的特例; 本脚本聚焦 GQA 前向。

运行环境
    - Ascend NPU 服务器: CANN + torch_npu + tilelang (含 tilelang.ascend)
    - 实际测试卡为 28 个 cube 核心, 性能最优配置为 num_blocks=28 (每核一个 block)
    - 建议配合 TILELANG_DISABLE_CACHE=1 保证每次重新编译 (可选)

运行方式
    pytest gqa/test_gqa.py -v                    # 全部用例 (正确性 + 性能)
    pytest gqa/test_gqa.py -v -k correctness     # 只跑正确性
    pytest gqa/test_gqa.py -v -k "not perf"      # 跳过性能用例
    pytest gqa/test_gqa.py -v -k "s1-1024"       # 按 case id 过滤 shape
    pytest gqa/test_gqa.py -v -s                 # 显示编译/比对/计时的详细输出

kernel 对 shape 泛化的硬性约束 (不满足会在用例表中直接报错)
    1. D 固定为 128 (SIMD softmax NZ 打包路径限制);
    2. q_len = S1 * G 必须能被 block_q = 128 整除;
    3. S2 必须能被 block_kv = 128 整除;
    4. num_blocks 必须整除 M tiles 数 (q_len / 128), 本脚本默认自动求解
       (上限 28, 与实际测试卡 28 个 cube 核心一致); 若要 num_blocks=28
       满载 28 核, 需 M tiles % 28 == 0, 即 q_len % 3584 == 0;
    5. 输入 dtype 固定 bfloat16 (kernel 内部实现, fp32 累加),
       out_dtype 在 kernel 能力上支持 bfloat16 / float16 / float32。

测试规格 (通过用例默认值承载, 需变更时在单个 case 中显式指定):
    dtype = out_dtype = bfloat16 (BF16), manual_schedule = False (自动调度),
    精度容差 atol = rtol = 1.6e-2 (逐元素判据 |out - ref| <= atol + rtol * |ref|)。

环境变量
    GQA_BENCH_BACKEND    性能计时 backend, 默认 msprof_detail, 可换 wall 等
    GQA_BENCH_TORCH      性能用例是否附带 torch SDPA 基准, 默认 1 (开启)

shape 泛化用例表 (GQA_CASES) 当前为占位集合, 覆盖
    小/中/大 shape、G=1 退化、非方阵 (q_len != kv_len)、
    num_blocks=28 (28 核满载); dtype / out_dtype / manual_schedule
    按规格固定为 BF16 / BF16 / 自动调度;
    具体泛化规格确认后直接替换/扩充该表即可。
"""

import math
import os
import statistics
from dataclasses import dataclass

import pytest

try:
    import torch
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S
    from tilelang.layout import make_ascend_compact_nz_layout
    from tilelang.profiler import do_bench
except ImportError as exc:  # pragma: no cover - 仅在依赖缺失的环境触发
    pytest.skip(f"缺少运行依赖 (tilelang / torch), 跳过 GQA 测试: {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. Kernel 实现
#    逐字复制自 tilelang-asc examples/ascend/flash_attention/core.py @ 77ced9c,
#    包括 FwdTiling 与 flash_attention_fwd (含 return_lse 路径)。
#    如需同步上游 kernel 更新, 整段替换本节即可, 请勿单独改动实现细节。
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FwdTiling:
    block_q: int = 128
    block_kv: int = 128
    num_stages: int = 3


def flash_attention_fwd(
    q_len,
    kv_len,
    head_dim=128,
    *,
    out_dtype="bfloat16",
    softmax_scale=None,
    num_blocks=None,
    tiling=None,
    manual_schedule=False,
    return_lse=False,
):
    """Keep Q resident in L0B and stream K through L0A for the KV loop.

    The QK GEMM produces ``[key, query]`` scores, so each AIV owns all keys of
    its query half and the softmax reductions are per-lane vertical chains.
    Probabilities are packed key-major and the PV GEMM consumes them through a
    transposed L1->L0A load. Tile sizes, launch geometry, the three-stage
    pipeline, paired UnitFlag control 3 and FP32 output accumulation match the
    previous kernel.
    """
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
    SCALE_AFTER_MAX = math.isfinite(scale) and scale > 0

    # Implementation constraints of the SIMD softmax-packing path. These are
    # real limits of the current kernel, not tunables — validate explicitly
    # rather than advertise flexibility the code does not have.
    assert head_dim == 128, "The SIMD packing path requires head_dim == 128."
    assert BR % 2 == 0
    assert ROWS == VL, "The DN softmax maps one SIMD lane to one query; block_q must be 128."
    assert BC == 2 * VL
    assert BC % 4 == 0, "The DN softmax uses four independent accumulation chains."
    assert q_len % BR == 0
    assert kv_len % BC == 0

    NUM_M_TILES = q_len // BR
    NUM_KV_BLOCKS = kv_len // BC
    NUM_BLOCKS = NUM_M_TILES if num_blocks is None else num_blocks
    assert NUM_BLOCKS > 0
    assert NUM_KV_BLOCKS > 0
    assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."
    M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS

    is_cast_out = out_dtype != accum_dtype
    assert out_dtype in (accum_dtype, "bfloat16", "float16"), (
        f"out_dtype must be {accum_dtype} (no cast) or a 16-bit type (bfloat16/float16); got {out_dtype!r}."
    )

    @T.macro
    def qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub):
        # K x Q^T: K streams through L0A, Q stays resident in L0B, and the
        # accumulator is [key, query]. Each AIV keeps all keys of its query half.
        T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        T.copy(K_shared[0:BC, 0:D], qk_a_l0)
        T.gemm(
            qk_a_l0,
            qk_b_l0,
            qk_acc_l0c,
            transpose_B=True,
            clear_accum=True,
            unit_flag_ctrl=3,
        )
        T.dual_copy(qk_acc_l0c, S_ub, unit_flag_ctrl=3)

    @T.macro
    def softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, row_sum_ub):
        with T.SimdVF(latency=735):
            softmax_full = S.pset(32, "PAT_ALL")
            softmax_b16 = S.pset(16, "PAT_VL64")
            dst_nz_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS),
                dtype,
            )

            old_m_reg = S.vld(m_ub[0], "NORM")

            # Pass 1: row maxima over the key axis. Lanes index queries, so the
            # reduction is a vertical max with four independent chains instead
            # of a horizontal lane reduction per key row.
            max0 = S.alloc_var(accum_dtype)
            max1 = S.alloc_var(accum_dtype)
            max2 = S.alloc_var(accum_dtype)
            max3 = S.alloc_var(accum_dtype)
            max0 = S.vdup(-T.infinity(accum_dtype), accum_dtype, softmax_full)
            max1 = S.vdup(-T.infinity(accum_dtype), accum_dtype, softmax_full)
            max2 = S.vdup(-T.infinity(accum_dtype), accum_dtype, softmax_full)
            max3 = S.vdup(-T.infinity(accum_dtype), accum_dtype, softmax_full)
            for k in range(0, BC, 4):
                s0 = S.vld(S_ub[k, 0], "NORM")
                s1 = S.vld(S_ub[k + 1, 0], "NORM")
                s2 = S.vld(S_ub[k + 2, 0], "NORM")
                s3 = S.vld(S_ub[k + 3, 0], "NORM")
                if not SCALE_AFTER_MAX:
                    s0 = S.vmuls(s0, T.float32(scale), softmax_full)
                    s1 = S.vmuls(s1, T.float32(scale), softmax_full)
                    s2 = S.vmuls(s2, T.float32(scale), softmax_full)
                    s3 = S.vmuls(s3, T.float32(scale), softmax_full)
                max0 = S.vmax(max0, s0, softmax_full)
                max1 = S.vmax(max1, s1, softmax_full)
                max2 = S.vmax(max2, s2, softmax_full)
                max3 = S.vmax(max3, s3, softmax_full)

            block_max = S.vmax(
                S.vmax(max0, max1, softmax_full),
                S.vmax(max2, max3, softmax_full),
                softmax_full,
            )
            # A positive scale preserves ordering; scale the block max once.
            if SCALE_AFTER_MAX:
                block_max = S.vmuls(block_max, T.float32(scale), softmax_full)
            merged_max = S.vmax(block_max, old_m_reg, softmax_full)
            S.vsts(m_ub[0], merged_max, softmax_full, "NORM_B32")

            # Pass 2: exp, denominator accumulation and key-major BF16 packing.
            # Each row is one dense 64-query BF16 block set, written straight
            # into compact NZ so the panel join is a plain block copy.
            sum0 = S.alloc_var(accum_dtype)
            sum1 = S.alloc_var(accum_dtype)
            sum2 = S.alloc_var(accum_dtype)
            sum3 = S.alloc_var(accum_dtype)
            sum0 = S.vdup(T.float32(0.0), accum_dtype, softmax_full)
            sum1 = S.vdup(T.float32(0.0), accum_dtype, softmax_full)
            sum2 = S.vdup(T.float32(0.0), accum_dtype, softmax_full)
            sum3 = S.vdup(T.float32(0.0), accum_dtype, softmax_full)
            for k in range(0, BC, 4):
                e0 = S.vexpdif(S.vmuls(S.vld(S_ub[k, 0], "NORM"), T.float32(scale), softmax_full), merged_max, softmax_full)
                e1 = S.vexpdif(S.vmuls(S.vld(S_ub[k + 1, 0], "NORM"), T.float32(scale), softmax_full), merged_max, softmax_full)
                e2 = S.vexpdif(S.vmuls(S.vld(S_ub[k + 2, 0], "NORM"), T.float32(scale), softmax_full), merged_max, softmax_full)
                e3 = S.vexpdif(S.vmuls(S.vld(S_ub[k + 3, 0], "NORM"), T.float32(scale), softmax_full), merged_max, softmax_full)
                sum0 = S.vadd(sum0, e0, softmax_full)
                sum1 = S.vadd(sum1, e1, softmax_full)
                sum2 = S.vadd(sum2, e2, softmax_full)
                sum3 = S.vadd(sum3, e3, softmax_full)

                even_bf16_0 = S.vcvt(e0, dtype, softmax_full, sat=False, part=0)
                packed0 = S.vpack(T.reinterpret(even_bf16_0, "uint32x64"), 0)
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(packed0, "bfloat16x128"),
                    dst_nz_ptr,
                    T.int32(((BC + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )
                even_bf16_1 = S.vcvt(e1, dtype, softmax_full, sat=False, part=0)
                packed1 = S.vpack(T.reinterpret(even_bf16_1, "uint32x64"), 0)
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(packed1, "bfloat16x128"),
                    dst_nz_ptr,
                    T.int32(((BC + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )
                even_bf16_2 = S.vcvt(e2, dtype, softmax_full, sat=False, part=0)
                packed2 = S.vpack(T.reinterpret(even_bf16_2, "uint32x64"), 0)
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(packed2, "bfloat16x128"),
                    dst_nz_ptr,
                    T.int32(((BC + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )
                even_bf16_3 = S.vcvt(e3, dtype, softmax_full, sat=False, part=0)
                packed3 = S.vpack(T.reinterpret(even_bf16_3, "uint32x64"), 0)
                dst_nz_ptr = S.vsstb(
                    T.reinterpret(packed3, "bfloat16x128"),
                    dst_nz_ptr,
                    T.int32(((BC + 1) << 16) | 1),
                    softmax_b16,
                    update=True,
                )

            row_sum = S.vadd(
                S.vadd(sum0, sum1, softmax_full),
                S.vadd(sum2, sum3, softmax_full),
                softmax_full,
            )
            alpha_reg = S.vexpdif(old_m_reg, merged_max, softmax_full)
            S.vsts(alpha_ub[0], alpha_reg, softmax_full, "NORM_B32")
            # Keep the online denominator update in one FP32 fused multiply-add.
            l_updated = S.alloc_var(accum_dtype)
            l_updated = S.vld(l_ub[0], "NORM")
            S.vmadd(l_updated, alpha_reg, row_sum, softmax_full)
            S.vsts(l_ub[0], l_updated, softmax_full, "NORM_B32")

    @T.macro
    def pack_p(P_nz_ub, P_shared):
        # N-split join: each AIV contributes its query panel, contiguous in the
        # destination NZ C0 groups, so this stays a block copy.
        T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared[0:BC, 0:BR])

    @T.macro
    def pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub):
        T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:D, 0:BC], transpose=True)
        # Transpose P back to query-major on the L1->L0A load; the Cube's
        # transposed read removes the need for a SIMD transpose.
        T.copy(P_shared[0:BC, 0:BR], pv_a_l0, transpose=True)
        T.copy(V_shared[0:D, 0:BC], pv_b_l0)
        T.gemm(
            pv_a_l0,
            pv_b_l0,
            pv_acc_l0c,
            transpose_B=True,
            clear_accum=True,
            unit_flag_ctrl=3,
        )
        T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D], unit_flag_ctrl=3)

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        with T.SimdVF(latency=318):
            rescale_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                alpha = S.vld(alpha_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    updated = S.alloc_var(accum_dtype)
                    updated = S.vld(O_ub[i, c], "NORM")
                    cur = S.vld(O_tmp_ub[i, c], "NORM")
                    S.vmadd(updated, alpha, cur, rescale_mask)
                    S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")

    @T.macro
    def kv_auto(
        kv,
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
        row_sum_ub,
    ):
        qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub)
        softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, row_sum_ub)
        pack_p(P_nz_ub, P_shared)
        pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub)
        accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def kv_manual(
        kv,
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
        row_sum_ub,
    ):
        # Fixed-stage solution under manual per-pipe source ordering. The
        # stage vector in source task order is:
        # [0,1,1,3,5,6,3,6,6,6,7,7].
        with T.Stage(0):
            T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        with T.Stage(1):
            T.copy(K_shared[0:BC, 0:D], qk_a_l0)
            T.gemm(
                qk_a_l0,
                qk_b_l0,
                qk_acc_l0c,
                transpose_B=True,
                clear_accum=True,
                unit_flag_ctrl=3,
            )
        with T.Stage(3):
            T.dual_copy(qk_acc_l0c, S_ub, unit_flag_ctrl=3)
        with T.Stage(5):
            softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, row_sum_ub)
        with T.Stage(6):
            pack_p(P_nz_ub, P_shared)
        with T.Stage(3):
            T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:D, 0:BC], transpose=True)
        with T.Stage(6):
            T.copy(P_shared[0:BC, 0:BR], pv_a_l0, transpose=True)
            T.copy(V_shared[0:D, 0:BC], pv_b_l0)
            T.gemm(
                pv_a_l0,
                pv_b_l0,
                pv_acc_l0c,
                transpose_B=True,
                clear_accum=True,
                unit_flag_ctrl=3,
            )
        with T.Stage(7):
            T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D], unit_flag_ctrl=3)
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

    kv_step = kv_manual if manual_schedule else kv_auto

    if not return_lse:

        @T.prim_func
        def main(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((q_len, D), out_dtype),
        ):
            with T.Kernel(NUM_BLOCKS) as bx:
                Q_shared = T.alloc_l1((BR, D), dtype)
                K_shared = T.alloc_l1((BC, D), dtype)
                V_shared = T.alloc_l1((D, BC), dtype)
                P_shared = T.alloc_l1((BC, BR), dtype)

                qk_a_l0 = T.alloc_l0a((BC, D), dtype)
                qk_b_l0 = T.alloc_l0b((BR, D), dtype)
                pv_a_l0 = T.alloc_l0a((BR, BC), dtype)
                pv_b_l0 = T.alloc_l0b((D, BC), dtype)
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
                row_sum_ub = T.alloc_shared((ROWS,), accum_dtype)
                T.annotate_buffer_versions(
                    {
                        # One Q slot stays live across all KV iterations.
                        qk_b_l0: 1,
                        K_shared: 3,
                        V_shared: 3,
                        qk_acc_l0c: 2,
                        pv_acc_l0c: 2,
                        S_ub: 3,
                        P_nz_ub: 2,
                        alpha_ub: 3,
                        O_tmp_ub: 2,
                    }
                )

                for local_mt in T.serial(M_TILES_PER_BLOCK):
                    mt = bx * M_TILES_PER_BLOCK + local_mt
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                    # Load Q into L0B once; qk() only streams K through L0A.
                    T.copy(Q_shared[0:BR, 0:D], qk_b_l0)

                    init_m_l(m_ub, l_ub)
                    clear_O_ub(O_ub)

                    for kv in T.Pipelined(
                        NUM_KV_BLOCKS,
                        num_stages=PIPELINE_STAGES,
                        annotations={"enable_offset": True},
                    ):
                        kv_step(
                            kv,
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
                            row_sum_ub,
                        )

                    if is_cast_out:
                        # Byte reinterpretation only: aliases O_ub, consumes no extra
                        # UB capacity or buffer versions.
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                        finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                    else:
                        finalize_fp32(mt, O, O_ub, l_ub)

        return main

    @T.prim_func
    def main_with_lse(
        Q: T.Buffer((q_len, D), dtype),
        K: T.Buffer((kv_len, D), dtype),
        V: T.Buffer((kv_len, D), dtype),
        O: T.Buffer((q_len, D), out_dtype),
        LSE: T.Buffer((q_len,), accum_dtype),
    ):
        with T.Kernel(NUM_BLOCKS) as bx:
            Q_shared = T.alloc_l1((BR, D), dtype)
            K_shared = T.alloc_l1((BC, D), dtype)
            V_shared = T.alloc_l1((D, BC), dtype)
            P_shared = T.alloc_l1((BC, BR), dtype)

            qk_a_l0 = T.alloc_l0a((BC, D), dtype)
            qk_b_l0 = T.alloc_l0b((BR, D), dtype)
            pv_a_l0 = T.alloc_l0a((BR, BC), dtype)
            pv_b_l0 = T.alloc_l0b((D, BC), dtype)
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
            row_sum_ub = T.alloc_shared((ROWS,), accum_dtype)
            T.annotate_buffer_versions(
                {
                    # One Q slot stays live across all KV iterations.
                    qk_b_l0: 1,
                    K_shared: 3,
                    V_shared: 3,
                    qk_acc_l0c: 2,
                    pv_acc_l0c: 2,
                    S_ub: 3,
                    P_nz_ub: 2,
                    alpha_ub: 3,
                    O_tmp_ub: 2,
                }
            )

            for local_mt in T.serial(M_TILES_PER_BLOCK):
                mt = bx * M_TILES_PER_BLOCK + local_mt
                T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                # Load Q into L0B once; qk() only streams K through L0A.
                T.copy(Q_shared[0:BR, 0:D], qk_b_l0)

                init_m_l(m_ub, l_ub)
                clear_O_ub(O_ub)

                for kv in T.Pipelined(
                    NUM_KV_BLOCKS,
                    num_stages=PIPELINE_STAGES,
                    annotations={"enable_offset": True},
                ):
                    kv_step(
                        kv,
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
                        row_sum_ub,
                    )

                store_lse(mt, LSE, m_ub, l_ub, row_sum_ub)
                if is_cast_out:
                    O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                    finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                else:
                    finalize_fp32(mt, O, O_ub, l_ub)

    return main_with_lse

def gqa(
    S1=8192,
    G=32,
    S2=8192,
    D_val=128,
    softmax_scale=None,
    out_dtype="bfloat16",
    num_blocks=32,
    manual_schedule=False,
):
    return flash_attention_fwd(
        q_len=S1 * G,
        kv_len=S2,
        head_dim=D_val,
        out_dtype=out_dtype,
        softmax_scale=softmax_scale,
        num_blocks=num_blocks,
        manual_schedule=manual_schedule,
    )


def ref_program(Q_flat, K, V, S1=8192, G=32, softmax_scale=None):
    """torch SDPA 参考实现 (GQA: K/V 广播到每个 query group)."""
    D_ref = Q_flat.shape[-1]
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D_ref)
    q = Q_flat.view(S1, G, D_ref).permute(1, 0, 2).unsqueeze(0)
    k = K.unsqueeze(0).unsqueeze(0)
    v = V.unsqueeze(0).unsqueeze(0)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=softmax_scale)
    return out.squeeze(0).permute(1, 0, 2).contiguous().view(S1 * G, D_ref)


# ---------------------------------------------------------------------------
# 3. shape 泛化用例表
#    TODO(shape 泛化规格): 占位集合, 规格确认后直接替换/扩充本表。
#    字段说明 (dtype / out_dtype / manual_schedule 由默认值承载测试规格:
#    BF16 / BF16 / 自动调度, 需变更时在单个 case 中显式覆盖):
#        S1 / G / S2        GQA 三个维度; D 恒为 128 (可省略, 默认 128,
#                            传其他值会被约束校验拦截)
#        dtype              输入类型, 默认 bfloat16 (kernel 仅实现 bf16 输入)
#        out_dtype          输出类型, 默认 bfloat16; 规格固定 BF16,
#                            kernel 能力上可选 float16 / float32
#        softmax_scale      缩放系数, 默认 None (即 1/sqrt(D))
#        num_blocks         核数划分, 默认 None (自动求解: 不超过 28 的最大因数);
#                            28 核满载最优配置为 28, 要求 q_len % 3584 == 0
#        manual_schedule    是否使用固定 stage 的手工调度, 默认 False; 规格固定
#                            自动调度 (kernel 能力上 True 需 S2 >= 1024)
#        rtol               相对容差, 默认 1.6e-2 (逐元素判据 |out-ref| <= atol + rtol*|ref|)
#        atol               绝对容差, 默认 1.6e-2
#        seed               随机数据种子, 默认 42
#        perf               是否纳入性能用例, 默认 False
# ---------------------------------------------------------------------------

BLOCK_Q = 128       # FwdTiling.block_q, q_len 必须被其整除
BLOCK_KV = 128      # FwdTiling.block_kv, S2 必须被其整除
NUM_BLOCKS_CAP = 28  # 自动求解 num_blocks 的上限: 实际测试卡为 28 个 cube 核心
DEFAULT_RTOL = 1.6e-2  # 精度规格: 逐元素判据 |out-ref| <= atol + rtol*|ref| 的相对容差
DEFAULT_ATOL = 1.6e-2  # 精度规格: 绝对容差

GQA_CASES = [
    # -- 冒烟: 最小 shape (G=1 退化为 MHA 形态; S2=128 为 KV block 下界,
    #    若在服务器上触发流水线最小迭代约束可调大 S2) --
    dict(S1=128, G=1, S2=128),
    # -- 小 shape --
    dict(S1=128, G=2, S2=256),
    dict(S1=256, G=2, S2=512),
    # -- 中 shape --
    dict(S1=1024, G=8, S2=1024, perf=True),          # FIA 基准镜像 (自动核数)
    dict(S1=512, G=4, S2=1024),                      # 非方阵: q_len(2048) != kv_len(1024)
    # -- num_blocks=28 专项 (匹配 28 cube 核心, 每核一个 block, 性能最优配置):
    #    要求 M tiles % 28 == 0, 即 q_len = S1*G 必须被 3584 整除 --
    dict(S1=128, G=28, S2=1024, num_blocks=28),               # 最小 28 核 case: 1 M tile/block
    dict(S1=896, G=32, S2=2048, num_blocks=28, perf=True),       # 中等: 8 M tiles/block (FIA 基准镜像)
    dict(S1=8192, G=28, S2=8192, num_blocks=28, perf=True),   # 大: 64 M tiles/block, 28 核满载基准
    dict(S1=7168, G=32, S2=8192, num_blocks=28, perf=True),   # 大: G=32 语义 shape, q_len 同为 229376 (M tiles=1792)
    dict(S1=7168, G=32, S2=7168, num_blocks=28, perf=True),   # 大: 方形 shape (S1=S2=7168, 56 个 KV block)
    # -- 仓库原始基准 shape (M tiles=2048 不含因子 28, 显式固定仓库的 num_blocks=32
    #    用于对齐仓库数据; 32 > 28 会跨核二次调度, 在 28 核卡上非最优) --
    dict(S1=8192, G=32, S2=8192, num_blocks=32, perf=True),
]


# ---------------------------------------------------------------------------
# 4. 用例校验 / num_blocks 求解 / kernel 编译缓存
# ---------------------------------------------------------------------------

def _case_id(cfg: dict) -> str:
    """生成可读且可用于 pytest -k 过滤的 case id (小写)."""
    parts = [f"S1-{cfg['S1']}", f"G-{cfg['G']}", f"S2-{cfg['S2']}"]
    if cfg.get("out_dtype", "bfloat16") != "bfloat16":
        parts.append(str(cfg["out_dtype"]))
    if cfg.get("manual_schedule", False):
        parts.append("manual")
    return "_".join(parts).lower()


def resolve_num_blocks(cfg: dict) -> int:
    """求解满足 'num_blocks 整除 M tiles (q_len/128)' 的核数。

    cfg 显式指定 num_blocks 时优先使用; 否则取不超过 cap 的最大因数。
    """
    if cfg.get("num_blocks"):
        return int(cfg["num_blocks"])
    m_tiles = (cfg["S1"] * cfg["G"]) // BLOCK_Q
    cap = int(cfg.get("num_blocks_cap", NUM_BLOCKS_CAP))
    for d in range(min(cap, m_tiles), 0, -1):
        if m_tiles % d == 0:
            return d
    return 1


def validate_case(cfg: dict) -> None:
    """静态校验 shape 配置满足 kernel 硬性约束, 不满足时给出中文报错."""
    tag = _case_id(cfg)
    S1, G, S2, D = cfg["S1"], cfg["G"], cfg["S2"], cfg.get("D", 128)
    q_len = S1 * G

    if D != 128:
        raise ValueError(f"[{tag}] SIMD softmax 打包路径要求 D=128, 当前 D={D}")
    if q_len <= 0 or S2 <= 0:
        raise ValueError(f"[{tag}] S1*G 与 S2 必须为正数, 当前 q_len={q_len}, S2={S2}")
    if q_len % BLOCK_Q != 0:
        raise ValueError(f"[{tag}] q_len=S1*G={q_len} 必须能被 block_q={BLOCK_Q} 整除")
    if S2 % BLOCK_KV != 0:
        raise ValueError(f"[{tag}] S2={S2} 必须能被 block_kv={BLOCK_KV} 整除")

    nb = resolve_num_blocks(cfg)
    m_tiles = q_len // BLOCK_Q
    if m_tiles % nb != 0:
        raise ValueError(f"[{tag}] num_blocks={nb} 必须整除 M tiles 数 q_len/{BLOCK_Q}={m_tiles}")
    if cfg.get("manual_schedule", False) and S2 < 8 * BLOCK_KV:
        raise ValueError(
            f"[{tag}] manual_schedule=True 要求 S2 >= 8*{BLOCK_KV}={8 * BLOCK_KV} (固定 stage 最大为 7)"
        )
    if cfg.get("out_dtype", "bfloat16") not in ("float32", "bfloat16", "float16"):
        raise ValueError(f"[{tag}] out_dtype 仅支持 bfloat16/float16/float32, 当前 {cfg.get('out_dtype')!r}")


# 由用例表派生的 pytest 参数化数据 (需放在上面 helper 函数定义之后)
CASE_IDS = [_case_id(c) for c in GQA_CASES]
PERF_CASES = [c for c in GQA_CASES if c.get("perf")]
PERF_IDS = [_case_id(c) for c in PERF_CASES]


_KERNEL_CACHE = {}


def build_gqa_kernel(cfg: dict):
    """编译 (并缓存) 指定配置的 GQA kernel, 编译方式与仓库 example 一致."""
    key = (
        cfg["S1"], cfg["G"], cfg["S2"], cfg.get("D", 128),
        cfg.get("out_dtype", "bfloat16"),
        cfg.get("softmax_scale"),
        resolve_num_blocks(cfg),
        bool(cfg.get("manual_schedule", False)),
    )
    if key not in _KERNEL_CACHE:
        validate_case(cfg)
        print(f"[compile] {_case_id(cfg)} (num_blocks={key[6]}) ...")
        func = gqa(
            S1=cfg["S1"],
            G=cfg["G"],
            S2=cfg["S2"],
            D_val=cfg.get("D", 128),
            softmax_scale=cfg.get("softmax_scale"),
            out_dtype=cfg.get("out_dtype", "bfloat16"),
            num_blocks=resolve_num_blocks(cfg),
            manual_schedule=bool(cfg.get("manual_schedule", False)),
        )
        _KERNEL_CACHE[key] = tilelang.compile(
            func,
            out_idx=-1,
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        )
    return _KERNEL_CACHE[key]


TORCH_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def make_inputs(cfg: dict, device):
    """按配置生成随机输入 (dtype 取自 case 的 dtype 字段, 默认 bfloat16; 种子固定可复现)."""
    S1, G, S2, D = cfg["S1"], cfg["G"], cfg["S2"], cfg.get("D", 128)
    dtype = cfg.get("dtype", "bfloat16")
    if dtype not in TORCH_DTYPES:
        raise ValueError(f"不支持的输入 dtype: {dtype!r}, 可选: {sorted(TORCH_DTYPES)}")
    tdtype = TORCH_DTYPES[dtype]
    torch.manual_seed(cfg.get("seed", 42))
    Q = torch.randn(S1 * G, D, dtype=tdtype, device=device)
    K = torch.randn(S2, D, dtype=tdtype, device=device)
    V = torch.randn(S2, D, dtype=tdtype, device=device)
    return Q, K, V


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401  # 导入即注册 npu 设备
    except Exception:
        pass
    return hasattr(torch, "npu") and torch.npu.is_available()


# ---------------------------------------------------------------------------
# 5. pytest 用例
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    if not _npu_available():
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


def test_case_configs_satisfy_kernel_constraints():
    """静态校验 GQA_CASES 用例表满足 kernel 硬性约束 (无需 NPU, 秒级)."""
    assert GQA_CASES, "GQA_CASES 用例表不能为空"
    for cfg in GQA_CASES:
        validate_case(cfg)


@pytest.mark.parametrize("cfg", GQA_CASES, ids=CASE_IDS)
def test_gqa_correctness(cfg, npu_device):
    """正确性用例: tilelang kernel 输出 vs torch SDPA 参考 (输入 dtype 取自 case, 默认 bf16)。

    判据 (逐元素): |out - ref| <= atol + rtol * |ref|, 精度规格 atol = rtol = 1.6e-2,
    可在 case 中通过 atol / rtol 字段覆盖。
    """
    kernel = build_gqa_kernel(cfg)
    S1, G, S2, D = cfg["S1"], cfg["G"], cfg["S2"], cfg.get("D", 128)

    Q, K, V = make_inputs(cfg, npu_device)
    O = kernel(Q, K, V)
    torch.npu.synchronize()

    expected = ref_program(Q, K, V, S1=S1, G=G, softmax_scale=cfg.get("softmax_scale"))
    out_f = O.cpu().float()
    ref_f = expected.cpu().float()

    assert torch.isfinite(out_f).all(), "kernel 输出包含 NaN/Inf"

    max_abs = (out_f - ref_f).abs().max().item()
    ref_max = ref_f.abs().max().item()
    rel = max_abs / ref_max if ref_max > 0 else max_abs
    rtol = cfg.get("rtol", DEFAULT_RTOL)
    atol = cfg.get("atol", DEFAULT_ATOL)

    ok = torch.allclose(out_f, ref_f, rtol=rtol, atol=atol)
    print(
        f"[correctness] {_case_id(cfg)}: max_abs={max_abs:.4e}, "
        f"rel={rel:.4e} (atol={atol:g}, rtol={rtol:g})"
    )
    assert ok, (
        f"GQA 数值超出容差: 存在元素 |out-ref| > atol + rtol*|ref| "
        f"(atol={atol:g}, rtol={rtol:g})\n"
        f"  shape: S1={S1}, G={G}, S2={S2}, D={D}, "
        f"out_dtype={cfg.get('out_dtype', 'bfloat16')}, "
        f"manual_schedule={cfg.get('manual_schedule', False)}\n"
        f"  max_abs_diff={max_abs:.4e}, ref_max={ref_max:.4e}, rel={rel:.4e}"
    )


def _bench_us(fn, backend):
    """单次 do_bench 计时, 返回微秒 (兼容 msprof 统计对象与 float 两种返回)."""
    prof = do_bench(fn, backend=backend, _n_warmup=10, _n_repeat=50)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _rounds_us(fn, backend):
    """PERF_ROUNDS 全局变量控制多轮 do_bench 取中位数 (默认 1 轮 = fork 口径)。

    中间轮输出 '[perf] round i/N' (不带 [perf][tilelang] 前缀, 不影响汇总解析);
    最终中位数由调用方打印为 [perf][tilelang] 行 —— 汇总表以中位数为准。
    """
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for r in range(rounds):
        us = _bench_us(fn, backend)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {r + 1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


@pytest.mark.parametrize("cfg", PERF_CASES, ids=PERF_IDS)
def test_gqa_perf(cfg, npu_device):
    """性能用例: 平均时延 / TFLOPS, 可选对比 torch SDPA 基准 (不校验数值)。

    可用 -k "not perf" 跳过; backend 由环境变量 GQA_BENCH_BACKEND 控制 (默认 msprof_detail)。
    """
    kernel = build_gqa_kernel(cfg)
    S1, G, S2, D = cfg["S1"], cfg["G"], cfg["S2"], cfg.get("D", 128)

    Q, K, V = make_inputs(cfg, npu_device)
    kernel(Q, K, V)  # 预热 (首次调用包含初始化)
    torch.npu.synchronize()

    backend = os.environ.get("GQA_BENCH_BACKEND", "msprof_detail")
    flops = 4.0 * (S1 * G) * S2 * D

    tl_us = _rounds_us(lambda: kernel(Q, K, V), backend)
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] {_case_id(cfg)}: {tl_us:.3f} us | {flops / (tl_us * 1e-6) / 1e12:.1f} TFLOPS{suffix}")

    if os.environ.get("GQA_BENCH_TORCH", "1") != "0":
        try:
            softmax_scale = cfg.get("softmax_scale") or 1.0 / math.sqrt(D)
            q_sdpa = Q.view(S1, G, D).permute(1, 0, 2).unsqueeze(0).contiguous()
            k_sdpa = K.unsqueeze(0).unsqueeze(0)
            v_sdpa = V.unsqueeze(0).unsqueeze(0)
            torch_us = _rounds_us(
                lambda: torch.nn.functional.scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa, scale=softmax_scale
                ),
                backend,
            )
            print(f"[perf][torch]    {_case_id(cfg)}: {torch_us:.3f} us | {flops / (torch_us * 1e-6) / 1e12:.1f} TFLOPS{suffix}")
            if torch_us > 0 and tl_us > 0:
                ratio = torch_us / tl_us
                verdict = f"speedup: {ratio:.2f}x" if ratio >= 1 else f"torch is {1 / ratio:.2f}x faster"
                print(f"[perf][compare] {_case_id(cfg)}: tilelang {tl_us:.3f} us vs torch {torch_us:.3f} us, {verdict}")
        except Exception as exc:  # torch 基准失败不影响 tilelang 性能结论
            print(f"[perf][torch] SDPA 基准执行失败, 跳过对比: {exc}")

    assert tl_us > 0, "性能计时结果异常 (<= 0 us)"
