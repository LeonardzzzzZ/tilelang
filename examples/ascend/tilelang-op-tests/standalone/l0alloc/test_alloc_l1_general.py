"""T.alloc_l1 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.alloc_l1(shape, dtype, scope="shared.l1")``（TileLang Ascend L1
分配），规格来源 ``docs/requirements/WIKI2026112414179487 T.alloc_l1.md``。
L1 在 Cube 的 ``__cbuf__`` buffer 上分配 tile buffer，用于存放 ``T.gemm`` 的
A/B 操作数或作 GM→L0 中转。

验证分层
--------
1. IR/源码层：源码含 ``__cbuf__``（codegen 将 shared.l1 -> __cbuf__）。
2. 容量边界：L1 容量 512 KiB。(512,512) fp16 = 512 KiB 满载应 lower 通过；
   超载负向用例走确定性守卫（见下）。
3. 运行正确性：L1 输入路径 GEMM（bf16）——L1 直传 ``T.gemm``（官方
   example_gemm.py:74 同款），与 torch matmul 比对。

容量守卫说明（同 L0A/L0B/L0C 的版本行为）
------------------------------------
历史行为：本版本前「超尺寸 L1」不自动报错（``alloc_l1`` 前端无检查；
buffer_addresses 只查放置**起始地址**）。**2026-12-08 实测：超载 L1 现在
会被 lower 拒绝（capacity 类异常），旧缺口已修复**——
``test_defect_l1_over_capacity_not_rejected`` 随之转绿并转为回归守护。
显式放置守卫（``T.annotate_buffer_addresses`` 越界 → ValueError,
annotations.py:92）仍作为确定性负向用例保留。

官方布局锚点（tilelang-asc 快照 + 社区主仓 + 开发确认的拷贝矩阵）：
- ``alloc_l1`` 前端无容量检查（只 sblock_alloc_buffer）。
- **T.copy 支持矩阵（2026-12-08 开发确认，GM→L1 为补漏确认）**：L1→L0A/B、
  L1→L0A/B_MX、L0C→GM、L0C→UB、UB→L1、**GM→L1**、GM→UB、UB→GM。
  **L1→UB 不在支持矩阵内**——
  本文件的消费链最终定型为 **GM→L1→L0A 单向 staging**（l0a/l0b 文件同款
  结构，全 dtype 服务器全绿），L1 数据出口只有 L1→L0A/B（读出需经 gemm
  →L0C）。此前两条路线均为出契约：L1→GM 直拷撞 ``MarkScalarDcacheBypass``
  （mark_scalar_dcache_bypass.cc:142 向量值 store 未实现，64 位 dtype 向量
  宽 1 不受影响）；L1→UB→GM 两跳则诱发"outside VF blocks cannot convert
  vector type uint8x8/int16x4"（**伪 codegen 缺口，已撤回诊断**——l0a
  文件 2-D (16,16) 全 dtype 含 8/16-bit 的 GM→L1→L0A 全绿证明与 dtype/
  维度无关，是路径本身出契约）。大 shape 因 L0A 64 KiB 上限按行切片消费。
- **L1 直传 gemm 是官方写法**：example_gemm.py 用 ``T.gemm(x_l1, w_l1, res,
  transpose_B=True)``；不需要显式 L0A/L0B staging（两条路径都有效）。
- dtype 表含 uint64/int64/bool 全 14 种——仅 IR 层（lower + 源码断言，不建
  NPU 张量），避开 aclnn 的 DT_UINT32/EZ1001 支持缺口。

上游 #4054（已解决，2026-12-08 复跑确认）
------------------------------------------
此前本文件 20 条 IR 用例的 GM↔L1 拷贝曾触发 #4054（SIMT 布局规划器缺
TargetContext，target.cc:219）；上游修复合入后 #4054 消失，pipeline 前进到
下一站才暴露上述 MarkScalarDcacheBypass 缺口（本文件全程保持裸 lower，
从未加过 workaround）。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/l0alloc/test_alloc_l1_general.py -v

IR/容量用例只需 tilelang + ascend target（无 NPU 也跑）；运行用例需 NPU
（无则 skip）。
"""
import pytest
import torch

import tilelang
import tilelang.ascend.language as T


# ---------------------------------------------------------------------------
# NPU 设备检测（仅运行用例需要）
# ---------------------------------------------------------------------------
# ascend kernel 编译在 NPU 上；无 torch_npu 的机器收集阶段不应报错。

def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401  # 导入即注册 npu 设备
    except Exception:
        pass
    return hasattr(torch, "npu") and torch.npu.is_available()


# L1 容量：512 KiB。
_L1_BYTES = 512 * 1024

# L0A 容量：64 KiB（消费链 L1→L0A 的切片上限）。
_L0A_BYTES = 64 * 1024

# dtype 位宽（字节/元素），用于按行估算切片。
_ELEM_BITS = {
    "uint8": 8, "int8": 8, "uint16": 16, "int16": 16, "uint32": 32,
    "int32": 32, "uint64": 64, "int64": 64, "float16": 16, "float32": 32,
    "bfloat16": 16, "float8_e4m3fn": 8, "float8_e5m2": 8, "bool": 8,
}


def _l0a_rows(shape, dtype):
    """L1→L0A 消费切片的行数：不超过 L0A 64 KiB，小 shape 全量。"""
    per_row = shape[1] * _ELEM_BITS[dtype] // 8
    return min(shape[0], max(1, _L0A_BYTES // per_row))

# 规格支持表：L1 为通用共享 buffer，整张 14 种（IR 层 only）。
_DTYPES = [
    "uint8", "int8", "uint16", "int16", "uint32", "int32",
    "uint64", "int64", "float16", "float32", "bfloat16",
    "float8_e4m3fn", "float8_e5m2", "bool",
]


class AllocCase:
    __slots__ = ("id", "kind", "shape", "dtype")

    def __init__(self, id, kind, shape, dtype):
        self.id = id
        self.kind = kind
        self.shape = tuple(shape)
        self.dtype = dtype


CASES = [
    # ---- dtype 泛化（IR 层：L1 接受整张支持表，含 uint64/int64/bool）----
    # 2-D 形状，消费链 GM→L1→L0A（l0a 文件同款全绿结构，见文件头拷贝矩阵）。
    *[AllocCase(f"dtype_{d}", "ir", (16, 16), d) for d in _DTYPES],

    # ---- shape 泛化（IR 层）----
    AllocCase("shape_min_16x16", "ir", (16, 16), "bfloat16"),
    AllocCase("shape_aligned_64x64", "ir", (64, 64), "bfloat16"),
    AllocCase("shape_unaligned_17x64", "ir", (17, 64), "bfloat16"),
    AllocCase("shape_2d_128x128", "ir", (128, 128), "float16"),
    # (512,512) float16 = 512 KiB，恰等于 L1 容量（满载）。
    AllocCase("capacity_full_512k", "ir", (512, 512), "float16"),

    # ---- 容量边界：显式放置到 L1 容量(524288)之外 -> ValueError ----
    # （超尺寸 L1 在本版本不自动报错，见文件头说明；负向用例走确定性守卫。）
    AllocCase("capacity_annot_over_512k", "error", (16, 16), "float16"),

    # ---- 运行正确性（L1 直传 GEMM）----
    AllocCase("runtime_gemm", "runtime", (64, 64), "bfloat16"),
]

# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _ir_kernel(shape, dtype):
    """GM→L1→L0A 单向 staging（l0a/l0b 文件同款，全 dtype 服务器全绿）。

    T.copy 支持矩阵（2026-12-08 开发确认）：L1→L0A/B、L1→L0A/B_MX、
    L0C→GM、L0C→UB、UB→L1、GM→UB、UB→GM——**L1→UB 不支持**（此前用过的
    L1→UB→GM 两跳与 L1→GM 直拷均出契约，前者诱发伪 codegen 缺口、后者撞
    MarkScalarDcacheBypass）。L1 出口只有 L1→L0A/B。大 shape 因 L0A 64 KiB
    上限按行切片消费（切片保持 L1 分配活跃）。"""
    rows = _l0a_rows(shape, dtype)

    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            l1 = T.alloc_l1(shape, dtype)
            l0 = T.alloc_l0a((rows, shape[1]), dtype)
            T.copy(A, l1)
            T.copy(l1[:rows, :], l0)

    return kernel


def _placed_ir_kernel(shape, dtype, l1_address):
    """显式放置 L1 到指定字节地址；地址 >= 容量(524288) 时
    T.annotate_buffer_addresses 抛 ValueError（annotations.py:92）。
    异常在 @T.prim_func 即时求值阶段抛出，lower 不会执行到。"""
    rows = _l0a_rows(shape, dtype)

    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            l1 = T.alloc_l1(shape, dtype)
            T.annotate_buffer_addresses({l1: l1_address})
            l0 = T.alloc_l0a((rows, shape[1]), dtype)
            T.copy(A, l1)
            T.copy(l1[:rows, :], l0)

    return kernel


def _gemm_kernel(m, n, k, dtype):
    """官方同构：GM→L1 staging，L1 直传 T.gemm（example_gemm.py:74 同款），
    L0C→GM 回读。"""
    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((n, k), dtype),
        C: T.Tensor((m, n), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((m, k), dtype)
            b_l1 = T.alloc_l1((n, k), dtype)
            acc = T.alloc_l0c((m, n), "float32")
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, C)

    return kernel

# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_alloc_l1_general(case):
    if case.kind == "ir":
        fn = _ir_kernel(case.shape, case.dtype)
        src = tilelang.lower(fn, target="ascend").kernel_source
        assert "__cbuf__" in src, f"{case.id}: 源码无 __cbuf__ 指针\n{src[:400]}"

    elif case.kind == "error":
        # 显式放置 L1 到 524288 >= 容量 524288 -> ValueError（含 "capacity"）。
        # 该异常在 kernel 构造（@T.prim_func 即时求值, annotations.py:93）阶段
        # 即抛出：构造与 lower 都收进 pytest.raises 上下文。
        with pytest.raises(Exception, match="capacity"):
            fn = _placed_ir_kernel(case.shape, case.dtype, _L1_BYTES)
            tilelang.lower(fn, target="ascend")

    elif case.kind == "runtime":
        if not _npu_available():
            pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
        npu_device = torch.device("npu")
        m, n = case.shape
        k = m
        compiled = tilelang.compile(_gemm_kernel(m, n, k, case.dtype),
                                    target="ascend", out_idx=2)
        tdt = getattr(torch, case.dtype)
        a = torch.randn(m, k, dtype=torch.float32).to(tdt).to(npu_device)
        b = torch.randn(n, k, dtype=torch.float32).to(tdt).to(npu_device)
        c = compiled(a, b)
        torch.npu.synchronize()
        ref = (a.cpu().float() @ b.cpu().float().T)
        assert torch.allclose(c.cpu(), ref, rtol=2e-2, atol=2e-2), (
            f"{case.id}: GEMM 结果不一致，最大误差 "
            f"{float((c.cpu() - ref).abs().max()):.6e}"
        )

    else:
        raise AssertionError(f"未定义的 kind: {case.kind}")


# ---------------------------------------------------------------------------
# 已关闭的缺陷（2026-12-08 实测转绿，用例转为回归守护；名称保留历史语义）
# ---------------------------------------------------------------------------
# (1024,1024) fp16 L1 = 2 MiB > 512 KiB 容量。旧版本静默通过（本文件曾以
# 直接 FAIL 留档）；当前版本 lower 会抛 capacity 类异常（上游补上了尺寸
# 拒绝）→ 本用例 PASS。保留断言“超载必须报错”作为回归守护，上游退化即红。

def test_defect_l1_over_capacity_not_rejected():
    fn = _ir_kernel((1024, 1024), "float16")  # L1 = 2 MiB > 512 KiB
    with pytest.raises(Exception, match="capacity|exceed|insufficient"):
        tilelang.lower(fn, target="ascend")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))