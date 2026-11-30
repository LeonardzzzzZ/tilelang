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
本版本上「超尺寸 L1」不会自动报错：``alloc_l1``（allocate.py:27）只
sblock_alloc_buffer，无前端尺寸检查；buffer_addresses 的 ``address < capacity``
只查放置**起始地址**，单个超大 buffer 从地址 0 起放即静默通过。唯一确定性触发
容量守护的路径是显式 ``T.annotate_buffer_addresses`` 把放置地址设到容量之外 →
ValueError("…must be below the capacity", annotations.py:92)。超载是否被自然
拒绝由 ``test_defect_l1_over_capacity_not_rejected`` 直接断言（不豁免）：当前若
不报错则直接 FAIL。

官方布局锚点（tilelang-asc 快照 + 社区主仓）：
- ``alloc_l1`` 前端无容量检查（只 sblock_alloc_buffer）。
- **L1→GM 回读受支持**（普通共享 buffer，GM↔L1 标准 DMA），IR kernel 保留
  GM→L1→GM 全链（与 L0A/L0B 不同——它们没有 GM 回读路径）。
- **L1 直传 gemm 是官方写法**：example_gemm.py 用 ``T.gemm(x_l1, w_l1, res,
  transpose_B=True)``；不需要显式 L0A/L0B staging（两条路径都有效）。
- dtype 表含 uint64/int64/bool 全 14 种——仅 IR 层（lower + 源码断言，不建
  NPU 张量），避开 aclnn 的 DT_UINT32/EZ1001 支持缺口。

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
    """GM→L1→GM 全链。L1→GM 回读受支持（普通共享 buffer，标准 DMA）。"""
    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype), B: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            l1 = T.alloc_l1(shape, dtype)
            T.copy(A, l1)
            T.copy(l1, B)

    return kernel


def _placed_ir_kernel(shape, dtype, l1_address):
    """显式放置 L1 到指定字节地址；地址 >= 容量(524288) 时
    T.annotate_buffer_addresses 抛 ValueError（annotations.py:92）。
    异常在 @T.prim_func 即时求值阶段抛出，lower 不会执行到。"""
    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype), B: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            l1 = T.alloc_l1(shape, dtype)
            T.annotate_buffer_addresses({l1: l1_address})
            T.copy(A, l1)
            T.copy(l1, B)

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
# 已知缺陷（直接 FAIL，不 xfail 豁免）：待上游修复
# ---------------------------------------------------------------------------
# (1024,1024) fp16 L1 = 2 MiB > 512 KiB 容量。本版本 L1 分配超载静默通过
# （alloc_l1 无前端尺寸检查；buffer_addresses 只查放置起始地址，含 GM→L1→GM
# 全链带回读也一样）。对照同模块 alloc_ss 的前端尺寸检查与 UB merge 的字节
# 容量检查，L1 缺同等守卫，执行时会越界写入 512 KiB 物理区。当前实现不报错 →
# 本用例直接 FAIL；上游补上尺寸检查后转 PASS。

def test_defect_l1_over_capacity_not_rejected():
    fn = _ir_kernel((1024, 1024), "float16")  # L1 = 2 MiB > 512 KiB
    with pytest.raises(Exception, match="capacity|exceed|insufficient"):
        tilelang.lower(fn, target="ascend")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))