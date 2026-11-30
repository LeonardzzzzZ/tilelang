"""T.alloc_l0c 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.alloc_l0c(shape, dtype, scope="shared.l0c", layout=True)``
（TileLang Ascend L0C 累加器分配），规格来源
``docs/requirements/WIKI2026112414179460 T.alloc_l0c.md``。L0C 在 Cube 的
``__cc__`` buffer 上分配累加器 tile，默认 ``layout=True`` 套用固定 L0C 分形
布局 ``[.., N/16, M/16, 16, 16]``，结果经 ``T.copy`` 搬到 GM（copy_op 支持
L0C→UB/GM）。

验证分层
--------
1. IR/源码层：源码含 ``__cc__``（codegen_ascend.cc 将 shared.l0c -> __cc__）。
2. 容量边界：L0C 容量 256 KiB（kAscendL0CMemoryBytes）。(256,256) fp32 = 256 KiB
   满载应 lower 通过；超载的负向用例走确定性守卫（见 3）。
3. 运行正确性：K 分段累加（``clear_accum=(kk==0)``），与整段 matmul 比对。

容量守卫说明（同 L0A/L0B 的版本行为）
------------------------------------
本版本上「超尺寸 L0 分配」通常不会自动报错：buffer_addresses 的
``address < capacity`` 只查放置**起始地址**，单个超大 buffer 从地址 0 起放即
静默通过；gemm 路径还有 sub-K 切分兜底。唯一确定性触发容量守护的路径是显式
``T.annotate_buffer_addresses`` 把放置地址设到容量之外 →
ValueError("…must be below the capacity", annotations.py:92)。超载是否被 gemm
路径自然拒绝由 ``test_defect_l0c_over_capacity_not_rejected`` 直接断言（不豁免）：
当前若不报错则直接 FAIL。

官方布局锚点（tilelang-asc 快照 + 社区主仓）：
- ``alloc_l0c`` 前端无容量检查（只 sblock_alloc_buffer）。
- **layout=False 的限制（实测发现）**：``layout=False`` 时不挂 L0C 规范布局
  layout_map（allocate.py:101-105），而 L0C→UB/GM 回读强制要求源为规范 Ascend
  L0C 布局（copy.cc:714/882 的 ICHECK）→ ``layout=False`` + 回读在 lower 阶段
  直接 InternalError。官方全部 alloc_l0c 用例均用默认 layout=True。故测试对
  layout=False 仅做写-only 变体（gemm 写入、不回读）；若规格要求 layout=False
  可回读，属规格与实现的缺口（限制未在 docstring 说明 + 报错为 InternalError
  而非分配期 ValueError）。
- L0C→GM 回读是受支持路径（copy_op L0C→UB/GM），gemm 产出经 acc 回读 C 与官方
  test_tilelang_ascend_copy_oob.py 同构。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/l0alloc/test_alloc_l0c_general.py -v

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


# L0C 容量：256 KiB（target_utils.h kAscendL0CMemoryBytes）。
_L0C_BYTES = 256 * 1024

# 规格确认支持表：fp16/bf16 规格标注 "?"，不纳入合法表。
_DTYPES = ["float32", "int32"]


class AllocCase:
    __slots__ = ("id", "kind", "shape", "dtype", "layout", "readback")

    def __init__(self, id, kind, shape, dtype, layout=True, readback=True):
        self.id = id
        self.kind = kind
        self.shape = tuple(shape)
        self.dtype = dtype
        self.layout = layout
        self.readback = readback


CASES = [
    # ---- dtype（确认支持的类型，IR 层）----
    *[AllocCase(f"dtype_{d}", "ir", (64, 64), d) for d in _DTYPES],

    # ---- layout 开关（IR 层）----
    AllocCase("layout_true", "ir", (64, 64), "float32", layout=True),
    # layout=False 时不挂 L0C 规范布局 layout_map（allocate.py:101-105），而
    # L0C→UB/GM 回读强制要求规范布局（copy.cc:714/882 ICHECK）→ 回读组合不
    # 可用。故用写-only 变体（gemm 写入、不回读）验证语言层接受该参数。
    AllocCase("layout_false", "ir", (64, 64), "float32", layout=False, readback=False),

    # ---- 容量边界 ----
    # (256,256) float32 = 256 KiB，恰等于 L0C 容量（满载）。
    # 风险标注：满载 L0C 同时 L0A/L0B=(256,64) fp32=64 KiB 也满载，k=64 由
    # gemm 路径 sub-K 切分吸收；若此用例意外红，优先怀疑此处而非 kernel。
    AllocCase("capacity_full_256k", "ir", (256, 256), "float32"),

    # ---- 容量边界负向：显式放置到 L0C 容量(262144)之外 -> ValueError ----
    AllocCase("capacity_annot_over_256k", "error", (16, 16), "float32"),

    # ---- 运行正确性（K 分段累加）----
    AllocCase("runtime_accumulate", "runtime", (64, 64), "float32"),
]

# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _ir_kernel(shape, dtype, layout=True, tile_k=64, readback=True):
    """GM→L1→L0A/L0B staging + T.gemm 产出到 L0C，可选 L0C→GM 回读。
    L0A/L0B 显式 staging（与 L0A/L0B 测试同款，已验证路径）。readback=False 用于
    layout=False（L0C 无规范布局，回读路径 ICHECK 拒绝，见文件头）。"""
    m, n = shape

    @T.prim_func
    def kernel(
        A: T.Tensor((m, tile_k), dtype),
        B: T.Tensor((n, tile_k), dtype),
        C: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((m, tile_k), dtype)
            b_l1 = T.alloc_l1((n, tile_k), dtype)
            a_l0 = T.alloc_l0a((m, tile_k), dtype)
            b_l0 = T.alloc_l0b((n, tile_k), dtype)
            acc = T.alloc_l0c((m, n), dtype, layout=layout)
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=True)
            if readback:
                T.copy(acc, C)

    return kernel


def _placed_ir_kernel(shape, dtype, l0c_address):
    """显式放置 L0C 到指定字节地址；地址 >= 容量(262144) 时
    T.annotate_buffer_addresses 抛 ValueError（annotations.py:92）。
    异常在 @T.prim_func 即时求值阶段抛出，lower 不会执行到。"""
    m, n = shape

    @T.prim_func
    def kernel(
        A: T.Tensor((m, 64), dtype),
        B: T.Tensor((n, 64), dtype),
        C: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((m, 64), dtype)
            b_l1 = T.alloc_l1((n, 64), dtype)
            a_l0 = T.alloc_l0a((m, 64), dtype)
            b_l0 = T.alloc_l0b((n, 64), dtype)
            acc = T.alloc_l0c((m, n), dtype)
            T.annotate_buffer_addresses({acc: l0c_address})
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, C)

    return kernel


def _accum_kernel(m, n, k, kc, dtype):
    """K 分段累加：acc 跨段保持（clear_accum 仅第一段），验证 L0C 累加语义。"""
    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((n, k), dtype),
        C: T.Tensor((m, n), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((m, kc), dtype)
            b_l1 = T.alloc_l1((n, kc), dtype)
            a_l0 = T.alloc_l0a((m, kc), dtype)
            b_l0 = T.alloc_l0b((n, kc), dtype)
            acc = T.alloc_l0c((m, n), "float32")
            for kk in T.serial(k // kc):
                T.copy(A[0:m, kk * kc:(kk + 1) * kc], a_l1)
                T.copy(B[0:n, kk * kc:(kk + 1) * kc], b_l1)
                T.copy(a_l1, a_l0)
                T.copy(b_l1, b_l0)
                T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=(kk == 0))
            T.copy(acc, C)

    return kernel

# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_alloc_l0c_general(case):
    if case.kind == "ir":
        fn = _ir_kernel(case.shape, case.dtype, case.layout, readback=case.readback)
        src = tilelang.lower(fn, target="ascend").kernel_source
        assert "__cc__" in src, f"{case.id}: 源码无 __cc__ 指针\n{src[:400]}"

    elif case.kind == "error":
        # 显式放置 L0C 到 262144 >= 容量 262144 -> ValueError（含 "capacity"）。
        # 异常在 kernel 构造（@T.prim_func 即时求值, annotations.py:93）阶段
        # 即抛出：构造与 lower 都收进 pytest.raises 上下文。
        with pytest.raises(Exception, match="capacity"):
            fn = _placed_ir_kernel(case.shape, case.dtype, _L0C_BYTES)
            tilelang.lower(fn, target="ascend")

    elif case.kind == "runtime":
        if not _npu_available():
            pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
        npu_device = torch.device("npu")
        m, n = case.shape
        k, kc = 128, 32
        dtype = "bfloat16"  # 仅输入；累加为 fp32
        compiled = tilelang.compile(_accum_kernel(m, n, k, kc, dtype),
                                    target="ascend", out_idx=2)
        tdt = getattr(torch, dtype)
        a = torch.randn(m, k, dtype=torch.float32).to(tdt).to(npu_device)
        b = torch.randn(n, k, dtype=torch.float32).to(tdt).to(npu_device)
        c = compiled(a, b)
        torch.npu.synchronize()
        ref = (a.cpu().float() @ b.cpu().float().T)
        assert torch.allclose(c.cpu(), ref, rtol=2e-2, atol=2e-2), (
            f"{case.id}: 累加结果不一致，最大误差 "
            f"{float((c.cpu() - ref).abs().max()):.6e}"
        )

    else:
        raise AssertionError(f"未定义的 kind: {case.kind}")


# ---------------------------------------------------------------------------
# 已知缺陷（直接 FAIL，不 xfail 豁免）：待上游验证/修复
# ---------------------------------------------------------------------------
# (320,320) float32 累加器 = 400 KiB > 256 KiB 容量。本版本 L0 分配超载通常
# 静默通过（buffer_addresses 只查放置起始地址；gemm 路径只对 L0A/L0B 做 sub-K
# 切分）。若 gemm 路径含 L0C 尺寸校验，本用例会转 PASS（届时按实际行为重新
# 归类）；当前断言期望报错，不报错即 FAIL。

def test_defect_l0c_over_capacity_not_rejected():
    fn = _ir_kernel((320, 320), "float32")  # L0C = 400 KiB > 256 KiB
    with pytest.raises(Exception, match="capacity|exceed|insufficient"):
        tilelang.lower(fn, target="ascend")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))