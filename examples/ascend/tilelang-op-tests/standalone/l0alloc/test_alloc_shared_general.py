"""T.alloc_shared 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.alloc_shared(shape, dtype, scope="shared.dyn")``（TileLang Ascend
UB 分配），规格来源 ``docs/requirements/WIKI2026112414179397 T.alloc_shared.md``。
默认动态共享域 ``shared.dyn`` → 设备代码 ``__ubuf__`` 指针（codegen_ascend.cc
codegen.cpp:173 映射 shared.dyn -> __ubuf__）。Ascend 不支持静态 ``shared``。

验证分三层
----------
1. IR/源码层：``lower(...).kernel_source`` 含 ``__ubuf__`` 与 buffer 名。
2. 容量/域边界：
   - 满载 (63488,) fp32 = 248 KiB = ``kAscendUBMemoryBytes``（target_utils.h:17）；
   - 裸写超尺寸 (63496,) fp32 = 253,984 B > 248 KiB **本版本不自动报错**（实测
     DID NOT RAISE）——与 L0A/L0B/L0C/L1 同为第五个 scope 复现同一缺陷：
     buffer_addresses 只查放置起始地址，merge_ub_allocations 的 end/bytes 检查
     仅在合并/调度路径触发，裸 kernel 不经过。唯一确定性触发容量守护的是显式
     ``T.annotate_buffer_addresses`` 放置到容量外 → ValueError（annotations.py:92，
     shared.dyn 在放置作用域表内）。该「不拒绝」以
     ``test_defect_ub_over_capacity_not_rejected`` 直接 FAIL（不豁免）留档。
   - 静态域 ``scope="shared"``：codegen 阶段 ``LOG(FATAL) "Static shared memory
     (scope='shared') is not supported on Ascend"``（codegen_ascend.cc:3105）。
     **该报错在 codegen（访问 .kernel_source）时触发**，error 分支必须连上
     ``.kernel_source`` 而非只调 lower（粗稿只 lower，会 DID NOT RAISE）。
3. 运行正确性：UB 往返 + SimtVF 向量加 ``c = a + b``。

上游 #4054 备注（TargetContext）
-------------------------------
本文件拷贝全部 GM/UB↔UB 界限（无 GM↔L1 全链），与已上板验证的 simd 文件同路径，
预计不触发 SIMT 布局规划器；若 server 出现 "Target context required"，给
lower/compile 加 ``with tvm.target.Target("ascend"):`` 包装即可（l1 已实测）。

判定基准
--------
- 源码：含 ``__ubuf__`` 与 buffer 名（``*ub``/``*buf`` 兜底，若 codegen 改名
  导致误报，删掉名字断言只留 ``__ubuf__``）。
- 容量：满载 lower 通过；超载 / 静态域抛异常（regex
  capacity|exceed|insufficient|Static shared）。
- 运行：``allclose(c, a + b, rtol=1e-5, atol=1e-5)``。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/l0alloc/test_alloc_shared_general.py -v

IR/容量用例只需 tilelang + ascend target；运行用例需 NPU（无则 skip）。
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


# UB 可用容量：248 KiB（target_utils.h kAscendUBMemoryBytes）。
_UB_BYTES = 248 * 1024

# 规格支持表：UB 为通用 buffer，整张 14 种（IR 层 only，不建 NPU 张量，
# 避开 aclnn 的 DT_UINT32/EZ1001 支持缺口）。
_DTYPES = [
    "uint8", "int8", "uint16", "int16", "uint32", "int32",
    "uint64", "int64", "float16", "float32", "bfloat16",
    "float8_e4m3fn", "float8_e5m2", "bool",
]


class AllocCase:
    """一个 T.alloc_shared 泛化用例。

    参数
    ----
    id    : 用例标识。
    kind  : "ir"（源码断言）/ "error"（期望抛错）/ "runtime"（数值）。
    shape : buffer 形状。
    dtype : 元素类型。
    scope : 存储域。
    """

    __slots__ = ("id", "kind", "shape", "dtype", "scope")

    def __init__(self, id, kind, shape, dtype, scope="shared.dyn"):
        self.id = id
        self.kind = kind
        self.shape = tuple(shape)
        self.dtype = dtype
        self.scope = scope


CASES = [
    # ---- dtype 泛化（IR 层）----
    *[AllocCase(f"dtype_{d}", "ir", (64,), d) for d in _DTYPES],

    # ---- shape 泛化（IR 层）----
    AllocCase("shape_min_1", "ir", (1,), "float16"),
    AllocCase("shape_align_17", "ir", (17,), "float16"),
    AllocCase("shape_nonpow2_1000", "ir", (1000,), "bfloat16"),
    AllocCase("shape_tile_4096", "ir", (4096,), "float32"),
    AllocCase("shape_2d_64x64", "ir", (64, 64), "float16"),
    AllocCase("shape_3d_4x8x16", "ir", (4, 8, 16), "float16"),

    # ---- 容量边界 ----
    # (63488,) float32 = 248 KiB，恰等于 UB 容量（满载）。
    AllocCase("capacity_full_248k", "ir", (_UB_BYTES // 4,), "float32"),
    # 超载负向：显式放置 UB 到 253952(>= 容量) -> ValueError；裸写超尺寸 UB 在
    # 本版本不自动报错（见文件头 + test_defect_ub_over_capacity_not_rejected）。
    AllocCase("capacity_annot_over_248k", "error", (16,), "float32"),

    # ---- 静态域报错（codegen 阶段 LOG(FATAL)）----
    AllocCase("scope_static_error", "error", (64,), "float16", scope="shared"),

    # ---- 运行正确性 ----
    AllocCase("runtime_vecadd", "runtime", (1024,), "float32"),
]

# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _ir_kernel(shape, dtype, scope):
    """分配 + GM→UB→GM 往返，用于源码断言（__ubuf__ + buffer 名）。"""
    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype), B: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            ub = T.alloc_shared(shape, dtype, scope=scope)
            T.copy(A, ub)
            T.copy(ub, B)

    return kernel


def _placed_ir_kernel(shape, dtype, ub_address):
    """显式放置 UB 到指定字节地址；地址 >= 容量(253952) 时
    T.annotate_buffer_addresses 抛 ValueError（annotations.py:92）。
    异常在 @T.prim_func 即时求值阶段抛出，lower 不会执行到。"""
    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype), B: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            ub = T.alloc_shared(shape, dtype)
            T.annotate_buffer_addresses({ub: ub_address})
            T.copy(A, ub)
            T.copy(ub, B)

    return kernel


def _runtime_kernel(n, threads=128):
    """SimtVF 向量加：c = a + b（UB 往返）。

    直接读 UB 的写法（官方 test_simtvf_arithmetic 是先 copy 到 fragment 再
    T.Parallel；若直读 UB 在本版本不被 SIMT 线程支持，改回 fragment 模式）。"""
    @T.prim_func
    def kernel(A: T.Tensor((n,), "float32"),
               B: T.Tensor((n,), "float32"),
               C: T.Tensor((n,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((n,), "float32")
            b = T.alloc_shared((n,), "float32")
            c = T.alloc_shared((n,), "float32")
            T.copy(A, a)
            T.copy(B, b)
            with T.SimtVF(threads=threads):
                for i in T.Parallel(n):
                    c[i] = a[i] + b[i]
            T.copy(c, C)

    return kernel

# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_alloc_shared_general(case):
    # IR / 容量 / 静态域用例只需 tilelang + ascend target；仅 runtime 需要 NPU。
    if case.kind == "ir":
        fn = _ir_kernel(case.shape, case.dtype, case.scope)
        src = tilelang.lower(fn, target="ascend").kernel_source
        assert "__ubuf__" in src, f"{case.id}: 源码无 __ubuf__ 指针\n{src[:400]}"
        assert "*ub" in src or "*buf" in src, f"{case.id}: 源码无 UB buffer 名"

    elif case.kind == "error":
        # 两类负向，机制不同：
        # 1) scope_static_error：codegen 阶段 LOG(FATAL)（codegen_ascend.cc:3105），
        #    必须连上 .kernel_source 才触发。
        # 2) capacity_annot_*：显式放置 UB 到 253952(>= 容量) -> ValueError
        #   （annotations.py:93），在 kernel 构造（@T.prim_func 即时求值）阶段
        #    抛出——构造与 lower 都收进 pytest.raises。
        if case.scope == "shared":
            fn = _ir_kernel(case.shape, case.dtype, "shared")
            with pytest.raises(Exception, match="Static shared"):
                tilelang.lower(fn, target="ascend").kernel_source
        else:
            with pytest.raises(Exception, match="capacity"):
                fn = _placed_ir_kernel(case.shape, case.dtype, _UB_BYTES)
                tilelang.lower(fn, target="ascend")

    elif case.kind == "runtime":
        if not _npu_available():
            pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
        npu_device = torch.device("npu")
        n = case.shape[0]
        compiled = tilelang.compile(_runtime_kernel(n), target="ascend", out_idx=2)
        a = torch.randn(n, dtype=torch.float32).to(npu_device)
        b = torch.randn(n, dtype=torch.float32).to(npu_device)
        c = compiled(a, b)
        torch.npu.synchronize()
        ref = (a + b).cpu()
        assert torch.allclose(c.cpu(), ref, rtol=1e-5, atol=1e-5), (
            f"{case.id}: 向量加结果不一致，最大误差 "
            f"{float((c.cpu() - ref).abs().max()):.6e}"
        )

    else:
        raise AssertionError(f"未定义的 kind: {case.kind}")


# ---------------------------------------------------------------------------
# 已知缺陷（直接 FAIL，不 xfail 豁免）：待上游修复
# ---------------------------------------------------------------------------
# 裸写超尺寸 UB（(63496,) fp32 = 253,984 B > 248 KiB）在 tilelang.lower 中静默
# 通过：buffer_addresses 只校验放置起始地址（address < capacity），merge 的
# end/bytes 检查仅合并/调度路径触发，裸 kernel 不经过——与 L0A/L0B/L0C/L1 同族
# 缺陷（至此五个 scope 全部复现）。当前实现不报错 → 本用例直接 FAIL；上游补上
# 尺寸检查后转 PASS。

def test_defect_ub_over_capacity_not_rejected():
    fn = _ir_kernel((_UB_BYTES // 4 + 8,), "float32", "shared.dyn")  # > 248 KiB
    with pytest.raises(Exception, match="capacity|exceed|insufficient"):
        tilelang.lower(fn, target="ascend").kernel_source


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))