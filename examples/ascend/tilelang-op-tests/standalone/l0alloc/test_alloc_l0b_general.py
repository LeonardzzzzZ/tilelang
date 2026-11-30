"""T.alloc_l0b 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.alloc_l0b(shape, dtype, scope="shared.l0b")``（TileLang Ascend
L0B 分配），规格来源 ``docs/requirements/WIKI2026112414179444 T.alloc_l0b.md``。
L0B 在 Cube 的 ``__cb__`` buffer 上分配 B 操作数 tile，布局由消费它的
``T.gemm`` 按 ``transpose_B`` 推导。

验证分层
--------
1. IR/源码层：源码含 ``__cb__``（codegen_ascend.cc 将 shared.l0b -> __cb__）。
2. 容量边界：L0A/L0B 容量 64 KiB（kAscendL0ABMemoryBytes）。本版本上「写-only
   超尺寸 L0B」不会自动报错：单个超大 buffer 从地址 0 起放，buffer_addresses
   的 ``address < capacity`` 只查起始地址；gemm 路径还有 sub-K 切分兜底
   （gemm_mad._compute_tile_k_sub 把大 K 切成子块）。唯一确定性触发容量守护的
   路径是显式 ``T.annotate_buffer_addresses`` 把放置地址设到容量之外 →
   ValueError("…must be below the 65536-byte capacity", annotations.py:92)。
   该「写-only 超尺寸不报错」是真实缺陷，以
   ``test_defect_l0b_over_capacity_not_rejected`` 直接 FAIL（不豁免）。
3. 运行正确性：显式 L1→L0B staging 后 GEMM（bf16），与官方
   test_tilelang_ascend_copy_oob.py 同构（L1→L0A/L0B + T.gemm + L0C→GM）。

官方布局锚点（tilelang-asc 快照 + 社区主仓）：
- ``alloc_l0b`` 前端无容量检查（只 sblock_alloc_buffer）。
- **L0B 无 GM 回读路径**：copy_op.py 仅支持 L1→L0A/L0B 与 L0C→UB/GM；官方
  所有 alloc_l0b 用例写入后必被 T.gemm 消费。故 IR kernel 采用 GM→L1→L0B
  单向 staging（不做 L0B→GM 回读），__cb__ 由 copy 目的指针保证出现。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/l0alloc/test_alloc_l0b_general.py -v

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


# L0A/L0B 容量：64 KiB（target_utils.h kAscendL0ABMemoryBytes）。
_L0B_BYTES = 64 * 1024

# 规格支持表：排除 int64/uint64/bool。
_DTYPES = [
    "uint8", "int8", "uint16", "int16", "uint32", "int32",
    "float16", "float32", "bfloat16", "float8_e4m3fn", "float8_e5m2",
]


class AllocCase:
    __slots__ = ("id", "kind", "shape", "dtype")

    def __init__(self, id, kind, shape, dtype):
        self.id = id
        self.kind = kind
        self.shape = tuple(shape)
        self.dtype = dtype


CASES = [
    # ---- dtype 泛化（IR 层：L0B 接受整张支持表）----
    *[AllocCase(f"dtype_{d}", "ir", (16, 16), d) for d in _DTYPES],

    # ---- shape 泛化（IR 层）----
    AllocCase("shape_aligned_64x64", "ir", (64, 64), "float16"),
    AllocCase("shape_unaligned_17x64", "ir", (17, 64), "float16"),
    # (256,128) float16 = 64 KiB，恰等于 L0B 容量（满载）。
    AllocCase("capacity_full_64k", "ir", (256, 128), "float16"),

    # ---- 容量边界：显式放置到 L0B 容量(65536)之外 -> ValueError ----
    # （写-only 超尺寸 L0B 在本版本不自动报错，见文件头说明。）
    AllocCase("capacity_annot_over_64k", "error", (16, 16), "float16"),

    # ---- IR 兜底：官方同构 gemm kernel 同时出现 __ca__/__cb__/__cc__ ----
    AllocCase("ir_gemm_cb", "ir_gemm", (64, 64), "bfloat16"),

    # ---- 运行正确性（显式 L1→L0B staging GEMM）----
    AllocCase("runtime_gemm", "runtime", (64, 64), "bfloat16"),
]

# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _ir_kernel(shape, dtype):
    """GM→L1→L0B 单向 staging。L0B 无 GM 回读路径（官方无先例），
    __cb__ 由 L1→L0B copy 的目的指针保证出现在源码。"""
    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            l1 = T.alloc_l1(shape, dtype)
            l0 = T.alloc_l0b(shape, dtype)
            T.copy(A, l1)
            T.copy(l1, l0)

    return kernel


def _placed_ir_kernel(shape, dtype, l0b_address):
    """显式放置 L0B 到指定字节地址；地址 >= 容量(65536) 时
    T.annotate_buffer_addresses 抛 ValueError（annotations.py:92）。"""
    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            l1 = T.alloc_l1(shape, dtype)
            l0 = T.alloc_l0b(shape, dtype)
            T.annotate_buffer_addresses({l0: l0b_address})
            T.copy(A, l1)
            T.copy(l1, l0)

    return kernel


def _gemm_kernel(m, n, k, dtype):
    """官方同构：GM→L1→L0A/L0B staging，T.gemm，L0C→GM
    （对照 test_tilelang_ascend_copy_oob.py）。"""
    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((n, k), dtype),
        C: T.Tensor((m, n), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((m, k), dtype)
            b_l1 = T.alloc_l1((n, k), dtype)
            a_l0 = T.alloc_l0a((m, k), dtype)
            b_l0 = T.alloc_l0b((n, k), dtype)
            acc = T.alloc_l0c((m, n), "float32")
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, C)

    return kernel

# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_alloc_l0b_general(case):
    if case.kind == "ir":
        fn = _ir_kernel(case.shape, case.dtype)
        src = tilelang.lower(fn, target="ascend").kernel_source
        assert "__cb__" in src, f"{case.id}: 源码无 __cb__ 指针\n{src[:400]}"

    elif case.kind == "ir_gemm":
        m, n = case.shape
        fn = _gemm_kernel(m, n, m, case.dtype)
        src = tilelang.lower(fn, target="ascend").kernel_source
        for token, label in (("__ca__", "L0A"), ("__cb__", "L0B"), ("__cc__", "L0C")):
            assert token in src, f"{case.id}: 源码无 {label} 指针 ({token})"

    elif case.kind == "error":
        # 显式放置 L0B 到 65536 >= 容量 65536 -> ValueError（含 "capacity"）。
        # 该异常在 kernel 构造（@T.prim_func 即时求值, annotations.py:93）阶段
        # 即抛出：构造与 lower 都收进 pytest.raises 上下文。
        with pytest.raises(Exception, match="capacity"):
            fn = _placed_ir_kernel(case.shape, case.dtype, _L0B_BYTES)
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
# 写-only 超尺寸 L0B（(512,128) fp16 = 128 KiB > 64 KiB 容量，L1 仅 128 KiB <
# 512 KiB 干净隔离）在 tilelang.lower 中静默通过：buffer_addresses 只校验放置
# 起始地址（address < capacity），不校验尺寸；gemm 路径由 sub-K 切分吸收（特性
# 而非错误）。对照同模块 alloc_ss 的前端尺寸检查与 UB 的 merge 字节容量检查，
# L0A/L0B/L1/L0C 缺同等守卫，执行时会越界写入 64 KiB 物理区。当前实现不报错 →
# 本用例直接 FAIL；上游补上尺寸检查后转 PASS。

def test_defect_l0b_over_capacity_not_rejected():
    fn = _ir_kernel((512, 128), "float16")  # L0B = 128 KiB > 64 KiB
    with pytest.raises(Exception, match="capacity|exceed|insufficient"):
        tilelang.lower(fn, target="ascend")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))