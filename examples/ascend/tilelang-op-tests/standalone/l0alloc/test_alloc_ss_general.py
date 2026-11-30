"""T.alloc_ss 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.alloc_ss(shape, dtype="uint32")``（TileLang Ascend 跨核标量
SRAM），规格来源 ``docs/requirements/WIKI2026112414179474 T.alloc_ss.md``。
分配一块 AIC 与两个 AIV 共享的标量 SRAM（storage scope ``shared.ss``，设备代码
``volatile __ssbuf__``，codegen_ascend.cc:170）。SS 池 3072 B、32B 对齐、只能
标量访问 uint32/uint64（无 VF/DMA/原子）。官方参考
``testing/ascend/language/test_tilelang_ascend_ss.py`` 与
``examples/ascend/flashmla/kernel.py:577-629``（SS flag 驱动 clear_accum 原型）。

验证分三层
----------
1. IR/源码层：``lower(...).kernel_source`` 含 ``shared.ss`` / ``__ssbuf__``；
   SSR 标量写读、``T.view`` 打包 uint64 可 lower。
2. 负向约束（与官方一致，``T.alloc_ss`` 调用即抛 ValueError，无需 lower）：
   - dtype 非 uint32/uint64 → ``"uint32 or uint64"``；
   - 单 buffer 超 3072 B → ``"3072"``（frontend, allocate.py:68）；
   - 尺寸 0 → ``"positive"``；动态 shape（tirx.Var 维度）→ ``"static shape"``；
   - 注意还有第二道 lower 期总量检查（多 buffer 合计 > 3072 → InternalError，
     官方有空基对齐断言；本文件不覆盖多 buffer）。
3. 运行正确性：AIV 写 flag 到 SS → AIC 经 uint64 view 打包读取 → 二次
   T.gemm 的 clear_accum 由 flag 驱动（需 CANN 9.3 的 MIX 1:2）。flag=0 → 两次
   累加 = 2AB；flag=1 → 第二次清累加 = AB。

上游 #4054 备注（TargetContext）
-------------------------------
runtime kernel 在 MixedKernel 内做 GM→L1 拷贝（官方 nd2nz_matmul/padded_nz/
fractal_storage_integration 同款结构，CI 通过），预计不触发 #4054 的 SIMT 布局
规划器；若 server 出现 "Target context required"，给 lower/compile 加
``with tvm.target.Target("ascend"):`` 包装即可（l1 已实测）。

判定基准
--------
- 源码：含 ``shared.ss`` 或 ``__ssbuf__``。
- 负向：``pytest.raises(ValueError, match=...)``，文案见 CASES。
- 运行：``allclose(c, ref*times, rtol=2e-2, atol=2e-2)``。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/l0alloc/test_alloc_ss_general.py -v

IR/负向用例只需 tilelang + ascend target；运行用例需 NPU（无则 skip）。
"""
import pytest
import torch

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm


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


# SS 池容量：3072 B（MIX 1:2 组）。
_SS_BYTES = 3 * 1024


class SsCase:
    """一个 T.alloc_ss 泛化用例。

    参数
    ----
    id    : 用例标识。
    kind  : "ir"（源码断言）/ "error"（期望 ValueError）/ "runtime"（数值）。
    shape : SS 形状。
    dtype : 元素类型。
    match : kind="error" 时的 ValueError 文案（官方文案，见文件头负向节）。
    """

    __slots__ = ("id", "kind", "shape", "dtype", "match")

    def __init__(self, id, kind, shape, dtype="uint32", match=None):
        self.id = id
        self.kind = kind
        self.shape = tuple(shape)
        self.dtype = dtype
        self.match = match or ""

    @property
    def dynamic(self):
        """shape 含非静态维度（tirx.Var），仅用于动态 shape 负向用例。"""
        return not all(isinstance(d, int) for d in self.shape)


CASES = [
    # ---- dtype 泛化（IR 层 only，uint32/uint64 是规格全表）----
    SsCase("dtype_uint32", "ir", (2,), "uint32"),
    SsCase("dtype_uint64", "ir", (1,), "uint64"),

    # ---- shape 泛化（IR 层）----
    SsCase("shape_single", "ir", (1,), "uint32"),
    SsCase("shape_two_slots", "ir", (2,), "uint32"),
    # (768,) uint32 = 3072 B，恰等于 SS 池容量（满载，frontend 允许）。
    SsCase("capacity_full_3k", "ir", (_SS_BYTES // 4,), "uint32"),

    # ---- 负向约束（frontend 调用即 ValueError，官方文案）----
    SsCase("error_int32", "error", (2,), "int32", match="uint32 or uint64"),
    SsCase("error_float32", "error", (2,), "float32", match="uint32 or uint64"),
    # (1024,) uint32 = 4096 B > 3072 B。
    SsCase("error_over_capacity", "error", (1024,), "uint32", match="3072"),
    SsCase("error_zero_extent", "error", (0,), "uint32", match="positive"),
    # 动态 shape（tilelang.tvm.tirx.Var 维度，官方同款拒绝路径）。
    SsCase("error_dynamic_shape", "error", ("dynamic",), "uint32",
           match="static shape"),

    # ---- 运行正确性（flag 驱动 clear_accum，需 CANN 9.3 MIX 1:2）----
    SsCase("runtime_flag_gemm", "runtime", (2,), "uint32"),
]

# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _ir_kernel(shape, dtype):
    """分配 SS + 标量写读，用于源码断言（__ssbuf__ / shared.ss）。

    官方 test_tilelang_ascend_ss.py 的 _publish_to_cube 同款结构（实测：SS
    必须挂在 MixedKernel 下且消费端落到 AIC，纯 T.Kernel(1) 会被 codegen
    :3134 "SS buffers require a MIX kernel with two AIVs" 拒绝）：
    MixedKernel(1) + L1 cube 拷贝 + AIV 分槽写 + AIC 标量读（Out[0] 无 sid 下标，
    与官方 out[i,0]=packed[0] 同构）。此地不再用 T.view：其位宽守恒约束
    （(1,) uint64 只能覆盖 64 位）对 (1,) uint32 / (768,) uint32 等 shape 不成立，
    会抛 ValueError；T.view 打包的 IR 覆盖由 runtime kernel 承担。shape 元素数
    < 2 时用 sid<n 守卫避免越界写。"""
    n = 1
    for d in shape:
        n *= d

    @T.prim_func
    def kernel(seed: T.Tensor((16, 16), "float16"), Out: T.Tensor((2,), dtype)):
        with T.MixedKernel(1) as (_, sid):
            words = T.alloc_ss(shape, dtype)
            cube = T.alloc_l1((16, 16), "float16")
            T.copy(seed, cube)
            if sid < n:
                words[sid] = T.Cast(dtype, 1)
            Out[0] = words[0]

    return kernel


def _flag_gemm_kernel(m, n, k, src_dtype="bfloat16"):
    """flag 驱动 clear_accum：AIV 写 SS flag → AIC uint64 view 打包读 → 二次 gemm。

    结构与 examples/ascend/flashmla/kernel.py:577-649 同款（ss[sid] 写 +
    两次 T.gemm 由 clear 控制），并采用官方 nd2nz_matmul 的
    MixedKernel + GM→L1 + L0C 骨架。依赖 automatic cross-core 同步。"""
    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), src_dtype),
        B: T.Tensor((n, k), src_dtype),
        Flag: T.Tensor((2,), "uint32"),
        C: T.Tensor((m, n), "float32"),
    ):
        with T.MixedKernel(1) as (_, sid):
            ss = T.alloc_ss((2,), "uint32")
            pairs = T.view(ss, shape=(1,), dtype="uint64")
            a_l1 = T.alloc_l1((m, k), src_dtype)
            b_l1 = T.alloc_l1((n, k), src_dtype)
            acc = T.alloc_l0c((m, n), "float32")
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            ss[sid] = Flag[sid]
            clear = pairs[0] != T.uint64(0)
            T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
            T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=clear)
            T.copy(acc, C)

    return kernel

# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_alloc_ss_general(case):
    if case.kind == "ir":
        # 运行/IR 共用双 dtype 都走源码断言；buffer 用 T.view 打包的 uint64 读
        # 不在本 kernel（见 runtime），这里只验 scope 与标量访问可 lower。
        src = tilelang.lower(_ir_kernel(case.shape, case.dtype),
                             target="ascend").kernel_source
        assert "shared.ss" in src or "__ssbuf__" in src, (
            f"{case.id}: 源码无 shared.ss / __ssbuf__\n{src[:400]}")

    elif case.kind == "error":
        # 官方同款：frontend 在 T.alloc_ss 调用处直接 ValueError（无需 lower）。
        if case.dynamic:
            shape = (tvm.tirx.Var("n", "int32"),)
        else:
            shape = case.shape
        with pytest.raises(ValueError, match=case.match):
            T.alloc_ss(shape, case.dtype)

    elif case.kind == "runtime":
        if not _npu_available():
            pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
        npu_device = torch.device("npu")
        m = n = k = 64
        # 不要传 pass_configs！默认 auto_schedule 会把 MixedKernel frame 展开成
        # CUBE/VECTOR 块（codegen 据此判 kMix + 两 AIV）；实测之前显式关闭
        # auto_schedule 导致 SS 检查 "requires a MIX kernel with two AIVs" 崩。
        # 跨核 flag 发布顺序由 SS 读后写数据依赖驱动 automatic sync 保证。
        compiled = tilelang.compile(
            _flag_gemm_kernel(m, n, k), target="ascend", out_idx=3)
        a = torch.randn(m, k, dtype=torch.float32).to(torch.bfloat16).to(npu_device)
        b = torch.randn(n, k, dtype=torch.float32).to(torch.bfloat16).to(npu_device)
        ref = a.cpu().float() @ b.cpu().float().T
        # flag=0 → 两次累加 = 2AB；flag=1 → 第二次 clear_accum=True = AB。
        for flag, times in ((0, 2.0), (1, 1.0)):
            # uint32 输入在 NPU 上避开 aclnn：uint8 拷贝 + 纯 view 重定型。
            flag_bytes = torch.tensor(
                [flag, 0, 0, 0, flag, 0, 0, 0], dtype=torch.uint8).to(npu_device)
            f = flag_bytes.view(torch.uint32)  # (2,) uint32, 无 aclnn
            c = compiled(a, b, f)
            torch.npu.synchronize()
            expected = ref * times
            assert torch.allclose(c.cpu(), expected, rtol=2e-2, atol=2e-2), (
                f"{case.id}: flag={flag} 结果不一致，最大误差 "
                f"{float((c.cpu() - expected).abs().max()):.6e}"
            )

    else:
        raise AssertionError(f"未定义的 kind: {case.kind}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))