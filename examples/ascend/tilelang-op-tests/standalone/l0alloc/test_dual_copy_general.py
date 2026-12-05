"""T.dual_copy 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.dual_copy``（TileLang Ascend 双目标/对半搬运），规格来源
``docs/requirements/WIKI2026112414178409 T.dual_copy.md``。
真实签名（copy_op.py:53）：``dual_copy(src, dst, *, unit_flag_ctrl=None,
l2_cache_ctrl=0)``。把完整逻辑 tile 沿 M/N 对半切给两个 AIV 子核；四条路径：
L0C→UB（硬件双目标）、GM→UB / UB→GM / UB→L1（软件 per-AIV 拷贝）。
切分方向由源/目的**最后两维**（或一维的尾维）恰好一个 2:1 比例推断。

结构铁律（copy_op.py:62-70 docstring，SS 同族经验）：
- **dual_copy 是 mixed-kernel 操作，kernel 必须另有 Cube 侧工作**——纯
  Vector kernel 借 dual_copy 升双 AIV 明确不支持。本文件所有正向 kernel 用
  ``T.MixedKernel(1)`` + cube 侧锚（gemm 链或 GM→L1 seed 拷贝，官方
  nd2nz_matmul / padded_nz / SS `_publish_to_cube` 同款）；auto_schedule 默认
  开（勿显式关，SS 实测关掉会让 frame 不展开）。
- L0C→UB 要求秩 >= 2；N 切分要求完整 N 是 32 的倍数；静态完整维必须为偶。

负向（frontend 调用期 ValueError，无需 kernel 结构）：
- 秩不一致（一维 vs 二维）→ "both one-dimensional or both have rank"；
- 无唯一 2:1（双维同时减半=歧义）→ "Cannot infer dual_copy split direction"；
- L0C→UB dtype 不一致 → "dual_copy: src dtype (...) != dst dtype (...)"
  （仅 src scope 为 shared.l0c 时触发，dav-950 量化前转换限制）；
- 未知 l2_cache_ctrl 策略名 → "Unknown l2_cache_ctrl string ..."。

运行正确性：GM→UB→GM 往返数据不变；GEMM 写满 L0C → dual_copy L0C→UB →
UB→GM 写回，等于 GEMM 参考。

上游 #4054（已解决，2026-12-04 确认）
------------------------------------
实测（2026-11-26）：UB→L1 软件 dual copy 曾触发 #4054（布局推断走
InferSIMTLayout→GetVectorizeSize→Target::Current()，target.cc:219）——其余
路径 GM→UB/UB→GM/L0C→UB 走 MTE/DMA 不经 SIMT 规划器不受影响。**上游修复
已合入**，本文件保持裸 lower，path_ub_l1_m 复跑即应转绿（期间从未加过
workaround，与 l1 同策略）。
顺带修正：ub_l1 消费链**不再走 L1→GM 直拷（当前版本不支持）**，改为
L1→UB→GM 两跳（见 _ir_kernel ub_l1 分支）。runtime 走 lower_with_context
自带上下文不受影响。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/l0alloc/test_dual_copy_general.py -v

IR/负向用例只需 tilelang + ascend target；运行用例需 NPU（无则 skip）。
"""
import pytest
import torch

import tilelang
import tilelang.ascend.language as T


# ---------------------------------------------------------------------------
# NPU 设备检测（仅运行用例需要）
# ---------------------------------------------------------------------------

def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401  # 导入即注册 npu 设备
    except Exception:
        pass
    return hasattr(torch, "npu") and torch.npu.is_available()


class DualCopyCase:
    """一个 T.dual_copy 泛化用例。

    参数
    ----
    id    : 用例标识。
    kind  : "ir" / "error" / "runtime"。
    path  : 搬运路径 "l0c_ub" / "gm_ub" / "ub_gm" / "ub_l1"。
    split : 切分方向 "m" / "n"。
    dtype : 元素类型。
    full  : 完整 tile 形状。
    one_d : 一维软件路径（仅 gm_ub）。
    match : kind="error" 时的 ValueError 文案。
    """

    __slots__ = ("id", "kind", "path", "split", "dtype", "full", "one_d", "match")

    def __init__(self, id, kind, path, split="m", dtype="float32",
                 full=(64, 64), one_d=False, match=None):
        self.id = id
        self.kind = kind
        self.path = path
        self.split = split
        self.dtype = dtype
        self.full = tuple(full)
        self.one_d = one_d
        self.match = match or ""


CASES = [
    # ---- 四条支持路径（IR 层；l0c 路径带 gemm 生产者）----
    DualCopyCase("path_l0c_ub_m", "ir", "l0c_ub", "m", dtype="float16"),
    DualCopyCase("path_l0c_ub_n", "ir", "l0c_ub", "n", dtype="float16"),
    DualCopyCase("path_gm_ub_m", "ir", "gm_ub", "m"),
    DualCopyCase("path_gm_ub_n", "ir", "gm_ub", "n"),
    DualCopyCase("path_ub_gm_m", "ir", "ub_gm", "m"),
    DualCopyCase("path_ub_l1_m", "ir", "ub_l1", "m", dtype="bfloat16"),

    # ---- 一维软件路径 ----
    DualCopyCase("path_gm_ub_1d", "ir", "gm_ub", "m", full=(128,), one_d=True),

    # ---- 负向约束（frontend ValueError）----
    DualCopyCase("error_rank_mismatch", "error", "gm_ub",
                 match="both one-dimensional or both have rank"),
    # 双维同时减半（48:24 且 64:32）→ 切分方向歧义。
    DualCopyCase("error_no_2to1", "error", "gm_ub", full=(48, 64),
                 match="Cannot infer dual_copy split direction"),
    DualCopyCase("error_l0c_dtype_mismatch", "error", "l0c_ub",
                 match=r"dual_copy: src dtype \(float32\) != dst dtype \(float16\)"),
    DualCopyCase("error_unknown_l2_cache", "error", "gm_ub",
                 match="Unknown l2_cache_ctrl string"),

    # ---- 运行正确性 ----
    DualCopyCase("runtime_gm_ub_roundtrip", "runtime", "gm_ub", "m"),
    DualCopyCase("runtime_l0c_ub_gemm", "runtime", "l0c_ub", "m"),
]


# ---------------------------------------------------------------------------
# 区域辅助：完整 tile 与半 tile 形状
# ---------------------------------------------------------------------------

def _half_shape(full, split):
    if len(full) == 1:
        return (full[0] // 2,)
    r, c = full
    return (r // 2, c) if split == "m" else (r, c // 2)


# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------
# 正向 kernel 全部走 T.MixedKernel(1) + Cube 侧锚（gemm 链或 GM→L1 seed 拷贝）：
# dual_copy 是 mixed-kernel 操作，纯 Vector kernel 不被支持（见文件头）。

def _ir_kernel(case):
    """各路径的最小 lower 用例（MixedKernel + Cube 锚）。"""
    full = case.full
    dt = case.dtype
    half = _half_shape(full, case.split)

    if case.path == "l0c_ub":
        # gemm 生产者（Cube）+ 硬件双目标 L0C→UB（nd2nz_matmul 同款骨架）。
        m, n = full
        k = 64

        @T.prim_func
        def kernel(A: T.Tensor((m, k), dt), B: T.Tensor((n, k), dt),
                   C: T.Tensor(half, "float32")):
            with T.MixedKernel(1):
                a = T.alloc_l1((m, k), dt)
                b = T.alloc_l1((n, k), dt)
                acc = T.alloc_l0c((m, n), "float32")
                s = T.alloc_shared(half, "float32")
                T.copy(A, a)
                T.copy(B, b)
                T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
                T.dual_copy(acc, s)
                T.copy(s, C)

    elif case.path == "gm_ub":
        if case.one_d:
            @T.prim_func
            def kernel(seed: T.Tensor((16, 16), "float16"),
                       A: T.Tensor(full, dt), C: T.Tensor(half, dt)):
                with T.MixedKernel(1):
                    cube = T.alloc_l1((16, 16), "float16")
                    T.copy(seed, cube)
                    s = T.alloc_shared(half, dt)
                    T.dual_copy(A, s)
                    T.copy(s, C)
        else:
            @T.prim_func
            def kernel(seed: T.Tensor((16, 16), "float16"),
                       A: T.Tensor(full, dt), C: T.Tensor(half, dt)):
                with T.MixedKernel(1):
                    cube = T.alloc_l1((16, 16), "float16")
                    T.copy(seed, cube)
                    s = T.alloc_shared(half, dt)
                    T.dual_copy(A, s)
                    T.copy(s, C)

    elif case.path == "ub_gm":
        @T.prim_func
        def kernel(seed: T.Tensor((16, 16), "float16"),
                   A: T.Tensor(half, dt), C: T.Tensor(full, dt)):
            with T.MixedKernel(1):
                cube = T.alloc_l1((16, 16), "float16")
                T.copy(seed, cube)
                s = T.alloc_shared(half, dt)
                T.copy(A, s)
                T.dual_copy(s, C)

    else:  # ub_l1
        @T.prim_func
        def kernel(A: T.Tensor(half, dt), C: T.Tensor(full, dt)):
            with T.MixedKernel(1):
                cube = T.alloc_l1(full, dt)
                s = T.alloc_shared(half, dt)
                s_full = T.alloc_shared(full, dt)   # L1→UB→GM 中转
                T.copy(A, s)
                T.dual_copy(s, cube)
                T.copy(cube, s_full)   # L1→UB（L1→GM 直拷当前版本不支持）
                T.copy(s_full, C)      # UB→GM

    return kernel


def _error_kernel(case):
    """负向用例：frontend 在 dual_copy 调用处抛 ValueError（无需 MIX 结构）。"""
    dt = case.dtype

    if case.id == "error_rank_mismatch":
        # 源一维、目的二维 → 秩不一致（copy_op.py:120）。
        @T.prim_func
        def kernel(A: T.Tensor((64,), dt), C: T.Tensor((32, 64), dt)):
            with T.Kernel(1):
                s = T.alloc_shared((32, 64), dt)
                T.dual_copy(A, s)
                T.copy(s, C)

    elif case.id == "error_no_2to1":
        # (48,64)→(24,32)：双维同时减半 → 切分方向歧义（copy_op.py:132）。
        # 注意 (48,48)→(24,48) 是合法 M 切分，不报错（草稿初版即此误）。
        @T.prim_func
        def kernel(A: T.Tensor((48, 64), dt), C: T.Tensor((24, 32), dt)):
            with T.Kernel(1):
                s = T.alloc_shared((24, 32), dt)
                T.dual_copy(A, s)
                T.copy(s, C)

    elif case.id == "error_l0c_dtype_mismatch":
        # L0C float32 → UB float16：cc->ub 双目标不支持类型转换（copy_op.py:146）。
        @T.prim_func
        def kernel(C: T.Tensor((32, 64), "float16")):
            with T.Kernel(1):
                qk = T.alloc_l0c((64, 64), "float32")
                s = T.alloc_shared((32, 64), "float16")
                T.dual_copy(qk, s)
                T.copy(s, C)

    else:  # error_unknown_l2_cache
        # 未知策略名（copy_op.py:226，大小写不敏感 + 后缀匹配均落空）。
        @T.prim_func
        def kernel(A: T.Tensor((64, 64), dt), C: T.Tensor((32, 64), dt)):
            with T.Kernel(1):
                s = T.alloc_shared((32, 64), dt)
                T.dual_copy(A, s, l2_cache_ctrl="bogus_policy")
                T.copy(s, C)

    return kernel


def _roundtrip_kernel(full, dtype):
    """GM→UB→GM 往返：A（完整）→ s（半 tile）→ C（完整），C 应等于 A。

    seed GM→L1 拷贝是 Cube 侧锚（dual_copy 的 mixed-kernel 契约）。"""
    half = _half_shape(full, "m")

    @T.prim_func
    def kernel(A: T.Tensor(full, dtype), seed: T.Tensor((16, 16), "float16"),
               C: T.Tensor(full, dtype)):
        with T.MixedKernel(1):
            cube = T.alloc_l1((16, 16), "float16")
            T.copy(seed, cube)
            s = T.alloc_shared(half, dtype)
            T.dual_copy(A, s)   # GM→UB：各子核搬一半
            T.dual_copy(s, C)   # UB→GM：各子核写回一半

    return kernel


def _l0c_gemm_kernel(m, n, k, dtype="float16"):
    """GEMM 写满 L0C → dual_copy L0C→UB（硬件双目标）→ UB→GM 写回完整 C。"""
    half = (m // 2, n)

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((n, k), dtype),
        C: T.Tensor((m, n), "float32"),
    ):
        with T.MixedKernel(1):
            a = T.alloc_l1((m, k), dtype)
            b = T.alloc_l1((n, k), dtype)
            acc = T.alloc_l0c((m, n), "float32")
            s = T.alloc_shared(half, "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            T.dual_copy(acc, s)   # L0C→UB 硬件双目标
            T.dual_copy(s, C)     # UB→GM 写回完整 C

    return kernel

# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_dual_copy_general(case):
    if case.kind == "ir":
        # 保持裸 lower（期间从未加过 workaround）：path_ub_l1_m 曾是 #4054
        # 的已知触发，上游修复已合入（2026-12-04），复跑即应转绿。
        src = tilelang.lower(_ir_kernel(case), target="ascend").kernel_source
        assert src, f"{case.id}: lower 未产出源码"

    elif case.kind == "error":
        # frontend ValueError 在 dual_copy 调用（eager build）期抛出，
        # kernel 构造与 lower 都收进 pytest.raises。
        with pytest.raises(ValueError, match=case.match):
            tilelang.lower(_error_kernel(case), target="ascend")

    else:  # runtime
        if not _npu_available():
            pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
        device = torch.device("npu")

        if case.id == "runtime_gm_ub_roundtrip":
            full = case.full
            compiled = tilelang.compile(
                _roundtrip_kernel(full, case.dtype), target="ascend", out_idx=2)
            a = torch.randn(full, dtype=torch.float32).to(device)
            seed = torch.randn(16, 16, dtype=torch.float32).to(
                torch.float16).to(device)
            out = compiled(a, seed)
            torch.npu.synchronize()
            assert torch.allclose(out.cpu(), a.cpu(), rtol=1e-5, atol=1e-5), (
                f"{case.id}: 往返数据不一致，最大误差 "
                f"{float((out.cpu() - a.cpu()).abs().max()):.6e}"
            )

        else:  # runtime_l0c_ub_gemm
            m = n = k = 64
            compiled = tilelang.compile(
                _l0c_gemm_kernel(m, n, k), target="ascend", out_idx=2)
            a = torch.randn(m, k, dtype=torch.float32).to(
                torch.float16).to(device)
            b = torch.randn(n, k, dtype=torch.float32).to(
                torch.float16).to(device)
            ref = (a.cpu().float() @ b.cpu().float().T)
            out = compiled(a, b)
            torch.npu.synchronize()
            assert torch.allclose(out.cpu(), ref, rtol=2e-2, atol=2e-2), (
                f"{case.id}: 结果不一致，最大误差 "
                f"{float((out.cpu() - ref).abs().max()):.6e}"
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))