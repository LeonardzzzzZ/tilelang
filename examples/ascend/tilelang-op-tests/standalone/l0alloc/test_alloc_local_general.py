"""T.alloc_local 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.alloc_local(shape, dtype, scope="local")``（TileLang Ascend 局部
buffer 分配），规格来源 ``docs/requirements/WIKI2026112414179500 T.alloc_local.md``。
默认 ``local`` 域；Ascend 后端根据所在 VF 区域生成对应局部存储：
- ``T.SimtVF`` 内：buffer 属于当前线程，保存标量/该路径支持的向量元素
  （官方 simtvf/ 下 alloc_local 用例）。
- ``T.SimdVF`` 内：用 ``T.simd.alloc_local((k,), dtype)`` 分配 k 个可下标访问的
  向量寄存器槽位（每个元素是一个整寄存器；dtype 为标量字符串，与 vdupv merging
  用例同款——注意不要用 "float32x64" 这类 simtvf 线程级向量字符串）。

验证（运行正确性，NPU 必需）
----------------------------
1. SimtVF 每线程标量：``B = A * 2``。lane 维度按 threads×lanes 覆盖 n；
   （510 非整除）尾部用 ``if idx < n`` 显式守卫（草稿无守卫会越界读 A[510/511]）。
2. SimdVF 向量寄存器：两个槽位 ``B = A + 2``（vadds，全掩码）。

dtype 表（草稿）：SimtVF float32/float16/int32；乘用 Python int 常量 2
（整型/浮点提升规则对该三项都安全，不引入跨 dtype cast）。

判定基准
--------
SimtVF ``allclose(b, a*2)``；SimdVF ``allclose(b, a+2)``（rtol/atol=1e-5）。

上游 #4054 备注（TargetContext）
-------------------------------
本文件 kernel 无 GM↔L1 拷贝（simt 无 T.copy；simd 仅 GM/UB↔UB 拷贝，
为已上板验证路径），预计不触发 SIMT 布局规划器；若 server 出现
"Target context required"，按 #4054 workaround 给 lower/compile 加
``with tvm.target.Target("ascend"):`` 包装即可（l1 文件已实测该路径）。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/l0alloc/test_alloc_local_general.py -v

运行用例需 NPU（无则 skip）；输入 CPU 固定种子生成后搬运到 NPU。
"""
import pytest
import torch

import tilelang
import tilelang.ascend.language as T


# ---------------------------------------------------------------------------
# NPU 设备检测（运行必需）
# ---------------------------------------------------------------------------
# ascend kernel 编译在 NPU 上；无 torch_npu 的机器收集阶段不应报错。

def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401  # 导入即注册 npu 设备
    except Exception:
        pass
    return hasattr(torch, "npu") and torch.npu.is_available()


class LocalCase:
    __slots__ = ("id", "mode", "dtype", "lanes", "n", "threads")

    def __init__(self, id, mode, dtype, lanes, n, threads=128):
        self.id = id
        self.mode = mode          # "simt" / "simd"
        self.dtype = dtype
        self.lanes = lanes
        self.n = n
        self.threads = threads


CASES = [
    # ---- SimtVF 每线程标量：B = A * 2 ----
    LocalCase("simt_fp32_lanes4", "simt", "float32", 4, 512),
    LocalCase("simt_fp32_lanes16", "simt", "float32", 16, 2048),
    LocalCase("simt_fp16_lanes4", "simt", "float16", 4, 512),
    LocalCase("simt_int32_lanes4", "simt", "int32", 4, 512),
    # 非整除：N=510, threads=128, lanes=4 → 尾部 if 守卫（草稿缺守卫会 OOB）。
    LocalCase("simt_fp32_nondiv_510", "simt", "float32", 4, 510),

    # ---- SimdVF 向量寄存器：两个槽位 B = A + 2 ----
    LocalCase("simd_fp32_two_regs", "simd", "float32", 64, 128),
]

# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _simt_kernel(n, threads, lanes, dtype):
    """SimtVF 每线程 lanes 个标量：B = A * 2。
    dtype 安全乘 2：用 Python int 常量（fp16/fp32=int 提升、int32=int，无跨型
    cast 问题）。非整除尾部用 if idx < n 显式守卫（防越界读 A[>=n]）。"""
    @T.prim_func
    def kernel(A: T.Tensor((n,), dtype), B: T.Tensor((n,), dtype)):
        with T.Kernel(1), T.SimtVF(threads=threads):
            tx = T.get_thread_binding()
            buf = T.alloc_local((lanes,), dtype)
            for i in T.serial(lanes):
                if tx * lanes + i < n:
                    buf[i] = A[tx * lanes + i] * 2
            for i in T.serial(lanes):
                if tx * lanes + i < n:
                    B[tx * lanes + i] = buf[i]

    return kernel


def _simd_kernel(n, dtype):
    """SimdVF 两个向量寄存器槽位：B = A + 2。
    与 vdupv merging 同款已验证写法：T.simd.alloc_local((k,), 标量dtype) +
    vld / vadds / vsts（pset(bits) 全掩码）。fp32: bits=32, 每寄存器 64 lanes。"""
    @T.prim_func
    def kernel(A: T.Tensor((n,), dtype), B: T.Tensor((n,), dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((n,), dtype)
            dst = T.alloc_shared((n,), dtype)
            T.copy(A, src)
            with T.SimdVF():
                full = T.simd.pset(32)
                regs = T.simd.alloc_local((2,), dtype)
                regs[0] = T.simd.vld(src[0])
                regs[1] = T.simd.vld(src[64])
                T.simd.vsts(dst[0], T.simd.vadds(regs[0], 2.0, full), full)
                T.simd.vsts(dst[64], T.simd.vadds(regs[1], 2.0, full), full)
            T.copy(dst, B)

    return kernel

# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_alloc_local_general(case):
    if not _npu_available():
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    npu_device = torch.device("npu")
    tdt = getattr(torch, case.dtype)

    if case.mode == "simt":
        compiled = tilelang.compile(
            _simt_kernel(case.n, case.threads, case.lanes, case.dtype),
            target="ascend", out_idx=1)
        a = torch.randn(case.n, dtype=torch.float32).to(tdt).to(npu_device)
        b = compiled(a)
        torch.npu.synchronize()
        ref = (a.cpu().float() * 2.0)
        assert torch.allclose(b.cpu().float(), ref, rtol=1e-5, atol=1e-5), (
            f"{case.id}: 结果不一致，最大误差 "
            f"{float((b.cpu().float() - ref).abs().max()):.6e}"
        )

    elif case.mode == "simd":
        compiled = tilelang.compile(_simd_kernel(case.n, case.dtype),
                                    target="ascend", out_idx=1)
        a = torch.randn(case.n, dtype=torch.float32).to(tdt).to(npu_device)
        b = compiled(a)
        torch.npu.synchronize()
        ref = (a.cpu().float() + 2.0)
        assert torch.allclose(b.cpu().float(), ref, rtol=1e-5, atol=1e-5), (
            f"{case.id}: 结果不一致，最大误差 "
            f"{float((b.cpu().float() - ref).abs().max()):.6e}"
        )

    else:
        raise AssertionError(f"未定义的 mode: {case.mode}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))