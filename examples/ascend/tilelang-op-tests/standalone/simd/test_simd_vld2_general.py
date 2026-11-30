"""T.simd.vld2 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.simd.vld2``（TileLang Ascend SIMD 双寄存器去交织加载），规格来源
``docs/requirements/WIKI2026112314072694 T.simd.vld2.md``。

被测语义
--------
``even, odd = T.simd.vld2(addr, dist="DINTLV_B16")`` 一次从连续 UB 区域读取
两个寄存器容量的数据，把偶数下标元素放进 ``even``、奇数下标放进 ``odd``。
``dist`` 取 DINTLV_B8 / B16 / B32，后缀须与元素位宽对应（无 B64）。

观测方式
--------
``vld2`` 只写两个向量寄存器，不产出内存结果。用 ``vsts``（NORM_B<w>）把 even、
odd 分别 dump 到 UB 的前后半区，再与 Python 侧算出的 ``cat(x[::2], x[1::2])``
逐字节比较。

承载数型说明
------------
输出侧（``_DTYPE`` / ``_TORCH_DTYPE``）32 位粒度用 **int32** 而非 uint32：
``vsts`` 的 ``NORM_B*`` 只是族选择器，实际按寄存器元素类型 ``vsts_norm<T>``
整寄存器写出 256 B，输出缓冲数型只影响 extent 计算（同为 32 位，结果一致），
字节语义不变。而 torch_npu 落到 aclnn 的算子（如 ``torch.zeros`` 的
aclnnInplaceZero）**不支持 DT_UINT32**（EZ1001），uint32 张量在 NPU 上做
任何 aclnn 算子都会失败——因此 bits=32 的全部用例（含 uint32/int32/float32
源）输出统一由 int32 承载。源侧 uint32 仍可用（只经 CPU view + 搬运，
不过 aclnn）。口径与 test_simd_vld_general.py / test_simd_pset_general.py
一致。

覆盖维度
--------
- ``dist``：DINTLV_B8 / B16 / B32（与元素位宽绑定）。
- dtype 支持表①全部 11 种：uint8 / int8 / uint16 / int16 / uint32 / int32 /
  float16 / float32 / bfloat16 / float8_e4m3fn / float8_e5m2。

判定基准
--------
源 UB 用固定确定性字节图样填充。参考值 = ``cat(src[::2], src[1::2])``（元素级），
与被测输出逐字节相等比较（纯位搬运，无数值误差）。

不覆盖（规格明确排除）
----------------------
- uint64 / int64：规格「指令规格或 OP 语义不支持」（无 DINTLV_B64）。
- bool：规格「硬件可实现，当前 TileLang 路径不支持」（精度错误）。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/simd/test_simd_vld2_general.py -v
    # 或整文件拷回 tilelang 仓库后:
    python -m pytest testcases/functional/test_simd_vld2_general.py -v

脚本假定运行环境已就绪（tilelang + torch + torch_npu + Ascend 后端可用）；
无 NPU 时用例自动 skip。
"""

import pytest
import torch

import tilelang
import tilelang.ascend.language as T


# ---------------------------------------------------------------------------
# NPU 设备检测
# ---------------------------------------------------------------------------
#
# ascend kernel 编译在 NPU 上，输入/输出张量必须位于 NPU。顶层不直接
# ``import torch_npu``，否则无该包的机器在收集阶段就报 ImportError，整个文件
# 用例变成 error 而不是 skip。

def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401  # 导入即注册 npu 设备
    except Exception:
        pass
    return hasattr(torch, "npu") and torch.npu.is_available()


@pytest.fixture(scope="module")
def npu_device():
    if not _npu_available():
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


# 向量寄存器宽度：2048 bit = 256 B。
_REG_BYTES = 256

# 输出侧承载类型（按 bits 索引）。32 位用 int32：NORM_B* 只是族选择器，
# vsts 按寄存器元素类型整寄存器写出，字节语义一致；而 torch_npu 的
# aclnn 算子（zeros 等）不支持 DT_UINT32（EZ1001）。
_DTYPE = {8: "uint8", 16: "uint16", 32: "int32"}
_TORCH_DTYPE = {8: torch.uint8, 16: torch.uint16, 32: torch.int32}


# ---------------------------------------------------------------------------
# 用例定义
# ---------------------------------------------------------------------------

class Vld2Case:
    """一个 T.simd.vld2 泛化用例。

    参数
    ----
    id    : 用例标识。
    dtype : 源元素类型（TileLang 类型名），决定寄存器元素类型。
    bits  : 元素位宽，决定 dist 后缀与输出承载类型。
    """

    __slots__ = ("id", "dtype", "bits")

    def __init__(self, id, dtype, bits):
        self.id = id
        self.dtype = dtype
        self.bits = bits


CASES = [
    # ---- dist 泛化：每种 DINTLV 后缀，取与后缀一致的整型 ----
    Vld2Case("dintlv_b8_u8", "uint8", 8),
    Vld2Case("dintlv_b16_u16", "uint16", 16),
    Vld2Case("dintlv_b32_u32", "uint32", 32),

    # ---- dtype 泛化：支持表①全部 11 种 ----
    Vld2Case("dtype_uint8", "uint8", 8),
    Vld2Case("dtype_int8", "int8", 8),
    Vld2Case("dtype_uint16", "uint16", 16),
    Vld2Case("dtype_int16", "int16", 16),
    Vld2Case("dtype_uint32", "uint32", 32),
    Vld2Case("dtype_int32", "int32", 32),
    Vld2Case("dtype_float16", "float16", 16),
    Vld2Case("dtype_float32", "float32", 32),
    Vld2Case("dtype_bfloat16", "bfloat16", 16),
    Vld2Case("dtype_float8_e4m3fn", "float8_e4m3fn", 8),
    Vld2Case("dtype_float8_e5m2", "float8_e5m2", 8),
]


# ---------------------------------------------------------------------------
# 参考实现
# ---------------------------------------------------------------------------

def _lanes(bits):
    return 2048 // bits


def _src_bytes(bits):
    """固定确定性图样，总为 512 B（2 个寄存器容量）。"""
    n = 2 * _REG_BYTES
    return bytes(((i * 37 + 11) % 251) + 1 for i in range(n))


def _expected_bytes(bits):
    """expected = cat(src[::2], src[1::2])，元素级去交织，返回 512 B。"""
    isz = bits // 8
    lanes = _lanes(bits)
    src = _src_bytes(bits)
    buf = bytearray()
    for i in range(lanes):
        buf += src[(2 * i) * isz:(2 * i + 1) * isz]        # even
    for i in range(lanes):
        buf += src[(2 * i + 1) * isz:(2 * i + 2) * isz]    # odd
    return bytes(buf)


# ---------------------------------------------------------------------------
# 输入生成
# ---------------------------------------------------------------------------

def _make_src(dtype, bits, device):
    """CPU 上构造字节图样并 view 成源数型，再搬运到 NPU。

    view 放在 CPU 侧完成（与其它 standalone simd 测试口径一致）；
    搬运为同型连续拷贝（raw memcpy），不过 aclnn 算子。
    """
    td = getattr(torch, dtype)
    buf = torch.tensor(list(_src_bytes(bits)), dtype=torch.uint8)
    return buf.view(td).to(device)


# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _build_kernel(dtype, bits, n):
    """vld2 去交织 → even/odd 分别 vsts dump 到 dst 前后半区。"""
    store_dtype = _DTYPE[bits]
    load_dist = f"DINTLV_B{bits}"
    store_dist = f"NORM_B{bits}"
    lanes = _lanes(bits)

    @T.prim_func
    def kernel(
        A: T.Tensor((n,), dtype),
        C: T.Tensor((n,), store_dtype),
    ):
        with T.Kernel(1):
            src = T.alloc_shared((n,), dtype)
            dst = T.alloc_shared((n,), store_dtype)
            T.copy(A, src)
            with T.SimdVF():
                even, odd = T.simd.vld2(src[0], dist=load_dist)
                p = T.simd.pset(bits)
                T.simd.vsts(dst[0], even, p, dist=store_dist)
                T.simd.vsts(dst[lanes], odd, p, dist=store_dist)
            T.copy(dst, C)

    return kernel


# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_simd_vld2_general(case, npu_device):
    td = getattr(torch, case.dtype)
    isz = case.bits // 8
    n = 2 * _REG_BYTES // isz

    kernel = _build_kernel(case.dtype, case.bits, n)
    compiled = tilelang.compile(kernel, target="ascend")

    a = _make_src(case.dtype, case.bits, npu_device)
    c = torch.zeros(n, dtype=_TORCH_DTYPE[case.bits], device=npu_device)

    compiled(a, c)
    torch.npu.synchronize()

    actual = c.cpu().contiguous().view(torch.uint8)
    expected = torch.tensor(list(_expected_bytes(case.bits)), dtype=torch.uint8)

    assert actual.numel() == 2 * _REG_BYTES
    assert torch.equal(actual, expected), (
        f"{case.id}: 去交织结果不符\n"
        f"  actual[:16]  ={actual[:16].tolist()}\n"
        f"  expected[:16]={expected[:16].tolist()}\n"
        f"  不匹配字节 {int((actual != expected).sum())}/{actual.numel()}"
    )
