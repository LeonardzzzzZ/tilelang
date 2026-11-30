"""T.simd.vsstb 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.simd.vsstb``（TileLang Ascend SIMD 跨步块存储），规格来源
``docs/requirements/WIKI2026112414162415 T.simd.vsstb.md``。

被测语义
--------
``T.simd.vsstb(src, base, stride, mask=None)`` 把一个满向量（256 B = 8 个 32 B
数据块）按 32 B 块跨步写到 UB。第 ``i`` 个数据块写到：

    base + (repeat_stride + i * block_stride) * 32 字节

``stride = (block_stride << 16) | repeat_stride``，两个字段单位都是 32 B 块
（与官方用例一致：flashmla/quantization.py 的 ``33 << 16``、
intrinsics 测试的 ``T.int32((3 << 16) | 1)``）。

承载数型说明
------------
32 位粒度用 **int32**（而非 uint32）承载：代码生成侧 ``vsstb`` 按源寄存器
元素类型 ``(__ubuf__ CCEUBufType(T)*)`` 强转块地址，字节语义与 uint32 完全
一致；而 torch_npu 落到 aclnn 的算子不支持 DT_UINT32（EZ1001），uint32
张量在 NPU 上的拷贝路径也未验证。口径与 standalone/simd/ 其余三份一致。

观测方式
--------
``vld`` 把源数据装入寄存器，``vsstb`` 跨步写入 dst（预置哨兵），与 Python
侧按块语义算出的期望布局逐字节比较。

覆盖维度
--------
- ``block_stride``：0 / 1 / 2 / 3（相邻块跨度）。
- ``repeat_stride``：0 / 1 / 2（首块起始偏移）。
- dtype：8 / 16 / 32 位（确认块宽固定 32 B）。
- 掩码：全选（PAT_ALL）与窄掩码（PAT_VL1）。

判定基准
--------
dst 预置哨兵字节。参考值按块语义构造（未写入位置保留哨兵），逐字节相等比较。

不覆盖
------
- ``update=True`` 的 POST_UPDATE 指针推进：需 ``make_ubuf_ptr`` 可变指针，
  属指针语义，另立用例。
- 目标越界、非 32 B 对齐、stride 字段溢出：负向用例，规格只说明「越界部分
  不写入」「超出范围被截断」，未定义报错语义。
- 掩码与块交互细节（窄掩码是否逐元素门控 vs 逐块门控）：按规格「PAT_VL1
  只启用 lane 0」理解为逐元素门控，见 ``_expected_bytes``。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/simd/test_simd_vsstb_general.py -v
    # 或整文件拷回 tilelang 仓库后:
    python -m pytest testcases/functional/test_simd_vsstb_general.py -v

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
# ascend kernel 编译在 NPU 上，输入/输出张量必须位于 NPU。顶层不直接
# ``import torch_npu``，否则无该包的机器在收集阶段就报 ImportError，
# 整个文件用例变成 error 而不是 skip。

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


# 一个满向量 = 8 个 32 B 数据块。
_REG_BYTES = 256
_NBLK = 8
_BLK_BYTES = 32
_SENTINEL = 0xA5

# 承载类型（按 bits 索引）。32 位用 int32：vsstb 按源寄存器元素类型整块写出，
# 字节语义一致；torch_npu 的 aclnn 算子（如 aclnnInplaceZero）不支持
# DT_UINT32（EZ1001）。
_DTYPE = {8: "uint8", 16: "uint16", 32: "int32"}
_TORCH_DTYPE = {8: torch.uint8, 16: torch.uint16, 32: torch.int32}


# ---------------------------------------------------------------------------
# 用例定义
# ---------------------------------------------------------------------------

class VsstbCase:
    """一个 T.simd.vsstb 泛化用例。

    参数
    ----
    id             : 用例标识。
    bits           : 元素位宽（8/16/32）。
    block_stride   : 相邻 32B 块跨度（单位 32B 块）。
    repeat_stride  : 首块起始偏移（单位 32B 块）。
    mask           : 掩码模式（"PAT_ALL" / "PAT_VL1"）。
    """

    __slots__ = ("id", "bits", "block_stride", "repeat_stride", "mask")

    def __init__(self, id, bits, block_stride, repeat_stride, mask="PAT_ALL"):
        self.id = id
        self.bits = bits
        self.block_stride = block_stride
        self.repeat_stride = repeat_stride
        self.mask = mask


CASES = [
    # ---- block_stride 变化，repeat_stride=0（规格测试建议）----
    VsstbCase("bs0_rs0_fp32", 32, 0, 0),
    VsstbCase("bs1_rs0_fp32", 32, 1, 0),
    VsstbCase("bs2_rs0_fp32", 32, 2, 0),
    VsstbCase("bs3_rs0_fp32", 32, 3, 0),

    # ---- repeat_stride 变化（非零起始偏移）----
    VsstbCase("bs1_rs1_fp32", 32, 1, 1),
    VsstbCase("bs2_rs1_fp32", 32, 2, 1),
    VsstbCase("bs1_rs2_fp32", 32, 1, 2),
    VsstbCase("bs2_rs1_fp16", 16, 2, 1),
    VsstbCase("bs2_rs1_u8", 8, 2, 1),

    # ---- dtype 泛化：确认块宽固定 32B ----
    VsstbCase("dtype_b8", 8, 1, 0),
    VsstbCase("dtype_b16", 16, 1, 0),
    VsstbCase("dtype_b32", 32, 1, 0),

    # ---- 掩码：窄掩码只写部分块 ----
    VsstbCase("bs1_rs0_vl1_fp32", 32, 1, 0, mask="PAT_VL1"),
    VsstbCase("bs2_rs1_vl1_fp32", 32, 2, 1, mask="PAT_VL1"),
]

# ---------------------------------------------------------------------------
# 参考实现
# ---------------------------------------------------------------------------

def _src_bytes(bits):
    """固定 256 B 源图样（非哨兵值）。"""
    return bytes(((i * 37 + 11) % 251) + 1 for i in range(_REG_BYTES))


def _dst_nbytes(bits, block_stride, repeat_stride):
    """dst 需覆盖 (repeat_stride + 7*block_stride + 1) * 32 字节。"""
    return (repeat_stride + (_NBLK - 1) * block_stride + 1) * _BLK_BYTES


def _expected_bytes(bits, block_stride, repeat_stride, mask):
    """dst 预置哨兵，按块语义写入后返回完整 dst 字节。"""
    isz = bits // 8
    total = _dst_nbytes(bits, block_stride, repeat_stride)
    src = _src_bytes(bits)
    out = bytearray([_SENTINEL] * total)

    # 掩码：PAT_ALL 写全部 8 块；PAT_VL1 按元素粒度只启用全局 lane 0
    # （即寄存器第 0 个元素 = 块 0 的第 0 个元素）。
    for blk in range(_NBLK):
        slot = repeat_stride + blk * block_stride
        base = slot * _BLK_BYTES
        src_blk = src[blk * _BLK_BYTES:(blk + 1) * _BLK_BYTES]
        if mask == "PAT_ALL":
            out[base:base + _BLK_BYTES] = src_blk
        elif mask == "PAT_VL1":
            if blk == 0:
                out[base:base + isz] = src_blk[0:isz]
        else:
            raise AssertionError(f"未定义的 mask: {mask}")
    return bytes(out)


# ---------------------------------------------------------------------------
# 输入生成
# ---------------------------------------------------------------------------

def _make_src(bits, device):
    """CPU 上构造字节图样并 view 成承载数型，再搬运到 NPU。"""
    td = _TORCH_DTYPE[bits]
    buf = torch.tensor(list(_src_bytes(bits)), dtype=torch.uint8)
    return buf.view(td).to(device)


# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _build_kernel(bits, block_stride, repeat_stride, mask, n_src, n_dst):
    """vld 装数据 → vsstb 按 stride 跨步写 dst（dst 预置哨兵）。"""
    dtype = _DTYPE[bits]
    stride = (block_stride << 16) | repeat_stride

    @T.prim_func
    def kernel(
        A: T.Tensor((n_src,), dtype),
        C: T.Tensor((n_dst,), dtype),
    ):
        with T.Kernel(1):
            src = T.alloc_shared((n_src,), dtype)
            dst = T.alloc_shared((n_dst,), dtype)
            T.copy(A, src)
            T.copy(C, dst)  # 用输入 C（哨兵）初始化 dst
            with T.SimdVF():
                v = T.simd.vld(src[0])
                p = T.simd.pset(bits, dist=mask)
                T.simd.vsstb(v, dst[0], T.int32(stride), p)
            T.copy(dst, C)

    return kernel


# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_simd_vsstb_general(case, npu_device):
    bits = case.bits
    td = _TORCH_DTYPE[bits]
    isz = bits // 8
    n_src = _REG_BYTES // isz
    n_dst = _dst_nbytes(bits, case.block_stride, case.repeat_stride) // isz

    kernel = _build_kernel(bits, case.block_stride, case.repeat_stride,
                           case.mask, n_src, n_dst)
    compiled = tilelang.compile(kernel, target="ascend")

    a = _make_src(bits, npu_device)
    sentinel = torch.full((n_dst * isz,), _SENTINEL, dtype=torch.uint8)
    c = sentinel.view(td).to(npu_device)

    compiled(a, c)
    torch.npu.synchronize()

    actual = c.cpu().contiguous().view(torch.uint8)
    expected = torch.tensor(
        list(_expected_bytes(bits, case.block_stride, case.repeat_stride,
                             case.mask)),
        dtype=torch.uint8)

    assert actual.numel() == expected.numel()
    assert torch.equal(actual, expected), (
        f"{case.id}: 跨步块存储布局不符\n"
        f"  block_stride={case.block_stride} repeat_stride={case.repeat_stride}\n"
        f"  actual[:16]  ={actual[:16].tolist()}\n"
        f"  expected[:16]={expected[:16].tolist()}\n"
        f"  不匹配字节 {int((actual != expected).sum())}/{actual.numel()}"
    )