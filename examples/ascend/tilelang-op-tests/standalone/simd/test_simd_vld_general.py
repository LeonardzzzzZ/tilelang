"""T.simd.vld 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.simd.vld``（TileLang Ascend SIMD 向量加载），dist 语义按规格表。

设备契约（为什么输入必须在 NPU 上）
------------------------------------
ascend kernel 的 host stub 逐张量校验 device_type 必须等于编译目标
（ascend = DLPack ``kDLExtDev`` = 12，与 torch_npu 的 NPU 张量一致）。
本脚本不带 ``out_idx`` 编译——输出由调用方传入，与官方
``test_tilelang_ascend_simd_vld_brc.py`` 的调用方式一致（``kernel(src, out)``），
输入/输出张量都必须位于 NPU；无 NPU 的机器上用例自动 skip。

判定方法
--------
kernel 用 ``vld(dist)`` 装入 2048 bit 寄存器，再用 ``vsts`` + ``NORM_B32``
把整寄存器 256 B 原样 dump 到 UB（codegen 中 NORM_B8/B16/B32 收敛到
``vsts_norm<寄存器元素类型>``，位宽后缀只是族选择器，字节原样保留），
回 CPU 后与按 dist 语义构造的 256 B 参考字节布局逐字节比较。

``pset`` 的谓词宽度与寄存器元素位宽一致（官方测试口径 ``pset(out_bits)``，
见 ``test_tilelang_ascend_simdvf_merging.py``）：8/16/32 位 dtype 分别用
8/16/32；64 位源经 ``T.reinterpret`` 成 ``uint32x64`` 后按 32；bool 在
CCE 侧走 "float" 兜底（``CCEUBufType(bool)`` 无专门分支），也按 32。

风险用例（源码层面无先例，失败时优先怀疑，勿先怀疑 kernel）
------------------------------------------------------------
- ``dtype_bool``：``vld`` 产生 ``boolx256``（256 bit）寄存器模型，
  CCE 类型走 "float" 兜底，且不能 reinterpret 成 ``uint32x64``
  （总位数不等）；
- ``dtype_uint64`` / ``dtype_int64``：vld 生成 ``vlds_norm<uint64_t>``，
  CCE ``simd_inst`` 是否实例化 64 位元素模板未经验证（官方 ``vst2``
  明确拒绝 64 位元素）。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/simd/test_simd_vld_general.py -v
    # 或整文件拷回 tilelang 仓库后:
    python -m pytest testcases/functional/test_simd_vld_general.py -v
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
# 源缓冲区固定 512 B，覆盖 DS_* 需要读取的 512 B 范围。
_SRC_BYTES = 512
# 输出统一按 NORM_B32 dump：64 lane × 4 B = 256 B。
_OUT_LANES = _REG_BYTES // 4

# vsts 谓词（pset）宽度：与寄存器元素位宽一致（官方测试口径）。
# - BRC_* 的寄存器位宽 = dist 后缀位宽 = 用例表中源 dtype 位宽（本表
#   用例全部满足该不变式）；
# - 64 位源元素经 reinterpret 成 uint32x64 后寄存器按 32 位；
# - bool 在 CCE 侧 CCEUBufType(bool) 落到 "float"（32 位）兜底，按 32。
_PSET_BITS = {
    "uint8": 8,
    "int8": 8,
    "float8_e4m3fn": 8,
    "float8_e5m2": 8,
    "uint16": 16,
    "int16": 16,
    "float16": 16,
    "bfloat16": 16,
    "uint32": 32,
    "int32": 32,
    "float32": 32,
    "bool": 32,
    "uint64": 32,
    "int64": 32,
}


# ---------------------------------------------------------------------------
# 用例定义
# ---------------------------------------------------------------------------

class VldCase:
    """一个 T.simd.vld 泛化用例。

    参数
    ----
    id      : 用例标识。
    dist    : vld 的加载分布。
    dtype   : 源 UB 元素类型（TileLang 类型名）。
    """

    __slots__ = ("id", "dist", "dtype")

    def __init__(self, id, dist, dtype):
        self.id = id
        self.dist = dist
        self.dtype = dtype


CASES = [
    # ---- dist 泛化：每种分布，源类型取与后缀位宽一致的类型 ----
    VldCase("norm_default_u8", "NORM", "uint8"),
    VldCase("norm_b8_u8", "NORM_B8", "uint8"),
    VldCase("norm_b16_i16", "NORM_B16", "int16"),
    VldCase("norm_b32_i32", "NORM_B32", "int32"),
    VldCase("brc_b8_u8", "BRC_B8", "uint8"),
    VldCase("brc_b16_i16", "BRC_B16", "int16"),
    VldCase("brc_b32_i32", "BRC_B32", "int32"),
    VldCase("us_b8_u8", "US_B8", "uint8"),
    VldCase("us_b16_i16", "US_B16", "int16"),
    VldCase("ds_b8_u8", "DS_B8", "uint8"),
    VldCase("ds_b16_i16", "DS_B16", "int16"),
    VldCase("unpk_b8_u8", "UNPK_B8", "uint8"),
    VldCase("unpk_b16_i16", "UNPK_B16", "int16"),
    VldCase("unpk_b32_i32", "UNPK_B32", "int32"),
    VldCase("unpk4_b8_u8", "UNPK4_B8", "uint8"),
    VldCase("blk_u8", "BLK", "uint8"),
    VldCase("e2b_b16_i16", "E2B_B16", "int16"),
    VldCase("e2b_b32_i32", "E2B_B32", "int32"),

    # ---- dtype 泛化：NORM 模式下规格列出的全部类型 ----
    VldCase("dtype_uint8", "NORM", "uint8"),
    VldCase("dtype_int8", "NORM", "int8"),
    VldCase("dtype_uint16", "NORM", "uint16"),
    VldCase("dtype_int16", "NORM", "int16"),
    VldCase("dtype_uint32", "NORM", "uint32"),
    VldCase("dtype_int32", "NORM", "int32"),
    # 风险用例：CCE 64 位元素 vld 无先例（见模块头“风险用例”）。
    VldCase("dtype_uint64", "NORM", "uint64"),
    VldCase("dtype_int64", "NORM", "int64"),
    VldCase("dtype_float16", "NORM", "float16"),
    VldCase("dtype_float32", "NORM", "float32"),
    VldCase("dtype_bfloat16", "NORM", "bfloat16"),
    VldCase("dtype_float8_e4m3fn", "NORM", "float8_e4m3fn"),
    VldCase("dtype_float8_e5m2", "NORM", "float8_e5m2"),
    # 风险用例：boolx256 寄存器 + CCE "float" 兜底（见模块头“风险用例”）。
    VldCase("dtype_bool", "NORM", "bool"),
]


# ---------------------------------------------------------------------------
# 参考实现：按 dist 语义构造 256 B 寄存器内容
# ---------------------------------------------------------------------------

def _suffix_bits(dist):
    """取 dist 后缀的位宽（B8/B16/B32）。"""
    return int(dist.rsplit("_B", 1)[1])


def _reference(dist, src):
    """返回 dist 对应的 256 B 寄存器字节布局。

    ``src`` 为 512 B 源字节，语义严格按规格表：

    - NORM*：连续读 256 B，保持顺序。
    - BRC_Bw：读一个 w 位值，广播到所有 lane。
    - US_Bw：连续读 128 B，每个元素重复两次。
    - DS_Bw：从连续 512 B 取偶数下标元素。
    - UNPK_Bw：连续读 128 B，每个元素后补一个 0 元素。
    - UNPK4_B8：连续读 64 B，每个字节后补三个 0 字节。
    - BLK：读一个 32 B 块，整块重复 8 次。
    - E2B_B16/B32：连续读 8 个元素，每个元素填满一个 32 B 块
      （B16 每个值重复 16 次，B32 重复 8 次）。
    """
    assert len(src) >= _SRC_BYTES

    if dist in ("NORM", "NORM_B8", "NORM_B16", "NORM_B32"):
        out = src[:_REG_BYTES]

    elif dist.startswith("BRC_"):
        nb = _suffix_bits(dist) // 8
        out = src[:nb] * (_REG_BYTES // nb)

    elif dist.startswith("US_"):
        nb = _suffix_bits(dist) // 8
        n = 128 // nb
        buf = bytearray()
        for i in range(n):
            e = src[i * nb:(i + 1) * nb]
            buf += e + e
        out = bytes(buf)

    elif dist.startswith("DS_"):
        nb = _suffix_bits(dist) // 8
        n = _SRC_BYTES // nb
        buf = bytearray()
        for i in range(0, n, 2):
            buf += src[i * nb:(i + 1) * nb]
        out = bytes(buf)

    elif dist == "UNPK4_B8":
        buf = bytearray()
        for i in range(64):
            buf += src[i:i + 1] + b"\x00\x00\x00"
        out = bytes(buf)

    elif dist.startswith("UNPK_"):
        nb = _suffix_bits(dist) // 8
        n = 128 // nb
        buf = bytearray()
        for i in range(n):
            buf += src[i * nb:(i + 1) * nb] + b"\x00" * nb
        out = bytes(buf)

    elif dist == "BLK":
        out = src[:32] * 8

    elif dist.startswith("E2B_"):
        nb = _suffix_bits(dist) // 8
        rep = 16 if nb == 2 else 8
        buf = bytearray()
        for i in range(8):
            buf += src[i * nb:(i + 1) * nb] * rep
        out = bytes(buf)

    else:
        raise AssertionError(f"未定义的 dist: {dist}")

    assert len(out) == _REG_BYTES, f"{dist} 参考长度 {len(out)} != {_REG_BYTES}"
    return out


# ---------------------------------------------------------------------------
# 输入生成
# ---------------------------------------------------------------------------

def _is_bool(dtype):
    return dtype == "bool"


def _src_bytes(dtype):
    """固定 512 B 确定性图样；bool 只用 0/1 以免被归一化。"""
    if _is_bool(dtype):
        return bytes(i % 2 for i in range(_SRC_BYTES))
    return bytes(((i * 37 + 11) % 251) + 1 for i in range(_SRC_BYTES))


def _torch_dtype(dtype):
    """TileLang 类型名 → torch dtype；torch 不支持时返回 None。"""
    if not hasattr(torch, dtype):
        return None
    return getattr(torch, dtype)


def _itemsize(td):
    return torch.empty((), dtype=td).element_size()


def _make_input(dtype, td, device):
    """CPU 上按确定性图样构造输入（含 view 成目标 dtype），再搬运到 NPU。

    view 放在 CPU 侧完成：torch_npu 对 uint64 / fp8 等类型的 on-device
    view 支持不一致，统一“CPU 构造 → 搬运”最稳。
    """
    raw = _src_bytes(dtype)
    if _is_bool(dtype):
        t = torch.tensor([b != 0 for b in raw], dtype=torch.bool)
        return t.to(device)
    buf = torch.tensor(list(raw), dtype=torch.uint8)
    return buf.view(td).to(device)


# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _build_kernel(dtype, dist, n, reinterpret):
    """vld(dist) 装入寄存器，再用 vsts NORM_B32 把 256 B 原样 dump 到 UB。

    谓词宽度与寄存器元素位宽一致（官方测试口径 pset(out_bits)）：
    64 位源经 reinterpret 成 uint32x64 后按 32，bool 走 CCE "float"
    兜底也按 32（_PSET_BITS）。
    """

    @T.prim_func
    def kernel(
        A: T.Tensor((n,), dtype),
        C: T.Tensor((_OUT_LANES,), "float32"),
    ):
        with T.Kernel(1):
            src = T.alloc_shared((n,), dtype)
            dst = T.alloc_shared((_OUT_LANES,), "float32")
            T.copy(A, src)
            with T.SimdVF():
                x = T.simd.vld(src[0], dist=dist)
                p = T.simd.pset(_PSET_BITS[dtype])
                if reinterpret:
                    # 64 位源元素：寄存器为 32 lane × 64 bit，重解释为
                    # uint32x64 后按 NORM_B32 写满 256 B（与规格示例一致）。
                    T.simd.vsts(dst[0], T.reinterpret(x, "uint32x64"), p,
                                dist="NORM_B32")
                else:
                    T.simd.vsts(dst[0], x, p, dist="NORM_B32")
            T.copy(dst, C)

    return kernel


# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_simd_vld_general(case, npu_device):
    td = _torch_dtype(case.dtype)
    if td is None:
        pytest.skip(f"当前 torch 不支持 dtype {case.dtype}")

    itemsize = _itemsize(td)
    n = _SRC_BYTES // itemsize
    assert n * itemsize == _SRC_BYTES

    kernel = _build_kernel(case.dtype, case.dist, n, itemsize == 8)
    compiled = tilelang.compile(kernel, target="ascend")

    a = _make_input(case.dtype, td, npu_device)
    c = torch.zeros(_OUT_LANES, dtype=torch.float32, device=npu_device)

    compiled(a, c)
    torch.npu.synchronize()

    actual = c.cpu().contiguous().view(torch.uint8)
    expected = torch.tensor(list(_reference(case.dist, _src_bytes(case.dtype))),
                            dtype=torch.uint8)

    assert actual.numel() == _REG_BYTES
    assert torch.equal(actual, expected), (
        f"{case.id}: 寄存器字节布局不符\n"
        f"  actual[:16]  ={actual[:16].tolist()}\n"
        f"  expected[:16]={expected[:16].tolist()}\n"
        f"  不匹配字节 {int((actual != expected).sum())}/{_REG_BYTES}"
    )
