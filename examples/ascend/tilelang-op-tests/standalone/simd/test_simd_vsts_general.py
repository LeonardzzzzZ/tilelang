"""T.simd.vsts 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.simd.vsts``（TileLang Ascend SIMD 寄存器存储），规格来源
``docs/requirements/WIKI2026112314072696 T.vsts.md``。

代码生成分发（tilelang-asc 源码核对, codegen_ascend.cc:2423 kVstFn）：
- ``NORM_B*`` → ``vsts_norm<T>``，整寄存器按元素掩码门控写出 256 B；
- ``ONEPT_*`` → ``vsts_1st``，只写寄存器第 0 个元素；
- ``PK_B16``/``PK_B32`` → ``vsts_pack_b16/b32``，每 lane 取低位，紧凑写
  lanes/2 个元素；``PK4_B32`` → ``vsts_pack_quarter``，每 32 位 lane 取
  低 8 位，紧凑写 64 B。前端 extent 特判（simd.py:471 ONEPT→1、
  PK_*→lanes//2、PK4_*→lanes//4）与紧凑从 0 起布局一致。

承载数型说明
------------
32 位粒度用 **int32** 承载：vsts 的 NORM/PK 族按寄存器元素类型整块写出，
int32/uint32 字节语义一致；torch_npu 落到 aclnn 的算子不支持 DT_UINT32
（EZ1001），口径与 standalone/simd/ 其余四份一致。

覆盖维度
--------
- dist 全部 11 种：NORM_B8/B16/B32、ONEPT_B8/B16/B32、PK_B16/B32、PK4_B32。
- 掩码：全选 PAT_ALL 与窄掩码 PAT_VL1（关闭位置保留原值）。注：ONEPT+PAT_VL1
  无法区分「忽略掩码」与「respect 且 lane0 恰被选中」，保持规格口径。
- dtype：uint8 / uint16 / uint32（对应 B8/B16/B32 元素宽度）。

判定基准：dst 预置哨兵，参考按 dist 语义构造，逐字节相等比较。

不覆盖
------
- bool 逐元素掩码写入：规格「硬件可实现，当前 TileLang 路径不支持」
  （与 vld 测试 dtype_bool 同源风险）。
- uint64 / int64 原生 NORM：规格「指令规格或 OP 语义不支持」。
- INTLV_B8/B16/B32：规格「至少需要两个寄存器，与接口参数矛盾，填写会报错」。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/simd/test_simd_vsts_general.py -v
    # 或整文件拷回 tilelang 仓库后:
    python -m pytest testcases/functional/test_simd_vsts_general.py -v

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


_REG_BYTES = 256
# dst 哨兵字节：与源图样错开，便于区分「写入」与「保留」。
_SENTINEL = 0xA5

# 承载类型（按 bits 索引）。32 位用 int32：vsts 按寄存器元素类型整块写出，
# 字节语义一致；torch_npu 的 aclnn 算子（aclnnInplaceZero 等）不支持
# DT_UINT32（EZ1001）。
_DTYPE = {8: "uint8", 16: "uint16", 32: "int32"}
_TORCH_DTYPE = {8: torch.uint8, 16: torch.uint16, 32: torch.int32}


# ---------------------------------------------------------------------------
# 用例定义
# ---------------------------------------------------------------------------

class VstsCase:
    """一个 T.simd.vsts 泛化用例。

    参数
    ----
    id    : 用例标识。
    bits  : 源元素位宽（8/16/32）。
    dist  : 存储分布。
    mask  : 掩码模式（"PAT_ALL" / "PAT_VL1"）。
    """

    __slots__ = ("id", "bits", "dist", "mask")

    def __init__(self, id, bits, dist, mask="PAT_ALL"):
        self.id = id
        self.bits = bits
        self.dist = dist
        self.mask = mask


CASES = [
    # ---- NORM：按顺序写 256 B，掩码启用位置写入 ----
    VstsCase("norm_b8_all", 8, "NORM_B8"),
    VstsCase("norm_b16_all", 16, "NORM_B16"),
    VstsCase("norm_b32_all", 32, "NORM_B32"),
    VstsCase("norm_b32_vl1", 32, "NORM_B32", mask="PAT_VL1"),
    VstsCase("norm_b16_vl1", 16, "NORM_B16", mask="PAT_VL1"),
    VstsCase("norm_b8_vl1", 8, "NORM_B8", mask="PAT_VL1"),

    # ---- ONEPT：只写第 0 个元素，忽略掩码 ----
    VstsCase("onept_b8_all", 8, "ONEPT_B8"),
    VstsCase("onept_b16_all", 16, "ONEPT_B16"),
    VstsCase("onept_b32_all", 32, "ONEPT_B32"),
    VstsCase("onept_b32_vl1_ignored", 32, "ONEPT_B32", mask="PAT_VL1"),

    # ---- PK：取低半宽，紧凑写入 ----
    VstsCase("pk_b16_all", 16, "PK_B16"),
    VstsCase("pk_b32_all", 32, "PK_B32"),
    VstsCase("pk_b16_vl1", 16, "PK_B16", mask="PAT_VL1"),
    VstsCase("pk4_b32_all", 32, "PK4_B32"),
    VstsCase("pk4_b32_vl1", 32, "PK4_B32", mask="PAT_VL1"),
]

# ---------------------------------------------------------------------------
# 参考实现：按 dist 语义构造 dst 的 256 B
# ---------------------------------------------------------------------------

def _lanes(bits):
    return 2048 // bits


def _src_bytes(bits):
    """固定 256 B 源图样（非哨兵值）。"""
    return bytes(((i * 37 + 11) % 251) + 1 for i in range(_REG_BYTES))


def _mask_bits(mask, lanes):
    if mask == "PAT_ALL":
        return [True] * lanes
    if mask == "PAT_VL1":
        return [i == 0 for i in range(lanes)]
    raise AssertionError(f"未定义的 mask: {mask}")


def _expected_bytes(bits, dist, mask):
    """dst 预置哨兵，按 dist 语义写入后返回 256 B。"""
    isz = bits // 8
    lanes = _lanes(bits)
    src = _src_bytes(bits)
    out = bytearray([_SENTINEL] * _REG_BYTES)
    mb = _mask_bits(mask, lanes)

    if dist.startswith("NORM_B"):
        w = int(dist[len("NORM_B"):]) // 8
        n = _REG_BYTES // w
        for i in range(n):
            if mb[i]:
                out[i * w:(i + 1) * w] = src[i * w:(i + 1) * w]

    elif dist.startswith("ONEPT_B"):
        w = int(dist[len("ONEPT_B"):]) // 8
        # 只写第 0 个元素（vsts_1st），掩码不影响输出（PATS_VL1 亦选中 lane 0）。
        out[0:w] = src[0:w]

    elif dist.startswith("PK4_B32"):
        # 每个 32 位 lane 取低 8 位，紧凑写第 i 个字节；掩码按源 lane 门控。
        for i in range(lanes):
            if mb[i]:
                out[i] = src[i * 4]

    elif dist.startswith("PK_B16"):
        # 每个 16 位 lane 取低 8 位，紧凑写第 i 个字节。
        for i in range(lanes):
            if mb[i]:
                out[i] = src[i * 2]

    elif dist.startswith("PK_B32"):
        # 每个 32 位 lane 取低 16 位，紧凑写第 i 个 16 位元素。
        for i in range(lanes):
            if mb[i]:
                out[i * 2:(i + 1) * 2] = src[i * 4:i * 4 + 2]

    else:
        raise AssertionError(f"未定义的 dist: {dist}")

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

def _build_kernel(bits, dist, mask, n):
    """vld 装数据 → pset 生成掩码 → vsts 按 dist 分布写回 dst。"""
    dtype = _DTYPE[bits]

    @T.prim_func
    def kernel(
        A: T.Tensor((n,), dtype),
        C: T.Tensor((n,), dtype),
    ):
        with T.Kernel(1):
            src = T.alloc_shared((n,), dtype)
            dst = T.alloc_shared((n,), dtype)
            T.copy(A, src)
            T.copy(C, dst)  # 用输入 C（哨兵）初始化 dst
            with T.SimdVF():
                x = T.simd.vld(src[0])
                p = T.simd.pset(bits, dist=mask)
                T.simd.vsts(dst[0], x, p, dist=dist)
            T.copy(dst, C)

    return kernel


# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_simd_vsts_general(case, npu_device):
    bits = case.bits
    td = _TORCH_DTYPE[bits]
    n = _lanes(bits)

    kernel = _build_kernel(bits, case.dist, case.mask, n)
    compiled = tilelang.compile(kernel, target="ascend")

    a = _make_src(bits, npu_device)
    sentinel = torch.full((_REG_BYTES,), _SENTINEL, dtype=torch.uint8)
    c = sentinel.view(td).to(npu_device)

    compiled(a, c)
    torch.npu.synchronize()

    actual = c.cpu().contiguous().view(torch.uint8)
    expected = torch.tensor(list(_expected_bytes(bits, case.dist, case.mask)),
                            dtype=torch.uint8)

    assert actual.numel() == _REG_BYTES
    assert torch.equal(actual, expected), (
        f"{case.id}: 存储布局不符\n"
        f"  actual[:16]  ={actual[:16].tolist()}\n"
        f"  expected[:16]={expected[:16].tolist()}\n"
        f"  不匹配字节 {int((actual != expected).sum())}/{_REG_BYTES}"
    )