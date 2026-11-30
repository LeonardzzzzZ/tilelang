"""T.simd.pset 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.simd.pset``（TileLang Ascend SIMD 谓词寄存器生成），规格来源
``docs/requirements/WIKI2026112314072692 T.simd.pset.md``。

被测语义
--------
``T.simd.pset(elem_width, dist="PAT_ALL")`` 生成一个谓词寄存器，控制后续 SIMD
操作在哪些 lane 上生效。令 ``L = 2048 // elem_width`` 为数据寄存器的 lane 总数，
每种 ``dist`` 选中一组 lane。

观测方式
--------
谓词寄存器本身不可直接读取，因此用**带掩码的 store** 观察其效果：
``vld`` 把源数据装入寄存器 → ``pset`` 生成掩码 → 带掩码的 ``vsts`` 只把选中的
lane 写回 UB，未选中的 lane 保留 dst 原值。dst 预置为 0，于是输出中「非零的
lane」正好等于掩码选中的 lane。与 Python 侧按规格算出的期望布局逐字节比较。

存储粒度与掩码宽度按官方口径匹配（vsts 的 ``NORM_B*`` 只是族选择器，实际
按寄存器元素类型 ``vsts_norm<T>`` 整寄存器写出；``pset(elem_width)`` 的
宽度 = 寄存器元素位宽），因此本测试同时验证了宽度匹配约定本身。

承载数型说明
------------
``elem_width=32`` 用 **int32**（而非 uint32）承载数据：pset 只关心元素
**位宽**，数据在 kernel 里只做 load/store 掩码搬运、不做算术，字节级语义
与 uint32 完全一致。而 torch_npu 落到 aclnn 的算子（如 ``torch.zeros`` 的
aclnnInplaceZero）**不支持 DT_UINT32**（EZ1001，支持列表有 UINT16/UINT8/
INT32 却无 UINT32），uint32 张量在 NPU 上做任何 aclnn 算子都会失败。
这也与 test_simd_vld_general.py 中 32 位 dist 用 int32 的口径一致。

覆盖维度
--------
- ``elem_width``：8 / 16 / 32（规格支持的三种粒度）。
- ``dist`` 全部 15 种：PAT_ALL、PAT_ALLF、PAT_VL1/2/3/4/8/16/32/64/128、
  PAT_M3、PAT_M4、PAT_H、PAT_Q。
- 两者的完整交叉（45 个用例）。

判定基准
--------
源数据用固定 256 B 确定性字节图样填充。参考值 = 全 0 的 256 B 中，把掩码
选中的 lane 替换为源数据对应 lane 的字节。与被测输出做**逐字节相等**比较。

不覆盖（规格未定义或明确不支持）
--------------------------------
- ``elem_width`` 非 8/16/32 的取值。
- 单条 B64 掩码创建指令（规格标注为不支持）。
- ``PAT_VL128`` 在 ``elem_width=32`` 下 L=64，规格未单列该组合，按「前 128 个
  但只有 64 个」理解为全选，参考实现按 ``min(n, L)`` 处理。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/simd/test_simd_pset_general.py -v
    # 或整文件拷回 tilelang 仓库后:
    python -m pytest testcases/functional/test_simd_pset_general.py -v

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

# elem_width（位）→ 承载数据的元素类型。
# 32 位粒度用 int32 而非 uint32：pset 只关心位宽，数据只搬运不做算术，
# 字节语义一致；而 torch_npu 的 aclnn 算子（zeros 等）不支持 DT_UINT32
# （EZ1001），uint32 在 NPU 上过不了这些算子。
_DTYPE = {8: "uint8", 16: "uint16", 32: "int32"}
_TORCH_DTYPE = {8: torch.uint8, 16: torch.uint16, 32: torch.int32}


# ---------------------------------------------------------------------------
# 用例定义
# ---------------------------------------------------------------------------

class PsetCase:
    """一个 T.simd.pset 泛化用例。

    参数
    ----
    id         : 用例标识。
    elem_width : 谓词元素粒度（位），8 / 16 / 32。
    dist       : 掩码模式。
    """

    __slots__ = ("id", "elem_width", "dist")

    def __init__(self, id, elem_width, dist):
        self.id = id
        self.elem_width = elem_width
        self.dist = dist


_DISTS = [
    "PAT_ALL", "PAT_ALLF",
    "PAT_VL1", "PAT_VL2", "PAT_VL3", "PAT_VL4",
    "PAT_VL8", "PAT_VL16", "PAT_VL32", "PAT_VL64", "PAT_VL128",
    "PAT_M3", "PAT_M4", "PAT_H", "PAT_Q",
]

CASES = [
    PsetCase(f"pset_w{w}_{d.lower()}", w, d)
    for w in (8, 16, 32)
    for d in _DISTS
]


# ---------------------------------------------------------------------------
# 参考实现：按 dist 语义构造 lane 掩码
# ---------------------------------------------------------------------------

def _lanes(elem_width):
    return 2048 // elem_width


def _mask(dist, lanes):
    """返回长度 ``lanes`` 的布尔掩码，True 表示该 lane 被选中。"""
    if dist == "PAT_ALL":
        return [True] * lanes
    if dist == "PAT_ALLF":
        return [False] * lanes
    if dist.startswith("PAT_VL"):
        n = int(dist[len("PAT_VL"):])
        return [i < min(n, lanes) for i in range(lanes)]
    if dist == "PAT_M3":
        return [i % 3 == 0 for i in range(lanes)]
    if dist == "PAT_M4":
        return [i % 4 == 0 for i in range(lanes)]
    if dist == "PAT_H":
        return [i < lanes // 2 for i in range(lanes)]
    if dist == "PAT_Q":
        return [i < lanes // 4 for i in range(lanes)]
    raise AssertionError(f"未定义的 dist: {dist}")


def _src_bytes():
    """固定 256 B 确定性图样，保证每个字节非零且分布均匀。"""
    return bytes(((i * 37 + 11) % 251) + 1 for i in range(_REG_BYTES))


def _expected_bytes(elem_width, dist):
    """期望输出：dst 预置 0，被选中 lane 写入源数据对应字节。"""
    isz = elem_width // 8
    lanes = _lanes(elem_width)
    src = _src_bytes()
    mask = _mask(dist, lanes)
    out = bytearray(_REG_BYTES)
    for i in range(lanes):
        if mask[i]:
            out[i * isz:(i + 1) * isz] = src[i * isz:(i + 1) * isz]
    return bytes(out)


# ---------------------------------------------------------------------------
# 输入生成
# ---------------------------------------------------------------------------

def _make_src(elem_width, device):
    """CPU 上构造字节图样并 view 成目标数型，再搬运到 NPU。

    view 放在 CPU 侧完成（与 test_simd_vld_general.py 口径一致），
    避免设备侧 view 的数型差异。
    """
    td = _TORCH_DTYPE[elem_width]
    buf = torch.tensor(list(_src_bytes()), dtype=torch.uint8)
    return buf.view(td).to(device)


# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _build_kernel(elem_width, dist, n):
    """vld 装数据 → pset 生成掩码 → 带掩码 vsts 写回 dst。"""
    dtype = _DTYPE[elem_width]
    store_dist = f"NORM_B{elem_width}"

    @T.prim_func
    def kernel(
        A: T.Tensor((n,), dtype),
        C: T.Tensor((n,), dtype),
    ):
        with T.Kernel(1):
            src = T.alloc_shared((n,), dtype)
            dst = T.alloc_shared((n,), dtype)
            T.copy(A, src)
            # 用输入 C（全 0）初始化 dst，保证未选中 lane 保持 0。
            T.copy(C, dst)
            with T.SimdVF():
                x = T.simd.vld(src[0])
                p = T.simd.pset(elem_width, dist=dist)
                T.simd.vsts(dst[0], x, p, dist=store_dist)
            T.copy(dst, C)

    return kernel


# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_simd_pset_general(case, npu_device):
    elem_width = case.elem_width
    td = _TORCH_DTYPE[elem_width]
    n = _lanes(elem_width)
    assert n * (elem_width // 8) == _REG_BYTES

    kernel = _build_kernel(elem_width, case.dist, n)
    compiled = tilelang.compile(kernel, target="ascend")

    a = _make_src(elem_width, npu_device)
    c = torch.zeros(n, dtype=td, device=npu_device)

    compiled(a, c)
    torch.npu.synchronize()

    actual = c.cpu().contiguous().view(torch.uint8)
    expected = torch.tensor(list(_expected_bytes(elem_width, case.dist)),
                            dtype=torch.uint8)

    assert actual.numel() == _REG_BYTES
    assert torch.equal(actual, expected), (
        f"{case.id}: 掩码生效的 lane 不符\n"
        f"  actual[:16]  ={actual[:16].tolist()}\n"
        f"  expected[:16]={expected[:16].tolist()}\n"
        f"  不匹配字节 {int((actual != expected).sum())}/{_REG_BYTES}"
    )
