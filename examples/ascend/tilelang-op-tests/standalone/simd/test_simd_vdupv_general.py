"""T.simd.vdupv 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.simd.vdupv``（TileLang Ascend SIMD 向量 lane 广播），规格来源
``docs/requirements/WIKI2026112414162361 T.simd.vdupv.md``。

被测语义
--------
``v = T.simd.vdupv(src, mask=None, pos="POS_LOWEST", mode="MODE_ZEROING")`` 把
源向量的某个 lane（最低或最高）广播到所有 lane。常用于把 ``vcmax``/``vcmin``/
``vcadd`` 等归约结果（位于 lane 0）广播回全向量。前端签名已对照源码
（simd.py:951 ``vdupv(src, mask=None, pos="POS_LOWEST", mode="MODE_ZEROING")``；
codegen_ascend.cc:2289 IR 四参数 ``(src, mask, pos, mode)`` 一致）。

观测方式
--------
``vld`` 把源数据装入寄存器，``vdupv`` 广播后 ``vsts``（NORM_B<w>）dump 到 UB，
与 Python 侧算出的期望布局逐字节比较。``MODE_ZEROING`` 下掩码未命中的
lane 置零，为可确定判定的主路径。

承载数型说明
------------
- 输出承载（dst/vsts 目标）32 位用 **int32**：vsts 按寄存器元素类型整寄存器
  写出，字节语义与 uint32 一致；torch_npu 落到 aclnn 的算子不支持
  DT_UINT32（EZ1001）。口径与 standalone/simd/ 其余六份一致。
- 源侧（A，含 uint32 用例）：用 CPU 侧 uint8 + view 构造后搬运，不过 aclnn。

覆盖维度
--------
- ``pos``：POS_LOWEST（lane 0）/ POS_HIGHEST（最后一个 lane）。
- dtype：int8 / uint8 / int16 / uint16 / int32 / uint32 / float16 / float32 /
  bfloat16（规格支持表，int64/uint64 不支持）。
- 掩码：全选（PAT_ALL）与窄掩码（PAT_VL1），验证 ZEROING 的未命中 lane 置零。

判定基准
--------
源数据用固定确定性图样。参考值 = 把选定 lane 的元素值填满全部 lane，未命中
lane 按 ZEROING 置零，与被测输出逐字节比较。

不覆盖（规格明确排除或语义不确定）
----------------------------------
- int64 / uint64：规格支持表标注「×」。
- ``MODE_MERGING``：见下方 ``test_simd_vdupv_merging_general``——采用社区官方
  套路（alloc_local 本地寄存器 + Old 输入预载入旧值 + runtime 掩码），
  未命中 lane 保留旧值可判定，不再列入不覆盖。
- 非法 ``pos``：负向用例，规格只说明约束，未定义报错语义。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/simd/test_simd_vdupv_general.py -v
    # 或整文件拷回 tilelang 仓库后:
    python -m pytest testcases/functional/test_simd_vdupv_general.py -v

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

_DTYPE_BITS = {
    "int8": 8, "uint8": 8,
    "int16": 16, "uint16": 16,
    "int32": 32, "uint32": 32,
    "float16": 16, "bfloat16": 16, "float32": 32,
}

# 输出承载（dst/vsts 目标）按 bits 索引；32 位用 int32（字节语义一致，
# 且避开 torch_npu 的 DT_UINT32/EZ1001 支持缺口）。
_STORE_DTYPE = {8: "uint8", 16: "uint16", 32: "int32"}
_STORE_TORCH = {8: torch.uint8, 16: torch.uint16, 32: torch.int32}


# ---------------------------------------------------------------------------
# 用例定义
# ---------------------------------------------------------------------------

class VdupvCase:
    """一个 T.simd.vdupv 泛化用例。

    参数
    ----
    id    : 用例标识。
    dtype : 向量元素类型（TileLang 类型名）。
    pos   : "POS_LOWEST" / "POS_HIGHEST"。
    mask  : 掩码模式（"PAT_ALL" / "PAT_VL1"）。
    """

    __slots__ = ("id", "dtype", "pos", "mask")

    def __init__(self, id, dtype, pos="POS_LOWEST", mask="PAT_ALL"):
        self.id = id
        self.dtype = dtype
        self.pos = pos
        self.mask = mask


CASES = [
    # ---- pos 泛化 ----
    VdupvCase("pos_lowest_float32", "float32", "POS_LOWEST"),
    VdupvCase("pos_highest_float32", "float32", "POS_HIGHEST"),
    VdupvCase("pos_lowest_int32", "int32", "POS_LOWEST"),
    VdupvCase("pos_highest_int32", "int32", "POS_HIGHEST"),
    VdupvCase("pos_lowest_float16", "float16", "POS_LOWEST"),
    VdupvCase("pos_highest_float16", "float16", "POS_HIGHEST"),
    VdupvCase("pos_lowest_int8", "int8", "POS_LOWEST"),
    VdupvCase("pos_highest_int8", "int8", "POS_HIGHEST"),

    # ---- dtype 泛化（POS_LOWEST，全掩码）----
    VdupvCase("dtype_uint8", "uint8"),
    VdupvCase("dtype_uint16", "uint16"),
    VdupvCase("dtype_uint32", "uint32"),
    VdupvCase("dtype_int16", "int16"),
    VdupvCase("dtype_bfloat16", "bfloat16"),

    # ---- 掩码泛化（ZEROING：未命中 lane 置零）----
    VdupvCase("mask_vl1_float32", "float32", "POS_LOWEST", "PAT_VL1"),
    VdupvCase("mask_vl1_int32", "int32", "POS_HIGHEST", "PAT_VL1"),
]

# ---------------------------------------------------------------------------
# 参考实现
# ---------------------------------------------------------------------------

def _lanes(bits):
    return 2048 // bits


def _torch_dtype(dtype):
    return getattr(torch, dtype)


def _src_bytes(bits):
    """固定 256 B 源图样。"""
    return bytes(((i * 37 + 11) % 251) + 1 for i in range(_REG_BYTES))


def _expected_bytes(dtype, pos, mask):
    bits = _DTYPE_BITS[dtype]
    isz = bits // 8
    lanes = _lanes(bits)
    src = _src_bytes(bits)

    src_lane = 0 if pos == "POS_LOWEST" else (lanes - 1)
    elem = src[src_lane * isz:(src_lane + 1) * isz]

    if mask == "PAT_ALL":
        sel = [True] * lanes
    elif mask == "PAT_VL1":
        sel = [i == 0 for i in range(lanes)]
    else:
        raise AssertionError(mask)

    out = bytearray()
    for i in range(lanes):
        out += elem if sel[i] else b"\x00" * isz
    return bytes(out)


# ---------------------------------------------------------------------------
# 输入生成
# ---------------------------------------------------------------------------

def _make_src(dtype, device):
    """CPU 上构造字节图样并 view 成源数型，再搬运到 NPU（不过 aclnn）。"""
    td = _torch_dtype(dtype)
    buf = torch.tensor(list(_src_bytes(_DTYPE_BITS[dtype])), dtype=torch.uint8)
    return buf.view(td).to(device)


def _make_zeros(td, device):
    """CPU 侧 uint8 zeros + view 成目标数型再搬运。

    规避 torch_npu aclnn 对 DT_UINT32 等的支持缺口，并精确匹配 kernel
    参数 dtype（此处仅用于 C=承载 dtype，uint8/uint16/int32）。
    """
    return torch.zeros(_REG_BYTES, dtype=torch.uint8).view(td).to(device)


# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _build_kernel(dtype, pos, mask, n):
    """vld 装数据 → vdupv 按 pos 广播 → vsts(NORM_B<w>) dump 到 dst。"""
    bits = _DTYPE_BITS[dtype]
    store_dtype = _STORE_DTYPE[bits]
    store_dist = f"NORM_B{bits}"

    @T.prim_func
    def kernel(
        A: T.Tensor((n,), dtype),
        C: T.Tensor((n,), store_dtype),
    ):
        with T.Kernel(1):
            src = T.alloc_shared((n,), dtype)
            dst = T.alloc_shared((n,), store_dtype)
            T.copy(A, src)
            T.copy(C, dst)  # 用输入 C（全 0）初始化 dst
            with T.SimdVF():
                p = T.simd.pset(bits, dist=mask)
                v = T.simd.vld(src[0])
                r = T.simd.vdupv(v, p, pos=pos, mode="MODE_ZEROING")
                T.simd.vsts(dst[0], r, p, dist=store_dist)
            T.copy(dst, C)

    return kernel


# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_simd_vdupv_general(case, npu_device):
    bits = _DTYPE_BITS[case.dtype]
    n = _REG_BYTES // (bits // 8)

    kernel = _build_kernel(case.dtype, case.pos, case.mask, n)
    compiled = tilelang.compile(kernel, target="ascend")

    a = _make_src(case.dtype, npu_device)
    c = _make_zeros(_STORE_TORCH[bits], npu_device)

    compiled(a, c)
    torch.npu.synchronize()

    actual = c.cpu().contiguous().view(torch.uint8)
    expected = torch.tensor(list(_expected_bytes(case.dtype, case.pos, case.mask)),
                            dtype=torch.uint8)

    assert actual.numel() == _REG_BYTES
    assert torch.equal(actual, expected), (
        f"{case.id}: lane 广播结果不符\n"
        f"  actual[:16]  ={actual[:16].tolist()}\n"
        f"  expected[:16]={expected[:16].tolist()}\n"
        f"  不匹配字节 {int((actual != expected).sum())}/{_REG_BYTES}"
    )


# ---------------------------------------------------------------------------
# MODE_MERGING：官方套路 (社区 tile-ai/tilelang
# testing/ascend/language/test_tilelang_ascend_simdvf_merging.py)
#
# 旧值由 Old 输入张量经 vld 预载入 alloc_local 本地寄存器控制；掩码为 runtime
# 张量 (uint{bits} 0/1) 经 vcmps(>0) 生成谓词。与 vdup 合并节同一套路。
# ---------------------------------------------------------------------------

def _old_bytes():
    """确定性「旧值」256 B 图样，与源/广播字节错开以便区分写入/保留。"""
    return bytes(((i * 29 + 7) % 251) + 1 for i in range(_REG_BYTES))


# 谓词承载：uint{bits} 的 0/1 张量经 vcmps(>0) 生成谓词。
_PRED_TORCH = {8: torch.uint8, 16: torch.uint16, 32: torch.uint32}

# 三种掩码图样：全关（唯一 MERGING 判定路径）/ 全开 / 交替部分。
_MASKS = [
    ("none", lambda lanes: [False] * lanes),
    ("all", lambda lanes: [True] * lanes),
    ("alt", lambda lanes: [i % 2 == 0 for i in range(lanes)]),
]


def _make_pred(values, bits, device):
    """CPU 侧 uint8 0/1 图样 view 成 uint{bits} 再搬运（不过 aclnn）。"""
    tvals = torch.tensor([1 if v else 0 for v in values], dtype=torch.uint8)
    return tvals.view(_PRED_TORCH[bits]).to(device)


def _make_old(dtype, device):
    """CPU 侧 uint8 旧值图样 view 成 dtype 再搬运。"""
    td = _torch_dtype(dtype)
    return torch.tensor(list(_old_bytes()), dtype=torch.uint8).view(td).to(device)


def _expected_vdupv_merging(dtype, pos, mask_values):
    """expected = 旧值打底，掩码选中 lane 覆盖为 pos 选中 lane 的广播字节。"""
    bits = _DTYPE_BITS[dtype]
    isz = bits // 8
    lanes = _lanes(bits)
    src = _src_bytes(bits)
    src_lane = 0 if pos == "POS_LOWEST" else (lanes - 1)
    elem = src[src_lane * isz:(src_lane + 1) * isz]
    out = bytearray(_old_bytes())
    for i in range(lanes):
        if mask_values[i]:
            out[i * isz:(i + 1) * isz] = elem
    return bytes(out)

def _build_vdupv_merging_kernel(dtype, pos, n):
    """Old 预载入本地寄存器 → vdupv(MODE_MERGING, pos) → 全掩码 vsts dump。"""
    bits = _DTYPE_BITS[dtype]
    pred_dtype = f"uint{bits}"

    @T.prim_func
    def kernel(
        A: T.Tensor((n,), dtype),
        Old: T.Tensor((n,), dtype),
        Mask: T.Tensor((n,), pred_dtype),
        Out: T.Tensor((n,), dtype),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((n,), dtype)
            old_ub = T.alloc_shared((n,), dtype)
            mask_ub = T.alloc_shared((n,), pred_dtype)
            out_ub = T.alloc_shared((n,), dtype)
            T.copy(A, a_ub)
            T.copy(Old, old_ub)
            T.copy(Mask, mask_ub)
            with T.SimdVF():
                full = T.simd.pset(bits)
                pred = T.simd.vcmps(T.simd.vld(mask_ub[0]),
                                    T.cast(0, pred_dtype), op="gt")
                dst = T.simd.alloc_local((1,), dtype)
                dst[0] = T.simd.vld(old_ub[0])  # 预载入旧值
                v = T.simd.vld(a_ub[0])
                dst[0] = T.simd.vdupv(v, pred, pos=pos, mode="MODE_MERGING")
                T.simd.vsts(out_ub[0], dst[0], full, dist=f"NORM_B{bits}")
            T.copy(out_ub, Out)

    return kernel


_POSITIONS = ["POS_LOWEST", "POS_HIGHEST"]


@pytest.mark.parametrize("pos", _POSITIONS)
@pytest.mark.parametrize("dtype", sorted(_DTYPE_BITS), ids=lambda d: f"m_{d}")
def test_simd_vdupv_merging_general(dtype, pos, npu_device):
    """MODE_MERGING：未命中 lane 保留 Old 旧值（全 0 掩码 = 全部保留）。"""
    bits = _DTYPE_BITS[dtype]
    n = _REG_BYTES // (bits // 8)

    kernel = _build_vdupv_merging_kernel(dtype, pos, n)
    compiled = tilelang.compile(kernel, target="ascend")

    a = _make_src(dtype, npu_device)
    old = _make_old(dtype, npu_device)
    out = torch.zeros(n, dtype=_torch_dtype(dtype), device=npu_device)

    for name, shapes in _MASKS:
        mask = _make_pred(shapes(_lanes(bits)), bits, npu_device)
        compiled(a, old, mask, out)
        torch.npu.synchronize()

        actual = out.cpu().contiguous().view(torch.uint8)
        expected = torch.tensor(
            list(_expected_vdupv_merging(dtype, pos, shapes(_lanes(bits)))),
            dtype=torch.uint8)
        assert torch.equal(actual, expected), (
            f"vdupv merging {dtype}/{pos}/{name}: 未命中 lane 未保留旧值\n"
            f"  actual[:16]  ={actual[:16].tolist()}\n"
            f"  expected[:16]={expected[:16].tolist()}\n"
            f"  不匹配字节 {int((actual != expected).sum())}/{_REG_BYTES}"
        )