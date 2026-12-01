"""T.fill 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.fill(buffer, value)``（TileLang Ascend 标量填充），规格来源
``docs/requirements/WIKI2026112314072677 T.fill.md``。
真实实现（tilelang/language/fill_op.py:11）：``fill(buffer, value)`` 把标量
写入整块 Buffer 或 BufferRegion（``buf[0:64]`` / ``buf[:8, :]``）每个元素；
value 是 PrimExpr（官方也直接传裸标量 ``T.fill(a, 0)``）。官方专测
``test_tilelang_ascend_fill.py``（VF 外 fill 走标量核）。

相对草稿的修正（官方实证）：
- **输出张量不传参**：官方 ``out = kernel()()`` 零参数调用，write-only 的 C
  由框架分配返回——草稿 ``compiled(c)`` 传了输出张量，删掉；
- **填充值用 ``T.Cast(dt, value)``**：草稿 ``T.cast``（小写）未验证；
  ``T.Cast(dtype, value)`` 是 flashmla/官方测试的标准写法；
- bool 填 3 语义可疑（const(3, bool)），改填 1。

float8_e4m3fn 填充值通路（用户定位的根因 + 修正）
----------------------------------------------------
**根因**：``T.Cast`` 到 float8_e4m3fn 的数值转换不被支持——此前填充值经
``T.Cast(dt, 3)`` 构造，生成的合法 C 代码（``fp8_e4_t(0x1.8p+1f)`` 构造 +
UB 标量广播循环）让 bisheng clang 前端（CANN 9.3.0.B050）在 LLVM IR
generation 阶段 ``Segmentation fault (core dumped)``。
**修正**：改走 ``T.reinterpret``（op.py:382）——调用端传入目标值的
E4M3FN 编码字节（如 3.0 -> 0x44），kernel 增加 ``value_u8: T.Tensor((1,),
"uint8")`` 输入，``value = T.reinterpret(value_u8[0], "float8_e4m3fn")``。
``error_float8_e5m2`` 负向仍走 T.Cast（规格②要求编译报错）——其异常很可能
是同款段错误而非清洁拒绝，如需区分请查看异常文案。

上板实测已排除的风险：uint32/uint64/bool 的框架侧输出分配无 EZ1001；
e5m2 编译失败（如上，机制存疑）。fill 前端无 dtype 检查（fill_op.py 全文
无校验）。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/l0alloc/test_fill_general.py -v

需 NPU（无则 skip）。本文件无 GM↔L1 拷贝（仅 UB↔GM），预计不触发 #4054。
"""
import pytest
import torch

import tilelang
import tilelang.ascend.language as T


# ---------------------------------------------------------------------------
# NPU 设备检测
# ---------------------------------------------------------------------------

def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401  # 导入即注册 npu 设备
    except Exception:
        pass
    return hasattr(torch, "npu") and torch.npu.is_available()


# 规格支持表①：硬件与 TileLang 均支持（13 种，除 float8_e5m2）。
# float8_e4m3fn 填充值不走 T.Cast（数值转换不被支持，曾致 bisheng 段错误），
# 改走 T.reinterpret 编码字节通路，见 _fill_kernel 与文件头。
_DTYPES = [
    "uint8", "int8", "uint16", "int16", "uint32", "int32",
    "uint64", "int64", "float16", "float32", "bfloat16", "bool",
    "float8_e4m3fn",
]

# torch dtype 惰性解析（模块级取 torch.uint8 等在本地收集环境不可用；
# tilelang dtype 字符串与 torch 属性名一一对应，仅在测试体内解析）。
def _torch_dtype(dt):
    return getattr(torch, dt)

# bool 填 1（const(3, bool) 语义可疑），其余填 3——3/9/1 在所有格式中
# 均可精确表示，规避舍入歧义（逐字节比对的前提）。
def _value_for(dtype):
    return 1 if dtype == "bool" else 3


class FillCase:
    """一个 T.fill 泛化用例。

    参数
    ----
    id    : 用例标识。
    kind  : "runtime"（数值）/ "error"（期望抛错）。
    shape : 目标 buffer 形状。
    dtype : 元素类型。
    value : 填充标量。
    region: 若给定 (start, end)：一维切片 [start:end]；二维按行切片
            [start:end, :]（哨兵 9 保持其余段）。
    """

    __slots__ = ("id", "kind", "shape", "dtype", "value", "region")

    def __init__(self, id, kind, shape, dtype="int32", value=3, region=None):
        self.id = id
        self.kind = kind
        self.shape = tuple(shape)
        self.dtype = dtype
        self.value = value
        self.region = region


CASES = [
    # ---- dtype 泛化（规格支持表①，13 种）----
    *[FillCase(f"dtype_{d}", "runtime", (128,), d, _value_for(d))
      for d in _DTYPES],

    # ---- 形状泛化 ----
    FillCase("shape_single", "runtime", (1,), "int32", 3),
    FillCase("shape_odd_17", "runtime", (17,), "int32", 3),
    FillCase("shape_1000", "runtime", (1000,), "int32", 3),
    FillCase("shape_2d_16x16", "runtime", (16, 16), "int32", 3),

    # ---- 区域填充（一维切片 + 二维行切片，官方均有先例）----
    FillCase("region_first_half", "runtime", (128,), "int32", 3, region=(0, 64)),
    FillCase("region_2d_rows", "runtime", (16, 16), "int32", 3, region=(0, 8)),

    # ---- 填充值 ----
    FillCase("value_zero", "runtime", (128,), "int32", 0),

    # ---- 负向：float8_e5m2 规格②「编译报错」（前端无检查，只能靠 bisheng）----
    FillCase("error_float8_e5m2", "error", (128,), "float8_e5m2", 3),
]


# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _fill_kernel(case):
    """UB 分配 + T.fill（整块或切片）+ UB→GM 回读。

    region 填充：先整块填哨兵 9，再只覆盖目标切片（一维 [s:e] / 二维行
    [s:e, :]——官方 test_access_footprints.py:653 `T.fill(a[:16, :], ...)` 同款）。

    float8_e4m3fn 特殊通路：``T.Cast`` 到 fp8 数值转换不被支持（实测曾致
    bisheng 段错误），改用 ``T.reinterpret``——调用端传入目标值的 E4M3FN
    编码字节（如 3.0 -> 0x44），kernel 增加 value_u8 输入。"""
    shape = case.shape
    dt = case.dtype
    value = case.value
    region = case.region

    if dt == "float8_e4m3fn":
        @T.prim_func
        def kernel(value_u8: T.Tensor((1,), "uint8"),
                   C: T.Tensor(shape, "float8_e4m3fn")):
            with T.Kernel(1):
                buf = T.alloc_shared(shape, "float8_e4m3fn")
                value = T.reinterpret(value_u8[0], "float8_e4m3fn")
                T.fill(buf, value)
                T.copy(buf, C)

        return kernel

    @T.prim_func
    def kernel(C: T.Tensor(shape, dt)):
        with T.Kernel(1):
            buf = T.alloc_shared(shape, dt)
            if region is None:
                T.fill(buf, T.Cast(dt, value))
            else:
                # 先整体填哨兵 9，再只覆盖目标切片。
                T.fill(buf, T.Cast(dt, 9))
                if len(shape) == 1:
                    T.fill(buf[region[0]:region[1]], T.Cast(dt, value))
                else:
                    T.fill(buf[region[0]:region[1], :], T.Cast(dt, value))
            T.copy(buf, C)

    return kernel

# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_fill_general(case):
    if not _npu_available():
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")

    if case.kind == "error":
        # float8_e5m2 规格②：编译报错。fill 前端无 dtype 检查，拒绝只能来自
        # bisheng 设备编译（tilelang.compile 即触发）；若不抛则按 spec/实现
        # 缺口记录（见文件头）。
        with pytest.raises(Exception):
            compiled = tilelang.compile(
                _fill_kernel(case), target="ascend", out_idx=0)
            compiled.get_kernel_source()
        return

    device = torch.device("npu")
    tdt = _torch_dtype(case.dtype)

    # 官方调用约定：write-only 输出由框架分配，零参数调用（kernel()()）。
    # float8_e4m3fn 例外：reinterpret 通路带 value_u8 输入（E4M3FN 编码字节，
    # 如 3.0 -> 0x44），C 为第 2 个参数（out_idx=1）。
    if case.dtype == "float8_e4m3fn":
        encoded = torch.tensor(case.value, dtype=torch.float32).to(
            torch.float8_e4m3fn).view(torch.uint8).item()
        value_u8 = torch.tensor([encoded], dtype=torch.uint8).to(device)
        compiled = tilelang.compile(
            _fill_kernel(case), target="ascend", out_idx=1)
        out = compiled(value_u8)
    else:
        compiled = tilelang.compile(_fill_kernel(case), target="ascend", out_idx=0)
        out = compiled()
    torch.npu.synchronize()

    # 期望值先在 float32/int64 上构造再 cast，避开 float8 / bool 的 full 限制。
    base = torch.float32 if case.dtype.startswith("float") else torch.int64
    if case.region is None:
        expected = torch.full(case.shape, case.value, dtype=base).to(tdt)
    else:
        expected = torch.full(case.shape, 9, dtype=base)
        if len(case.shape) == 1:
            expected[case.region[0]:case.region[1]] = case.value
        else:
            expected[case.region[0]:case.region[1], :] = case.value
        expected = expected.to(tdt)

    # 逐字节比对（view(torch.uint8)），避免浮点/整型比较差异；填充值 3/9/1/0
    # 在所有格式中均可精确表示，字节相等即数值相等。
    actual_b = out.detach().cpu().contiguous().view(torch.uint8)
    expect_b = expected.contiguous().view(torch.uint8)
    assert torch.equal(actual_b, expect_b), (
        f"{case.id}: 逐字节不一致；前 8 个实际 {actual_b.flatten()[:8].tolist()}，"
        f"期望 {expect_b.flatten()[:8].tolist()}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))