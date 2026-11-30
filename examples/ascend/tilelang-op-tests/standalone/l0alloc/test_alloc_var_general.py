"""T.alloc_var 泛化测试（pytest，独立单算子脚本）。

被测算子：``T.alloc_var``（TileLang Ascend 单元素变量），规格来源
``docs/requirements/WIKI2026112414179517 T.alloc_var.md``。
真实签名与分派规则（tilelang/language/allocate.py:95-168）：

    alloc_var(dtype, *args, scope="local.var", init=None)

- 单 `args == (str,)` 且未给 init → 当作位置 scope；
- 单 `args == (非str,)` 或关键字 init → 初值；
- 双 `args == (init, scope)` → 初值 + 位置 scope；
- 「位置 scope + 关键字 init」被解读为 init 重复指定 →
  TypeError("Initializer specified multiple times in alloc_var.")。
注意快照另有 simd.py:234 / vmi.py:73 两个同名变体（SimdVF 向量寄存器 / VMI
专用），本文件走通用版；SimdVF 向量寄存器变量也走通用版（dtype 传
"float32x64"，flashmla kernel.py:587 同款）。

codegen（codegen_ascend.cc）：local.var 标量 buffer 发 ``T v = 0;``（:3166-3193），
叠加 frontend 的 T.buffer_store 发 ``v = 7;``；local.var 引用只印变量名（:3719）；
SimdVF 内 local.var 向量 dtype 发 ``vector_<T> vid;``（:3154）。

验证分三层
----------
1. IR/源码层：初值 7 时源码含 ``v = 7``；无初值时 lower 通过（codegen 默认 0）。
2. 参数形式：位置 init / 关键字 init / 位置 scope 均可 lower；「位置 scope +
   关键字 init」冲突抛 TypeError。
3. 运行正确性：SimtVF 每线程标量（``B = A + 1``，alloc_var 作基线索引）；
   SimdVF 向量变量（``B = A * 2``，alloc_var 存 vdup 常量供 vmuls 读）。

运行方式（独立执行，不进入仓库回归清单 testcases.txt）
--------
    python -m pytest standalone/l0alloc/test_alloc_var_general.py -v

IR/参数用例只需 tilelang + ascend target；运行用例需 NPU（无则 skip）。
本文件无 GM↔L1 拷贝（SimtVF 无 T.copy；SimdVF 仅 GM/UB↔UB），预计不触发
#4054；若出现 "Target context required" 按 #4055 workaround 加
``with tvm.target.Target("ascend"):`` 包装。
"""
import re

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


_DTYPES = [
    "uint8", "int8", "uint16", "int16", "uint32", "int32",
    "uint64", "int64", "float16", "float32", "bfloat16",
    "float8_e4m3fn", "float8_e5m2", "bool",
]


class VarCase:
    """一个 T.alloc_var 泛化用例。

    参数
    ----
    id     : 用例标识。
    kind   : "ir"（源码断言）/ "error"（期望 TypeError）/ "runtime"。
    dtype  : 元素类型。
    init   : 初值（None 表示不传）。
    init_kw: 用关键字 ``init=`` 传初值。
    """

    __slots__ = ("id", "kind", "dtype", "init", "init_kw")

    def __init__(self, id, kind, dtype, init=None, init_kw=False):
        self.id = id
        self.kind = kind
        self.dtype = dtype
        self.init = init
        self.init_kw = init_kw


# bool 初值用 1（const(7, bool) 语义越界），其余用 7。
def _init_for(dtype):
    return 1 if dtype == "bool" else 7


CASES = [
    # ---- dtype 泛化（IR 层，带初值）----
    *[VarCase(f"dtype_{d}", "ir", d, _init_for(d)) for d in _DTYPES],

    # ---- 初值/参数形式 ----
    VarCase("init_none_default0", "ir", "int32", None),
    VarCase("init_positional_7", "ir", "int32", 7, init_kw=False),
    VarCase("init_keyword_7", "ir", "int32", 7, init_kw=True),

    # ---- 位置 scope + 关键字 init 冲突 ----
    VarCase("param_conflict", "error", "int32", 7),

    # ---- 运行正确性 ----
    VarCase("runtime_simt_scalar", "runtime", "float32", None),
    VarCase("runtime_simd_vector", "runtime", "float32", None),
]

# ---------------------------------------------------------------------------
# kernel 构造
# ---------------------------------------------------------------------------

def _ir_kernel(dtype, init, init_kw=False):
    """单元素变量 + 回写，用于源码断言（v = <init>）。

    ``init_kw=True`` 用关键字 ``init=`` 传初值，否则位置参数。"""
    @T.prim_func
    def kernel(B: T.Tensor((1,), dtype)):
        with T.Kernel(1):
            if init is None:
                v = T.alloc_var(dtype)
            elif init_kw:
                v = T.alloc_var(dtype, init=init)
            else:
                v = T.alloc_var(dtype, init)
            B[0] = v

    return kernel


def _simt_kernel(n, threads, lanes):
    """SimtVF 每线程标量：alloc_var 作基线索引，B = A + 1。

    ``idx = T.alloc_var("int32", init=tx * lanes)`` 走 buffer_store 真正的
    每线程变量（裸赋值重绑 python 名的话变量会变死代码）。n 必须能被
    threads*lanes 整除（本文件取 512/128/4）。"""
    @T.prim_func
    def kernel(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32")):
        with T.Kernel(1), T.SimtVF(threads=threads):
            tx = T.get_thread_binding()
            idx = T.alloc_var("int32", init=tx * lanes)
            for i in T.serial(lanes):
                B[idx + i] = A[idx + i] + 1.0

    return kernel


def _simd_kernel(n, chunks):
    """SimdVF 向量寄存器变量：alloc_var("float32x64") 存 vdup 常量 → vadd。

    与 flashmla kernel.py:586-591 同款（alloc_var("float32x64", init=...) +
    T.simd.vdup/vld/vsts + **vadd(vec, vec)**）。注意 vmuls 的第二参数是
    标量（asc_mul_scalar(vector, float)），把向量寄存器变量传给它会在
    bisheng C++ 重载解析处报 no matching function（初版实测）。"""
    @T.prim_func
    def kernel(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((n,), "float32")
            b = T.alloc_shared((n,), "float32")
            T.copy(A, a)
            with T.SimdVF():
                two = T.alloc_var("float32x64", init=T.simd.vdup(2.0, "float32"))
                for i in range(chunks):
                    x = T.simd.vld(a[i * 64])
                    T.simd.vsts(b[i * 64], T.simd.vadd(x, two))
            T.copy(b, B)

    return kernel

# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_alloc_var_general(case):
    if case.kind == "ir":
        src = tilelang.lower(_ir_kernel(case.dtype, case.init, case.init_kw),
                             target="ascend").kernel_source
        # 带初值：frontend 的 buffer_store 发一条对 v 的赋值语句。常量打印形式
        # 随 dtype 而异（int32 裸 "v = 7"，其它整型 cast 形式，浮点十六进制带
        # /*7.000000*/ 注释，bool 可能 true），用宽松正则锚定 v 的赋值语句。
        # 无初值只验 lower 通过（codegen 声明另有 "v = 0;" 兜底）。
        if case.init is not None:
            pat = rf"\bv\s*=[^;\n]{{0,80}}({case.init}|true)"
            assert re.search(pat, src), (
                f"{case.id}: 源码未体现初值 {case.init}\n{src[:400]}")

    elif case.kind == "error":
        # 位置 scope + 关键字 init：被解读为初值重复指定 →
        # TypeError("Initializer specified multiple times in alloc_var.")。
        with pytest.raises(TypeError):
            @T.prim_func
            def kernel(B: T.Tensor((1,), "int32")):
                with T.Kernel(1):
                    v = T.alloc_var("int32", "local.var", init=7)
                    B[0] = v
            tilelang.lower(kernel, target="ascend")

    elif case.kind == "runtime":
        if not _npu_available():
            pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
        npu_device = torch.device("npu")
        if case.id == "runtime_simt_scalar":
            n, threads, lanes = 512, 128, 4
            compiled = tilelang.compile(
                _simt_kernel(n, threads, lanes), target="ascend", out_idx=1)
            a = torch.randn(n, dtype=torch.float32).to(npu_device)
            b = compiled(a)
            torch.npu.synchronize()
            ref = a.cpu() + 1.0
            assert torch.allclose(b.cpu(), ref, rtol=1e-5, atol=1e-5), (
                f"{case.id}: B=A+1 结果不一致，最大误差 "
                f"{float((b.cpu() - ref).abs().max()):.6e}"
            )
        else:  # runtime_simd_vector
            n, chunks = 64, 1
            compiled = tilelang.compile(
                _simd_kernel(n, chunks), target="ascend", out_idx=1)
            a = torch.randn(n, dtype=torch.float32).to(npu_device)
            b = compiled(a)
            torch.npu.synchronize()
            ref = a.cpu() + 2.0
            assert torch.allclose(b.cpu(), ref, rtol=1e-5, atol=1e-5), (
                f"{case.id}: B=A+2 结果不一致，最大误差 "
                f"{float((b.cpu() - ref).abs().max()):.6e}"
            )

    else:
        raise AssertionError(f"未定义的 kind: {case.kind}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))