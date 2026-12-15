# -*- coding: utf-8 -*-
"""pytest 收集期依赖 stub 插件 (仅用于 --collect-only 收集用例清单).

目的: 在没有 torch / torch_npu / tilelang / triton 的机器上 (如本地办公机)
也能完成 `pytest --collect-only`, 生成完整的用例节点 ID 清单 testcases.txt。

规则: 真实导入优先 —— 模块能正常导入时完全不干预; 只有导入失败才注册 stub。
因此在依赖齐全的服务器上运行本插件与不带插件结果一致 (stub 不会生效)。

用法 (在仓库根目录):
    python -m pytest --collect-only -q -p tools._collect_stubs

注意: stub 只保证 "收集" (参数化展开/用例发现) 可用, 不保证用例可执行;
执行测试仍需真实环境。generate_testcases.py 会自动携带本插件。
"""

import importlib
import sys
import types


def _passthrough_decorator(*args, **kwargs):
    def deco(fn):
        return fn

    return deco


def _ensure_module(name):
    """返回 (module, stubbed): 已导入/可导入则用真实模块, 否则注册并返回 stub."""
    if name in sys.modules:
        return sys.modules[name], False
    try:
        return importlib.import_module(name), False
    except Exception:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        return mod, True


def _ensure_parent_attr(parent_name, child_name):
    """`from pkg import sub` 兜底: 在父包上补子模块属性。"""
    parent = sys.modules.get(parent_name)
    child = sys.modules.get(child_name)
    if parent is not None and child is not None and not hasattr(parent, child_name):
        setattr(parent, child_name, child)


def _set_default(mod, **attrs):
    for key, value in attrs.items():
        if not hasattr(mod, key):
            setattr(mod, key, value)


class _PassConfigKey:
    TL_ENABLE_FAST_MATH = "tl_enable_fast_math"


def install():
    # ---- torch ----
    torch, stubbed = _ensure_module("torch")
    if stubbed:
        _set_default(
            torch,
            bfloat16="bf16", float32="f32", float16="f16",
            uint8="u8", int8="i8", int16="i16", int32="i32", int64="i64",
            float8_e4m3fn="fp8e4m3", bool="bool", float64="f64",
        )
        # ``torch.Tensor | None`` 类型注解 (kda kernel 使用); 用 class 而非 str
        class _StubTensor:
            def __class_getitem__(cls, item):
                return ("tensor", item)

            def __or__(self, other):
                return ("tensor_or", self, other)

            def __ror__(self, other):
                return ("tensor_or", other, self)

        torch.Tensor = _StubTensor

        class _GradCtx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __call__(self, fn):
                return fn

        _set_default(
            torch,
            no_grad=_GradCtx,
            enable_grad=_GradCtx,
            inference_mode=_GradCtx,
        )
    _ensure_module("torch_npu")
    # numpy: m3_sparse_gqa 的 opst golden (对标场景生成) 顶层 import; 收集期仅需模块存在
    _ensure_module("numpy")
    # torch.nn: compressor_fwd/reference.py 的冻结 Compressor 类在 exec 时需要
    # nn.Module 作为基类 (方法体内的 Linear/Parameter 运行期才触碰)
    nn, nn_stubbed = _ensure_module("torch.nn")
    if nn_stubbed or not hasattr(nn, "Module"):

        class _StubModule:
            def __init__(self, *args, **kwargs):
                pass

            def __call__(self, *args, **kwargs):
                raise RuntimeError("torch.nn stub is collection-only")

            def register_buffer(self, *args, **kwargs):
                pass

            def register_forward_hook(self, *args, **kwargs):
                raise RuntimeError("torch.nn stub is collection-only")

        _set_default(
            nn,
            Module=_StubModule,
            Linear=_StubModule,
            Identity=_StubModule,
            Parameter=_StubModule,
        )
    _ensure_parent_attr("torch", "nn")
    # torch.nn.functional: lightning_indexer_bwd/reference.py 顶层 import
    functional, fn_stubbed = _ensure_module("torch.nn.functional")
    if fn_stubbed:
        _set_default(
            functional,
            relu=lambda *a, **k: None,
            softmax=lambda *a, **k: None,
        )
    _ensure_parent_attr("torch.nn", "functional")

    # ---- triton / triton-ascend ----
    triton, stubbed = _ensure_module("triton")
    if stubbed:
        _set_default(
            triton,
            Config=lambda d: ("config", d),
            autotune=_passthrough_decorator,
            jit=_passthrough_decorator,
            cdiv=lambda a, b: -(-a // b),
        )
    lang, stubbed = _ensure_module("triton.language")
    if stubbed:
        _set_default(lang, constexpr="constexpr")
    extra, stubbed = _ensure_module("triton.language.extra")
    if stubbed:
        _ensure_module("triton.language.extra.cann")
        cann, _ = _ensure_module("triton.language.extra.cann")
        ext, _ = _ensure_module("triton.language.extra.cann.extension")
        _set_default(cann, extension=ext)
        _set_default(
            ext,
            parallel=lambda *a, **k: range(a[1]),
            extract_slice=lambda *a, **k: None,
        )
        _ensure_parent_attr("triton.language", "extra")
        _ensure_parent_attr("triton.language.extra", "cann")
        _ensure_parent_attr("triton.language.extra.cann", "extension")

    # ---- tilelang ----
    tilelang, stubbed = _ensure_module("tilelang")
    if stubbed:
        _set_default(tilelang, PassConfigKey=_PassConfigKey, jit=_passthrough_decorator)
    _ensure_module("tilelang.tvm")
    tvm_mod, _ = _ensure_module("tilelang.tvm")
    _set_default(
        tvm_mod,
        tirx=types.SimpleNamespace(
            call_intrin=lambda *a, **k: None,
            op=types.SimpleNamespace(Op=type("Op", (), {"get": staticmethod(lambda name: ("op", name))})),
        ),
    )
    _ensure_parent_attr("tilelang", "tvm")
    _ensure_module("tilelang.ascend")
    lang_t, stubbed = _ensure_module("tilelang.ascend.language")
    if stubbed:
        _set_default(
            lang_t,
            macro=_passthrough_decorator,
            prim_func=_passthrough_decorator,
            Buffer=lambda shape, dtype: ("buf", shape, dtype),
            dynamic=lambda name: ("dyn", name),
        )
    _ensure_parent_attr("tilelang.ascend", "language")
    _ensure_module("tilelang.ascend.language.simd")
    _ensure_parent_attr("tilelang.ascend.language", "simd")
    _ensure_module("tilelang.carver")
    _ensure_module("tilelang.carver.arch")
    driver, _ = _ensure_module("tilelang.carver.arch.driver")
    _set_default(driver, get_num_cube_cores=lambda dev: 28)
    _ensure_parent_attr("tilelang.carver", "arch")
    _ensure_parent_attr("tilelang.carver.arch", "driver")
    layout, _ = _ensure_module("tilelang.layout")
    _set_default(
        layout,
        make_ascend_compact_nz_layout=lambda x: x,
        make_ascend_major_k_layout=lambda x: x,
        make_ascend_l0c_layout=lambda x: x,
        make_ascend_major_mn_layout=lambda x: x,
    )
    profiler, _ = _ensure_module("tilelang.profiler")
    _set_default(profiler, do_bench=lambda *a, **k: None)

    # ---- tilelang_deepgemm_heuristics (mgroupgemm/deepgemm config.py 依赖) ----
    heur, heur_stubbed = _ensure_module("tilelang_deepgemm_heuristics")
    if heur_stubbed:
        _set_default(
            heur,
            select_gemm_config=lambda *a, **k: None,
            select_transform_sf_config=lambda *a, **k: None,
        )

    # ---- tvm (dsa kernel 依赖 from tvm import tirx; m3_sparse_gqa 依赖 from tvm.target import Target) ----
    tvm, stubbed = _ensure_module("tvm")
    if stubbed:
        _set_default(
            tvm,
            tirx=types.SimpleNamespace(
                call_intrin=lambda *a, **k: None,
                op=types.SimpleNamespace(Op=type("Op", (), {"get": staticmethod(lambda name: ("op", name))})),
            ),
        )
    tvm_target, target_stubbed = _ensure_module("tvm.target")
    if target_stubbed or not hasattr(tvm_target, "Target"):
        _set_default(
            tvm_target,
            Target=lambda *args, **kwargs: types.SimpleNamespace(__enter__=lambda self: self,
                                                                 __exit__=lambda self, *a: False),
        )
    _ensure_parent_attr("tvm", "target")


install()
