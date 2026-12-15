# -*- coding: utf-8 -*-
"""构建 tilelang_deepgemm_heuristics (Cython 扩展, 源自 _heuristics.pyx).

config.py 依赖 `from tilelang_deepgemm_heuristics import select_gemm_config`。
tilelang-asc 发行版通常已随原生库目录附带该扩展; 若 import 失败, 在本目录执行:

    python build_heuristics.py build_ext --inplace

要求: cython + C 编译器。产物 .so 位于 mgroupgemm/ 下, 运行时需保证
    sys.path 含本目录 (测试脚本已自动 insert)。
"""

import pathlib
import sys

from setuptools import Extension, setup

HERE = pathlib.Path(__file__).resolve().parent
pyx = HERE / "deepgemm" / "_heuristics.pyx"

setup(
    name="tilelang_deepgemm_heuristics",
    ext_modules=[
        Extension(
            name="tilelang_deepgemm_heuristics",
            sources=[str(pyx)],
            extra_compile_args=["-O3"],
        )
    ],
    script_args=sys.argv[1:] or ["build_ext", "--inplace"],
)
