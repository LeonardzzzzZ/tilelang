# testing/ascend/python — 通用前端用例的 Ascend 适配版

本目录承载从 `testing/python/`（通用 GPU 前端套件）移植的用例：这些用例的功能点
在 `testing/ascend/` 原有套件中没有覆盖，但在 Ascend NPU 环境上执行时失败了
（详见移植清单）。将它们放在这里，使 Ascend 测试体系能持续跟踪这批功能在 NPU
上的表现，并为上游修复提供回归基线。

## 移植来源与覆盖分析结论

对 261 条在 Ascend 上失败的 `testing/python` 用例（58 个文件）做了 API 级覆盖
比对（`T.*` 前端 API 与 `testing/ascend` 全量 139 个测试文件比对）：

- **32 个文件的功能已被 `testing/ascend` 覆盖**（T.Parallel 37 文件、T.copy、
  T.reshape 24、T.view 28、T.unroll 11、T.assume、T.select/ternary、T.clamp、
  T.ptr、warp_reduce 专测、autotune、kernel cache、layout inference 等），
  无需移植；这些失败属于产品在 Ascend 上的真实缺陷或环境差异，
  应由上游修复而不是复制用例。
- **26 个文件的功能未被覆盖**（T.clear、T.reduce 糖、T.atomic 变体、
  T.Vectorize、T.alias、T.let、T.async_copy、composable_index、nullable、
  frontend_v2、func_attrs、reducer_v2、eager_jit、mask_op、pipeline、
  profiler、cython/tvm_ffi 执行后端、parcompile、SIMT gemm 等），
  已按原始子目录结构移植到本目录。

## 适配规则

对移植文件统一做了机械适配（不改动测试逻辑）：

- `target="cuda"` → `target="auto"`（在 NPU 环境自动选择 ascend）
- `device="cuda"` → `device="npu"`（torch_npu 设备）
- `torch.cuda.*` → `torch.npu.*`

保留原样（会在 NPU 上自动跳过或按语义运行）：

- `@tilelang.testing.requires_cuda*` 等标记（NPU 上 skip，语义正确）
- 依赖 CUDA toolkit 的断言（如 st.bulk 需 CUDA ≥ 12.8 的 skip）

## 运行方式

```bash
# 与 testing/ascend 一起跑（自动收集本目录）
TILELANG_DEFAULT_TARGET=ascend python -m pytest -v testing/ascend/python

# 只跑某子目录
TILELANG_DEFAULT_TARGET=ascend python -m pytest -v testing/ascend/python/language
```

## 注意

- 本目录当前在个人仓维护（`LeonardzzzzZ/tilelang`，分支 `ascend/python-suite`），
  未合入上游；上游修复对应功能后，可按文件逐个回删。
- 上游 `testing/python` 的同名文件演进后，本目录需要人工同步
  （建议按 commit 对照，或直接重新拷贝并重放上述适配规则）。
