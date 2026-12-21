# tilelang-op-tests

TileLang 算子测试用例脚本集(Ascend NPU,pytest)。

本仓库专门存放各算子的 **shape 泛化测试脚本**:本地/仓库侧只负责脚本编写,
实际编译与执行在配备 Ascend NPU(CANN + torch_npu + tilelang)的服务器上进行。

## 目录结构

```text
tilelang-op-tests/
├── README.md
├── .gitignore
├── testcases.txt           # 全部 pytest 用例节点 ID 清单 (124 条, tools 生成)
├── tools/                  # 端到端测试框架
│   ├── run_tests.sh        # 主脚本: 克隆仓库 + 逐条执行 + 汇总 (拷到服务器单独运行)
│   ├── generate_testcases.py     # 收集用例生成 testcases.txt
│   ├── summarize_results.py      # 汇总日志 → 统计打屏 + CSV/Markdown 表格
│   └── _collect_stubs.py         # 收集期依赖 stub 插件 (真实导入优先, 缺失才 stub)
├── gqa/                    # GQA (Grouped-Query Attention) 算子
│   ├── test_gqa.py         # 自包含 pytest 脚本: kernel + 参考实现 + 用例表 + 性能计时
│   ├── fia_online_build/   # FIA 运行时绑定层 (逐字复制自 gqa_demo 仓库, 支撑对标用例)
│   ├── fia_compare_worker.py   # GQA vs FIA 对标子进程 worker (新进程内先入 FIA 再首次 NPU 操作)
│   └── test_gqa_baseline.py    # GQA vs ops-transformer FIA 性能基准 pytest 包装
├── mha/                    # MHA (Multi-Head Attention) 算子
│   ├── test_mha.py         # 自包含 pytest 脚本 (支持静态/动态 shape)
│   └── test_mha_baseline.py  # 性能对标 ops-transformer flash_attn
├── qsa/                    # QSA (Qwen Sparse Attention) 算子
│   ├── kernel.py           # kernel 实现 (逐字复制自上游, 无改动)
│   └── test_qsa.py         # 集成 pytest: 正确性 + 动态复用 + 双 tile 交接 + 性能
├── kda/                    # KDA (Kimi Delta Attention) chunk prefill 算子
│   ├── kda_prefill.py      # kernel 实现 (逐字复制自上游, ~1600 行, 无改动)
│   └── test_kda.py         # 集成 pytest: kda_ref 参考 + 正确性 + varlen + 性能
├── mla/                    # MLA (Sparse Multi-head Latent Attention) 算子
│   ├── mla_prefill.py      # Prefill kernel (原名 prefill.py, 逐字复制, ~84KB;
│   │                       #   加 mla_ 前缀防与 lightning_indexer 同名模块阴影)
│   ├── mla_decode.py       # Decode kernel (原名 decode.py, 逐字复制, ~87KB)
│   ├── _example_inputs.py  # 共享输入工具 (sink/topk_length)
│   ├── example_prefill.py  # Prefill 输入/参考/校验
│   ├── example_decode.py   # Decode 输入/参考/校验 (FP8/FP4 cache)
│   └── test_mla.py         # 集成 pytest: prefill + decode 正确性 + 性能
├── flashmla/               # FlashMLA bwd (fused sparse attention backward) 算子
│   ├── kernel_bwd.py       # Backward kernel (逐字复制, sparse_attention_bwd)
│   ├── test_flashmla_bwd.py        # 集成 pytest: 正确性 + 性能
│   ├── test_flashmla_bwd_baseline.py  # 性能对标 ops sparse_flash_mla_grad (冷 L2 口径)
│   └── test_flashmla_bwd_baseline_dobench.py  # 同对标 do_bench 口径副本 (与主测试 perf 同构)
├── rmsnorm/                # RMSNorm (BF16 fwd + bwd) 算子
│   ├── kernel.py           # fwd/bwd SIMD kernel (逐字, @tilelang.jit 直调)
│   ├── rmsnorm_op.py       # Host launchers (PR 原名 rmsnorm.py, 平铺防目录同名阴影改名)
│   ├── reference.py        # FP32 PyTorch 参考 (autograd, 逐字)
│   ├── test_rmsnorm.py     # 集成 pytest: fwd/bwd 正确性 + fwd/bwd 性能
│   └── test_rmsnorm_baseline.py  # 性能对标 CANN RMSNorm/RMSNormGrad (探测式)
├── dsa/                    # DSA (GLM DSA, DeepSeek Sparse Attention) 算子
│   ├── test_dsa.py         # 自包含 pytest 脚本 (稀疏注意力, 含 SIMD mask 探针)
│   ├── test_dsa_gbsa_baseline.py       # GBSA 性能基准 (TND, CANN 9.2.0 实测可用)
│   └── test_dsa_gbsa_baseline_bnsd.py  # GBSA 基准 BNSD 零拷贝变体 (需新版 CANN, 旧版优雅 skip)
├── mhc/                    # mHC (流形约束超连接) 算子 (多文件 kernel 结构)
│   ├── mhc_pre.py          # Pre 入口: 校验/分发/缓存 (MK 与 Whole-M 双实现)
│   ├── mhc_pre_mk.py       # Pre MK 实现 + 共享 SIMD 宏 (逐字复制自上游)
│   ├── mhc_pre_large.py    # Pre Whole-M 实现 (逐字复制自上游)
│   ├── mhc_post.py         # Post 入口 + kernel (逐字复制自上游)
│   └── test_mhc.py         # 集成 pytest: 路由 + 正确性 + Pre/Post 集成 + 性能
├── lightning_indexer/      # Lightning Indexer (FP8 量化 Top-K 选择) 算子
│   ├── indexer_api.py      # 入口封装 (PR 原名 __init__.py, 防目录同名冲突改名)
│   ├── prefill.py / prefill_scale_fp8.py / decode.py / selection.py  # kernel (逐字)
│   ├── native_acl.py       # CANN aclnnQuantLightningIndexerV2 原生 ACL 绑定 (逐字复制)
│   ├── test_lightning_indexer.py          # 集成 pytest: prefill/decode 正确性 + 性能
│   └── test_lightning_indexer_baseline.py # 性能对标 ACLNN 原生接口 (ctypes 直绑)
├── compressor_fwd/         # Compressor forward (状态化 KV 压缩池化) 算子 (PR #35)
│   ├── cf_kernel.py        # fwd kernel (逐字, 原名 kernel.py, 防跨目录同名阴影改名)
│   ├── cf_api.py           # compressor_fwd / prepare_compressor 封装 (逐字, 原 fwd.py)
│   ├── cf_reference.py     # 冻结 DeepSeek Compressor CPU golden + 五输出判据 (逐字)
│   ├── cf_testing.py       # 确定性输入生成 (逐字, 原 testing.py)
│   ├── cf_ascendc.py       # ops-transformer wheel 对标适配器 (逐字, 原 ascendc.py)
│   ├── cf_device_info.py   # 设备核数查询 (逐字)
│   ├── reference/          # 冻结模型源码快照 (含 SHA256 校验)
│   ├── test_compressor_fwd.py          # 集成 pytest: 五输出正确性 + 链式续算 + 性能
│   └── test_compressor_fwd_baseline.py # 性能对标 ops-transformer compressor (ascendc 适配)
├── compressor_bwd/         # Compressor backward / compressor grad 算子 (PR #39)
│   ├── cb_kernel.py        # bwd kernel (逐字, 原名 kernel.py, 防跨目录同名阴影改名)
│   ├── compressor_bwd.py   # Host 封装 (逐字, 平铺导入)
│   ├── cb_reference.py     # FP32 backward + BF16 舍入对齐参考 (逐字, 原 reference.py)
│   ├── test_compressor_bwd.py          # 集成 pytest: 四路梯度精度门 + 性能
│   └── test_compressor_bwd_baseline.py # 性能对标 ops-transformer compressor_grad (探测式)
├── m3_sparse_gqa/          # MiniMax M3 Paged Sparse GQA (fwd) 算子 (PR #37)
│   ├── m3_kernel.py        # 动态 shape kernel (逐字, 原名 kernel.py; qgroup_schedule / attention_qtile)
│   ├── m3_prefill.py       # 编译入口 + 动态 kernel cache + 运行时绑定 (逐字, 原 prefill.py)
│   ├── m3_testing.py       # 输入生成 + CPU FP32 参考 + 容差判据 (逐字, 原 testing.py)
│   ├── m3_opst_golden.py   # ops-transformer golden 场景/CSR 生成 (逐字复制自 cann/ops-transformer)
│   ├── test_m3_sparse_gqa.py          # 集成 pytest: dtype×layout×调度×边界 精度 + 16 perf 点
│   └── test_m3_sparse_gqa_baseline.py # 性能对标 AscendC minimax_sparse_attention_split_kv
├── lightning_indexer_bwd/  # Lightning Indexer Sparse Backward (dQ/dK/dW) 算子 (PR #38)
│   ├── lib_kernel.py       # 稀疏 bwd kernel + zero/cast 辅助 kernel + 公开入口 (逐字, 原 kernel.py)
│   ├── lib_reference.py    # autograd 金标 + 解析式参考 + Top-K 索引生成器 + cos/rel-L2 判据 (逐字)
│   ├── lib_api.py          # 包入口 (逐字, 原 __init__.py, 相对导入平铺)
│   ├── test_lightning_indexer_bwd.py          # 集成 pytest: 精度/边界/累加/动态复用 + 8 perf 点
│   └── test_lightning_indexer_bwd_baseline.py # 性能对标 ops-transformer indexer grad (探测式)
├── mgroupgemm/             # M-GroupGemm (deepgemm 分组矩阵乘) 算子
│   ├── deepgemm/           # 上游整包 (api/config/epilogue/kernels + _heuristics.pyx,
│   │                       #   相对导入原生保持, tile-ai/tilelang main d6ae2bc
│   │                       #   + yangsichan/tilelang-asc PR#48 优化同步)
│   ├── build_heuristics.py # tilelang_deepgemm_heuristics 本地构建兜底 (cythonize)
│   ├── test_mgroupgemm.py          # 集成 pytest: bf16/fp8 精度(精确门)+ 边界 + 6 perf 点
│   └── test_mgroupgemm_baseline.py # 性能对标 ops-transformer 分组 matmul (探测式)
├── mixed_triton_tilelang/  # triton-ascend 与 tilelang 混合部署验证
│   ├── test_mixed_deployment.py   # pytest 入口 (同进程 + 跨进程场景)
│   ├── triton_matmul.py           # triton 侧 matmul (官方教程 03 复制) + 校验入口
│   ├── worker_tilelang.py         # 独立进程 worker: 仅执行 tilelang GQA
│   └── worker_triton.py           # 独立进程 worker: 仅执行 triton matmul
└── standalone/             # 独立单算子测试 (不入回归清单, 显式路径执行, 见 standalone/README.md)
    ├── gemm/
    │   └── test_gemm_general.py      # T.gemm 泛化测试 (L1/L0 × dtype × 转置组合 × 2D~4D)
    ├── simd/
        ├── test_simd_vld_general.py  # T.simd.vld 泛化测试 (dist × dtype)
        ├── test_simd_vld2_general.py # T.simd.vld2 泛化测试 (DINTLV × dtype)
        ├── test_simd_vsstb_general.py# T.simd.vsstb 泛化测试 (stride × dtype × mask)
        ├── test_simd_vsts_general.py # T.simd.vsts 泛化测试 (11 dist × mask × dtype)
        ├── test_simd_vdup_general.py # T.simd.vdup 泛化测试 (ZEROING 13 + MERGING 9)
        ├── test_simd_vdupv_general.py# T.simd.vdupv 泛化测试 (ZEROING 15 + MERGING 18)
        └── test_simd_pset_general.py # T.simd.pset 泛化测试 (elem_width × dist)
    └── l0alloc/
        └── test_alloc_l0a_general.py # T.alloc_l0a 泛化测试 (IR/容量/运行三层)
```

> 后续新增算子时,按 `gqa/`、`mha/` 的模式新增 `<算子名>/test_<算子名>.py` 即可;
> 新增/修改用例后运行 `python tools/generate_testcases.py` 更新 `testcases.txt`。## 端到端测试框架(tools)

在内部服务器通过 git 拉取代码完成精度与性能用例的全量回归:

```bash
# 1. 把 tools/run_tests.sh 单独拷贝到服务器任意目录, 然后:
bash run_tests.sh                                   # 默认克隆 gitcode 仓库并全量执行
GIT_TOKEN=<令牌> bash run_tests.sh                  # 私有仓需要令牌 (GIT_USER 可选)
PYTHON=/path/to/python bash run_tests.sh            # 指定解释器 (conda/venv 等)

# 可选环境变量:
#   REGENERATE_CASES=1   在服务器上重新收集用例清单 (默认用仓库内置 testcases.txt)
#   CASE_TIMEOUT=1800    单条用例超时秒数
#   EXTRA_PYTEST_ARGS    附加 pytest 参数
#   REPO_URL             使用内部镜像地址
```

产物(均在脚本所在目录):

| 路径 | 内容 |
|---|---|
| `testcases.txt` | **可编辑执行清单**(首次运行自动从仓库内置清单复制到脚本目录;之后自由增删) |
| `logs/<时间戳>/NNN_<用例>.log` | 逐用例执行日志 |
| `results/<时间戳>/raw_results.tsv` | 原始记录(nodeid/退出码/耗时/日志路径) |
| `results/<时间戳>/summary.csv` | **明细表格**(Excel 直接打开):用例名称/算子名称/kernel_name/shape/精度测试结果/tilelang耗时(us)/性能测试数据 |
| `results/<时间戳>/summary.md` | 同内容的 Markdown 表格 |

**用例清单的增删维护**(核心机制):

- 首次运行后,脚本目录会出现一份 `testcases.txt` 副本——**之后所有执行都以它为准**,
  git 更新不会覆盖你的修改;
- **不执行某条用例**:整行注释(行首加 `#`)或删除该行;
- **补充用例**:直接追加一行合法的 pytest 节点 ID;
- **重置**:删除脚本目录的 `testcases.txt`(下次运行会重新从仓库内置清单复制);
- **同步仓库新增用例**(保留你的增删与注释,只追加不存在的用例):
  `python tools/generate_testcases.py --sync testcases.txt` 或
  `REGENERATE_CASES=1 bash run_tests.sh`;
- 清单中已失效的用例(仓库中已不存在)会在执行时记为 `NOT_FOUND`,sync 时也会提示。

打屏输出总用例数/通过/失败/跳过统计及精度/性能/功能分类明细;
退出码 0=全部通过(含跳过),1=存在失败或错误,可接入 CI 门禁。


## 环境要求(服务器)

- Python >= 3.9
- tilelang(含 `tilelang.ascend` 模块)
- PyTorch + torch_npu(CANN 环境)
- triton-ascend(混合部署验证所需,`pip install triton-ascend`,参考 3.2.1 / CANN 9.0.0)
- 当前测试卡:28 个 cube 核心

## 运行方式

```bash
pytest gqa/test_gqa.py -v -s              # GQA 全部用例 (correctness + perf)
pytest gqa/test_gqa.py -v -k "not perf"   # 只跑正确性
pytest gqa/test_gqa.py -v -k "s1-7168"    # 按 case id 过滤 shape

pytest mha/test_mha.py -v -s              # MHA 全部用例 (静态 + 动态 + perf)
pytest mha/test_mha.py -v -k "dyn"        # 只跑动态 shape 用例
pytest mha/test_mha.py -v -k "q4097"      # 按 shape 过滤

pytest qsa/test_qsa.py -v -s              # QSA 全部用例 (正确性 + 性能)
pytest qsa/test_qsa.py -v -k "not perf"   # 跳过性能
pytest qsa/test_qsa.py -v -k "t4096"      # 按 shape 过滤

pytest kda/test_kda.py -v -s              # KDA 全部用例 (正确性 + varlen + 性能)
pytest kda/test_kda.py -v -k "not perf"   # 跳过性能
pytest kda/test_kda.py -v -k "varlen or vl" # 只跑 varlen 路径

pytest mla/test_mla.py -v -s              # MLA 全部 (prefill + decode)
pytest mla/test_mla.py -v -k "prefill"    # 只跑 prefill
pytest mla/test_mla.py -v -k "decode"     # 只跑 decode
pytest mla/test_mla.py -v -k "not perf"   # 跳过性能

pytest kda/test_kda_baseline.py -v -s     # KDA vs ops-transformer (chunk_kda_fwd)
pytest qsa/test_qsa_baseline.py -v -s     # QSA vs ops-transformer (GBSA)
pytest mla/test_mla_baseline.py -v -s     # MLA prefill vs ops-transformer (sparse_flash_mla)

pytest dsa/test_dsa.py -v -s              # DSA 全部用例 (回归 + 探针 + perf)
pytest dsa/test_dsa.py -v -k "not perf"   # 跳过性能
pytest dsa/test_dsa.py -v -k "vector_mask"  # 只跑 SIMD mask 探针

pytest dsa/test_dsa_gbsa_baseline.py -v -s   # DSA vs GBSA 性能基准 (需 cann_ops_transformer)
pytest dsa/test_dsa_gbsa_baseline_bnsd.py -v -s   # BNSD 零拷贝变体 (需新版 CANN 支持 BNSD)

pytest mhc/test_mhc.py -v -s                # mHC 全部用例 (路由 + 正确性 + 性能)
pytest mhc/test_mhc.py -v -k "routing"      # CPU 路由测试 (无需 NPU)
pytest mhc/test_mhc.py -v -k "not perf"     # 跳过性能用例

pytest rmsnorm/test_rmsnorm.py -v -s                  # RMSNorm 全部 (fwd+bwd 正确性 + 性能)
pytest rmsnorm/test_rmsnorm.py -v -k "not perf"        # 跳过性能
pytest rmsnorm/test_rmsnorm.py -v -k "fwd_perf"        # 只跑 fwd 性能
pytest rmsnorm/test_rmsnorm_baseline.py -v -s          # RMSNorm vs CANN (RMSNormForward/Grad)
pytest flashmla/test_flashmla_bwd.py -v -s            # FlashMLA bwd 全部 (正确性 + 性能)
pytest flashmla/test_flashmla_bwd.py -v -k "not perf" # 跳过性能
pytest flashmla/test_flashmla_bwd.py -v -k "q4096"    # 按 shape 过滤
pytest flashmla/test_flashmla_bwd_baseline.py -v -s   # FlashMLA bwd vs ops (sparse_flash_mla_grad)

pytest mixed_triton_tilelang/test_mixed_deployment.py -v -s            # 混合部署全部场景
pytest mixed_triton_tilelang/test_mixed_deployment.py -v -k same_process
pytest mixed_triton_tilelang/test_mixed_deployment.py -v -k cross_process

pytest standalone/gemm/test_gemm_general.py -v                # 独立单算子测试 (不入回归清单)
pytest standalone/l0alloc/test_alloc_l0a_general.py -v        # 独立单算子测试 (不入回归清单)
pytest standalone/simd/test_simd_vld_general.py -v            # 独立单算子测试 (不入回归清单)
pytest standalone/simd/test_simd_vld2_general.py -v           # 独立单算子测试 (不入回归清单)
pytest standalone/simd/test_simd_vsstb_general.py -v          # 独立单算子测试 (不入回归清单)
pytest standalone/simd/test_simd_vsts_general.py -v           # 独立单算子测试 (不入回归清单)
pytest standalone/simd/test_simd_vdup_general.py -v           # 独立单算子测试 (不入回归清单)
pytest standalone/simd/test_simd_vdupv_general.py -v          # 独立单算子测试 (不入回归清单)
pytest standalone/simd/test_simd_pset_general.py -v           # 独立单算子测试 (不入回归清单)
```

## 环境变量说明

### 全局性能变量(优先级高于各算子局部变量)

| 变量 | 作用 | 默认 |
|---|---|---|
| `PERF_ROUNDS` | 性能/对标用例的 do_bench(或冷 L2 计时)**多轮数**,取**中位数**作为最终结果(抗 A/B 交替热节流);主测试 perf 与全部对标脚本均生效 | `1`(= 各算子上游单轮口径) |
| `PERF_ASSERT_FASTER` | `=1` 时对标用例增加验收断言:tilelang 必须快于对标算子(ratio > 1) | 关闭(仅输出对比) |

```bash
# 3 轮中位数 (主测试 perf):
PERF_ROUNDS=3 pytest mha/test_mha.py -v -k perf
# 全局验收 (多轮 + 断言, 一条命令覆盖任意算子对标):
PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest mha/test_mha_baseline.py -v -s
```

### 计时 backend(逐算子,仅影响 tilelang 侧 do_bench)

`<算子>_BENCH_BACKEND`(默认 `msprof_detail`,设备侧核函数时间;可换 `wall`
含 host 开销,仅诊断用):`MHA_BENCH_BACKEND` / `GQA_BENCH_BACKEND` /
`KDA_BENCH_BACKEND` / `QSA_BENCH_BACKEND` / `DSA_BENCH_BACKEND` /
`MLA_BENCH_BACKEND` / `MHC_BENCH_BACKEND` / `FLASHMLA_BENCH_BACKEND`。

### 对标脚本局部变量(均可被全局 `PERF_ROUNDS` / `PERF_ASSERT_FASTER` 覆盖)

| 算子 | 多轮数 | 验收断言 | 跳过对标 | 其他 |
|---|---|---|---|---|
| MHA | `MHA_FA_ROUNDS` | `MHA_FA_ASSERT_FASTER` | `MHA_FA_BASELINE=0` | `MHA_BENCH_TORCH=0` 关闭主测试附带 torch SDPA 对比 |
| GQA | `GQA_FIA_ROUNDS` | `GQA_FIA_ASSERT_FASTER` | `GQA_FIA_BASELINE=0` | `OPST_VENDOR_ROOT`(FIA vendor 构建路径)、`GQA_BENCH_TORCH=0` 同上 |
| KDA | `KDA_GBSA_ROUNDS` | `KDA_GBSA_ASSERT_FASTER` | `KDA_GBSA_BASELINE=0` | — |
| QSA | `QSA_GBSA_ROUNDS` | `QSA_GBSA_ASSERT_FASTER` | `QSA_GBSA_BASELINE=0` | `QSA_GBSA_BACKEND`(对标侧计时 backend) |
| DSA | `DSA_GBSA_ROUNDS` | `DSA_GBSA_ASSERT_FASTER` | `DSA_GBSA_BASELINE=0` | — |
| MLA | `MLA_GBSA_ROUNDS` | `MLA_GBSA_ASSERT_FASTER` | `MLA_GBSA_BASELINE=0` | `MLA_OUT_TOL` / `MLA_LSE_TOL` / `MLA_MAXLOG_TOL`(精度容差覆盖) |
| mHC | —(仅全局) | `MHC_ASSERT_FASTER` | `MHC_BASELINE=0` | — |
| FlashMLA bwd(冷 L2) | —(仅全局) | —(仅全局) | `FLASHMLA_GRAD_BASELINE=0` | 对标侧为冷 L2 核函数计时(不经 do_bench,backend 变量仅影响主测试) |
| FlashMLA bwd(do_bench) | —(仅全局) | —(仅全局) | `FLASHMLA_GRAD_DOBENCH_BASELINE=0` | 双侧 do_bench 全核口径,TL fn 与主测试 perf 同构 |
| RMSNorm | —(仅全局) | —(仅全局) | `RMSNORM_ATB_BASELINE=0` | ops 侧入口探测式(atb/ascend_transformer_boost/torch_npu),未适配时输出诊断并 skip |
| Lightning Indexer | —(仅全局) | —(仅全局) | `INDEXER_ATB_BASELINE=0` | `INDEXER_ACL_LIB`(libopapi_transformer.so 路径)、`INDEXER_BENCH_BACKEND` |
| Compressor fwd | —(仅全局) | —(仅全局) | `COMPRESSOR_FWD_NATIVE=0` | `COMPRESSOR_FWD_NATIVE_MODULE`/`COMPRESSOR_FWD_NATIVE_OP`(wheel 模块/op 名)、`COMPRESSOR_FWD_BENCH_BACKEND` |
| Compressor bwd | —(仅全局) | —(仅全局) | `COMPRESSOR_BWD_NATIVE=0` | `COMPRESSOR_BWD_NATIVE_MODULE`/`COMPRESSOR_BWD_NATIVE_OP`、`COMPRESSOR_BWD_BENCH_BACKEND` |
| M3 Sparse GQA(对标) | —(仅全局) | —(仅全局) | `M3GQA_OPS_BASELINE=0` | `M3GQA_OPS_INNER_PRECISE`(native 精度档,默认4)、`M3GQA_BENCH_BACKEND` |
| Lightning Indexer bwd | —(仅全局) | —(仅全局) | `LIWD_OPS_BASELINE=0` | `LIWD_OPS_RTOL`/`LIWD_OPS_ATOL`(数值门覆盖)、`LIBWD_BENCH_BACKEND`、`LIBWD_COMPILE_AUDIT=1`(离线 CCE 审计) |
| M-GroupGemm | —(仅全局) | —(仅全局) | `MGEMM_OPS_BASELINE=0` | `MGEMM_OPS_MODULE`/`MGEMM_OPS_OP`(对标算子覆盖)、`MGEMM_BENCH_BACKEND` |

其他:`MIXED_WORKER_TIMEOUT`(混合部署 worker 超时秒数,默认 900)。

## GQA 算子说明

- kernel 实现来自 [tilelang-asc](https://github.com/HelloWorld07-7/tilelang-asc)
  仓库 `examples/ascend/flash_attention/`(commit 77ced9c),`test_gqa.py`
  为不依赖原工程的自包含整合版(kernel 逐字内嵌,便于同步上游更新)。
- shape 泛化硬性约束(由 kernel 决定):
  - `D = 128` 固定;
  - `q_len = S1 * G` 与 `S2` 必须能被 128 整除;
  - `num_blocks` 必须整除 M tiles 数(`q_len / 128`);
  - 28 核满载最优配置 `num_blocks = 28`,要求 `q_len % 3584 == 0`。
- 测试规格:`dtype` 与 `out_dtype` 均固定为 **BF16**,`manual_schedule=False`(自动调度),
  精度容差 `atol = rtol = 1.6e-2`,均由用例默认值承载(不在测试函数里写死),
  需变更时在单个 case 中显式指定。
- 正确性判据(逐元素):`|out - ref| <= atol + rtol * |ref|`(对比 torch SDPA)。
- FIA 性能基准(`gqa/test_gqa_baseline.py`):对标 ops-transformer 源码构建安装的
  **FIA V5**(`aclnnFusedInferAttentionScoreV5`,50 参数 ABI,BSND、B=1、KV head=1),
  调用方式参照 [gqa_demo](https://gitcode.com/HelloWorld07-7/gqa_demo) 的
  `compare_gqa_fia.py`,运行时绑定(FIA context / ctypes ACLNN 桥)逐字复制自其
  `fia_online_build/`。FIA 必须在进程内**首次 NPU 操作前**进入、一进程绑定一组
  vendor/CANN,因此每个基准点运行在独立子进程
  (`gqa/fia_compare_worker.py`)。双侧同 seed 输入(Q [S1*G,128] / K,V [S2,128],
  BF16),tilelang 侧复用本文件 kernel,FIA 侧 BSND `(1,S1,G,D)` / `(1,S2,1,D)`,
  scale=1/sqrt(D);精度判据 `atol=rtol=1.6e-2`(与正确性用例一致),性能 do_bench
  msprof(tilelang 30w/20r、FIA 10w/20r),`ratio = FIA / TileLang`,> 1 表示 tilelang 更快:
  ```bash
  pytest gqa/test_gqa_baseline.py -v -s                  # 6 个基准点
  GQA_FIA_ROUNDS=3 pytest gqa/test_gqa_baseline.py -v -s        # 多轮
  GQA_FIA_ASSERT_FASTER=1 GQA_FIA_ROUNDS=3 pytest gqa/test_gqa_baseline.py -v -s
  ```
  FIA vendor 需先在服务器上按 gqa_demo 流程构建安装(源码构建 `fused_infer_attention_score`
  并 install 出 `op_api/lib/libcust_opapi.so`);
  默认从环境变量 `OPST_VENDOR_ROOT` 读取,其次 `<gqa>/vendors/custom_transformer`;
  未安装时用例优雅 skip(不阻塞主套件),`GQA_FIA_BASELINE=0` 可强制跳过。

## MHA 算子说明(mha)

- kernel 实现来自 [dangyw18/tilelang](https://github.com/dangyw18/tilelang/tree/49a51226eb4068d5c0bf205cee886d2a7dcf0b05/examples/ascend/flash_attention/)
  (commit 49a5122),`test_mha.py` 为不依赖原工程的自包含整合版。
  **与 `gqa/` 的 kernel 是不同版本**(本版支持动态 shape、Q 每 KV 迭代重载 L0A、
  softmax 先缩放写回、无 unit_flag_ctrl),两份 kernel 独立维护、勿混用。
- 约束(由 kernel 决定):
  - `D = 128` 固定;`kv_len` 必须被 128 整除(动态/静态均要求);
  - **静态**编译时 `q_len` 也必须被 128 整除;**动态**(`T.dynamic`,一次编译多 shape
    复用)时 `q_len` 允许非对齐(如 4097,GM 尾部 clamp + L1 零填充);
  - `num_blocks` 显式指定要求静态 q_len 且整除 M tiles(`ceil(q_len/128)`);
    默认 `None` = 每 core 一个 M tile(M tiles=28 的 shape 天然用满 28 核)。
- 测试规格:`dtype=bfloat16`、`out_dtype=float32`(规格 O 为 FP32,fork MHA 口径)、
  `atol = rtol = 5e-2`(MHA 规格,对齐 fork `rel<0.05` 判据口径),
  均由用例默认值承载,需变更时在单个 case 中显式指定。
- **形状泛化规格**(用户提供):`num_heads=1`、`head_dim=128`(均静态)、
  `scaling=0.0884`(= `1/sqrt(128)` 舍入,即 kernel 默认 `softmax_scale`)、
  无 causal(全量双向注意力)、`dropout=0`;`sq ∈ [128, 64k]`、`T ∈ [128, 64k]` 且
  `T % 128 == 0`;输入 Q/K/V BF16 `[sq|T, 128]`,输出 O FP32 `[sq, 128]`。
  "sq/T 动态"指 shape 为变维度:静态对齐点(编译时固定)与动态编译(`T.dynamic`
  一次编译多 shape)均在规格内,非对齐 sq 仅由动态路径承载。
- 性能计时参数采用 fork 口径(`_n_warmup=30, _n_repeat=500`,msprof_detail),
  可选 torch SDPA 基准对比(`MHA_BENCH_TORCH=0` 关闭)。

### 用例分布(mha)

> 泛化表 `MHA_CASES` 11 个 case 全部落在规格范围(sq/T ∈ [128, 64k]、T%128==0):
> 保留 fork 全部静态点(均在规格内),补充规格上界(64k)、非对齐 sq(4097/65535)、
> 双向非方阵(sq<T 与 sq>T)与 T 上界长上下文点;`validate_case` 内置规格范围校验。

| 分组 | case |
|---|---|
| 静态·小 shape | `mha_static_q128-k128`(sq=T=128 规格下界)、`mha_static_q256-k256`、`mha_static_q1024-k1024` |
| 静态·基准/28 核 | `mha_static_q4096-k4096`(fork 基准,M tiles=32,perf)、`mha_static_q3584-k3584`(M tiles=28)、`mha_static_q7168-k7168_nb28`(M tiles=56,perf) |
| 动态·非对齐 sq | `mha_dyn_q4096-k128_q4097-k128_q4097-k256`(fork 动态用例)、`mha_dyn_q4097-k4096_q8192-k16384_q16384-k8192`(非对齐+双向非方阵) |
| 动态·T 上界/sq 上界 | `mha_dyn_q4096-k65536`(T=64k 长上下文,sq<T)、`mha_dyn_q65535-k65536`(sq 上界非对齐) |
| 动态·上界 perf | `mha_dyn_q32768-k32768_q65536-k65536`(64k×64k,perf)、`mha_dyn_q4096-k4096_q7168-k7168`(fork 动态大 shape,perf;动态编译中档对照) |

#### MHA 性能对标(op-transformer flash_attn)

- 脚本:`mha/test_mha_baseline.py` —— tilelang MHA vs `cann_ops_transformer.ops.flash_attn`,
  8 个基准点对齐泛化规格(H=1):下界 128 → 1024/4096/7168 → 非对齐 4097(动态编译)
  → 非方阵 8192×16k → 32768 → 64k×64k 上界。
- 调用方式:先 `flash_attn_metadata(num_heads_q=1, num_heads_kv=1, head_dim=128, ...)` 生成
  metadata,再 `flash_attn(q, k, v, metadata=..., softmax_scale=1/sqrt(128), layout_*=BSND
  , mask_mode=0)`,BSND `[B=1, S, 1, 128]` 输入。
- 求同:双侧同一份 BF16 输入、同一 softmax scale、`mask_mode=0`(全量注意力,对齐
  tilelang MHA 无因果 mask);tilelang 侧对齐点静态编译(最优口径,与 flash_attn 按
  shape tiling 一致)、非对齐点动态编译。O 输出 dtype 差异(规格 FP32 由 tilelang 侧
  承载;flash_attn 输出为输入 dtype BF16)不影响计时对比。
- 限制:`flash_attn` 仅 Ascend 950PR/950DT 支持(A3/A2/910 不支持),不可用时优雅 skip,
  不阻塞主套件;`MHA_FA_BASELINE=0` 强制跳过,`MHA_FA_ROUNDS` / `MHA_FA_ASSERT_FASTER`
  控制轮数与"必须更快"断言。
- 运行:`pytest mha/test_mha_baseline.py -v -s`

## DSA 算子说明(dsa)

- kernel 实现来自 [HhpPCc007/tilelang-asc](https://github.com/HhpPCc007/tilelang-asc/blob/3c34da6ee7bd102f91b85f2fa46bdc5e71b0b96a/examples/ascend/glm_dsa/core.py)
  (commit 3c34da6),`test_dsa.py` 为不依赖原工程的自包含整合版。
- 输入契约(kernel 固定属性:64 头 / head_dim=256 / scale=0.0625 / TopK 上限 2048):
  - Q/K/V `[B,64,sq 或 T,256]` BF16(每头独立);indices `[B,sq,Ksel]` int32
    (`Ksel=min(2048,T)`,唯一有效位置,无 -1);mask `[B,1,sq,T]` bool;
    O `[B,sq,64,256]` BF16
- shape 约束极宽松:B/sq/T 只需为正(非对齐长度如 T=96/160/257/2049 走标量回退路径);
  `num_blocks` 默认自动取 min(cube 核数, 任务数)(28 核卡上 ≤ 28),
  显式指定须满足 `0 < nb <= B·sq·(64/heads_per_task)`;`heads_per_task` 默认 4。
- 测试规格:`dtype=out_dtype=BF16`(kernel 固定),FP32 golden,
  `atol = rtol = 1e-2`(fork test 口径),均由用例默认值承载。
- 特殊回归(fork 同款):全 mask 输出全零(非 NaN)、单 tile 双 AIV 半区贡献(0.5 均值)、
  SIMD vector-mask 探针(kv=256/2048/8192,精确 0/1 flag)。
- 性能计时口径:msprof_detail,30 预热 / 100 重复;flops = 4·B·sq·64·256·Ksel;
  DSA 无直接等价 torch 算子,不附带 torch 基准(fork 以 GBSA 为对照,不在本仓库内)。
- 注意:`reference_attention` 为 Python 逐 query 循环的 FP32 golden,大 shape(如 sq=448)较慢属预期。

### 用例分布(dsa)

| 分组 | case |
|---|---|
| 单 TopK block(Ksel≤128) | `dsa_b1_sq32_t96_nb8`(mixed / all_keep) |
| 多 TopK block | `dsa_b1_sq32_t1024_nb8`、`dsa_b1_sq16_t2048_nb8`(perf) |
| batch 维 | `dsa_b2_sq32_t512_nb16` |
| 全 mask→全零 | `dsa_b1_sq32_t512_nb8_all_drop` |
| 残块尾 / 非对齐 T | `dsa_b1_sq16_t160_nb8`(Ksel=160)、`dsa_b1_sq8_t257_nb8`、`dsa_b1_sq4_t2049_nb4`(TopK 上限) |
| 自定义 head 分组 | `dsa_b1_sq16_t2048_hpt32`、`dsa_b1_sq17_t2049_hpt2`、`dsa_b1_sq1_t257_hpt64` |
| 任务数不整除核数 | `dsa_b1_sq3_t257_nb28` |
| README 性能参考 | `dsa_b1_sq448_t4096`(perf) |
| 独立用例 | `test_both_halves_of_a_tile_contribute`、`test_vector_mask_flags[256/2048/8192]` |

## QSA 算子说明(qsa)

- kernel 来自 [voidLitchi/tilelang](https://github.com/voidLitchi/tilelang/tree/qsa-exp-test/examples/ascend/qsa)
  (分支 qsa-exp-test),`kernel.py` 逐字复制(无改动,其导入均为 tilelang 绝对导入)。
  `test_qsa.py` 整合了上游的 compile.py / testing.py / test_qsa.py / run.py。
- 契约(Qwen3.8-Flash-Next 固定):24 Q 头 / 2 KV 头 / 组 12 / head_dim 256 /
  scale 0.0625 / BF16 输入输出 / FP32 累加 / 4-token 稀疏单元 /
  逻辑宽度 2051 / 物理宽度 2176 / 3 级流水。
- 单一打包视图边界:`tokens ∈ [1, 262144]`,`kv ∈ [4, 4194301]`(int32 GM 偏移上限);
  `aic_count ∈ (28, 32, 36)`,默认 28(匹配测试卡);动态模式一次编译多 shape 复用。
- 泛化规格(多请求 varlen 打包,requests 形式,动态编译复用):
  单请求 KV 长 `s_b ∈ [24K, 1M]`(24576~1,048,576),满足 `1 ≤ q_b ≤ s_b`;
  批量 `B ∈ [1, 128]`(单请求/等长批量/不等长混合,允许非 4 对齐起点);
  总查询行 `T = Σ q_b ∈ [1, 32K]`;总 KV 长 `S_kv = Σ s_b ∈ [24K, 4,194,301]`
  (多请求打包可超 1M,受 int32 寻址上限与显存约束)。
  实现:上游 compare_gbsa.selections 的 varlen 槽位生成(每行 causal 可见行
  `visible = s_b-q_b+1+i`,`min(512, visible//4)` 个升序整块 + 末尾残块)。
- 精度规格:逐元素 `rtol = atol = 1e-2`(上游口径);双 tile 交接回归精确比对(0/0)。
- 性能:msprof(上游 run.py 口径),30 预热/20 重复;`QSA_BENCH_BACKEND` 可换。

### 用例分布(qsa)

> 泛化用例表 `QSA_CASES` 仅含规格内 requests 形式;kernel 单视图契约下界
> (kv=4/8/2048 等, 非规格范围) 归入独立的 `test_qsa_kernel_contract` 回归。

| 分组 | case |
|---|---|
| 单请求 decode | `qsa_b1_t1_skv24576`(s_b 下界 24K)、`qsa_b1_t1_skv262144`(256K)、`qsa_b1_t1_skv1048576`(1M 上界, perf) |
| 单请求 prefill | `qsa_b1_t4096_skv32768`、`qsa_b1_t4096_skv262144`、`qsa_b1_t4096_skv1048576`(perf)、`qsa_b1_t32768_skv32768`(T=32K 上限, perf) |
| 等长批量 | `qsa_b32_t32_skv786464`(B=32)、`qsa_b128_t128_skv3145728`(B=128 上限, perf)、`qsa_b4_t16384_skv262144`(prefill B=4) |
| 不等长混合(非 4 对齐) | `qsa_b3_t30_skv122886`(上游 C03, perf)、`qsa_b3_t7168_skv229376`(混合 prefill)、`qsa_b3_t6_skv3145728`(超 1M 总量) |
| kernel 契约回归(非泛化) | `test_qsa_kernel_contract`: `qsa_t1_kv4`、`qsa_t3_kv8`、`qsa_t16_kv2048`、`qsa_t64_kv4096`、`qsa_t4096_kv32768_aic32`、`qsa_t16_kv2048_aic36` |
| 独立用例 | `test_dynamic_shape_reuse`(tokens/kv 动态复用)、`test_requests_dynamic_reuse`(requests 跨批量/单请求/混合)、`test_two_tile_handoff`(精确比对) |

## KDA 算子说明(kda)

- kernel 来自 [shakespearjia/tilelang](https://github.com/shakespearjia/tilelang/tree/kdaSupport/examples/ascend/kda)
  (分支 kdaSupport),`kda_prefill.py`(~1600 行)逐字复制。
  `test_kda.py` 整合了上游 run_prefill.py 的 kda_ref 参考、输入生成、varlen 工具和容差判定。
  2026-12-03 合入 [yangsichan/tilelang-asc PR#19](https://github.com/yangsichan/tilelang-asc/pull/19)
  提交 `bfa5ef0`(精度修复):varlen 尾部零填充由 `T.fill` 改为 SIMD 写零
  (`simd_zero_tail_rows`/`simd_zero_beta_tail`),接口与测试契约不变。
- 契约(Kimi K2/K3 delta rule 线性注意力):B=1 packed BSND,H=HV 偶数,K=V=128,BT=64,
  BF16 激活 + FP32 raw-gate,sigmoid gate 下界 -5,num_seqs ≤ 1024;
  cu_seqlens [N+1] int64(省略 = 单序列 [0,T]);初始/最终状态 FP32 [N,H,128,128];
  28 核卡上 grid 自动取 28 AIC。
- 精度规格(mixed tolerance,上游口径):`atol=rtol=2^-6`,匹配率 ≥ 99%,`max_abs ≤ 1.0`。
- 对齐/非对齐路径:序列长度均为 64 的倍数走 **aligned** 全 chunk Cube 路径,
  否则走 **varlen** 路径(尾部短 chunk 零填充)。
- 性能:msprof(上游 run_prefill.py 口径),8 预热/20 重复;`KDA_BENCH_BACKEND` 可换。

### 用例分布(kda)

> KDA 泛化规格:T ∈ [2^7(128) .. 2^16(65536)],H ∈ {96,48,24,12}(HV=H 且偶),
> N ∈ {16,32,64,128};B=1 打包 BSND,K=V=128,BT=64;q/k/v/beta 为 BF16,
> raw_g/A_log/dt_bias 为 FP32;gate 在 kernel 内计算(下界 -5),1/sqrt(K) 乘在
> qg@h 与 Aqk@vn 两项。规格外边界(单序列 N=1 / H=2)归入契约回归。

| 分组 | case |
|---|---|
| T 上下界 | `kda_t128_n16_h12_vl`(T=2^7,seq=8 非对齐)、`kda_t65536_n128_h96`(T=2^16,seq=512) |
| H × N 网格(H∈{96,48,24,12},N∈{16,32,64,128}) | 16 条:每 (H,N) 组合一次,seq=64/128/256/512 递增,如 `kda_t1024_n16_h96`、`kda_t2048_n32_h96`、`kda_t65536_n128_h12` 等 |
| varlen 样本 | `kda_t6144_n16_h24_vl`、`kda_t12288_n32_h48_vl`、`kda_t16384_n128_h96_vl`(非 64 对齐 → varlen 路径) |
| perf | `kda_t16384_n64_h96`、`kda_t32768_n64_h48`、`kda_t65536_n128_h48` |
| 契约回归(非泛化) | `test_kda_kernel_contract`: `kda_t128_n1_h2`(上游 smoke)、`kda_t65536_n1_h96`(N=1 上界) |

## MLA 算子说明(mla)

- kernel 来自 [HelloWorld07-7/tilelang-asc](https://github.com/HelloWorld07-7/tilelang-asc/tree/570722dbc588f2584ec632b6915cbc57132c69b4/examples/ascend/mla)
  (commit 570722d),`mla_prefill.py`(原名 `prefill.py`, ~84KB)+ `mla_decode.py`
  (原名 `decode.py`, ~87KB)逐字复制;加 `mla_` 前缀避免与 `lightning_indexer/`
  同名模块在 `sys.modules` 中互相阴影(否则全量收集时后收集的 MLA 会被跳过)。
  `test_mla.py` 整合上游测试并增加用例表/性能用例。
- **Prefill 泛化规格**(用户):H=64/kv_heads=1/head_dim=d_v=512(静态)、
  sm_scale=1/sqrt(512)(必传)、**Sq∈[1,64k]**、**Skv∈[2048,1M]**、index_topk=512
  (静态)、**T∈[2048,8192] T%64==0**、attn_sink `[64]` FP32 可选、topk_length
  `[Sq]` 可选;Q `[Sq,64,512]` / KV `[Skv,1,512]` BF16(K/V 共用)/ indices
  `[Sq,1,T]` int32;输出 O `[Sq,64,512]` BF16 + max_logits/lse `[Sq,64]` FP32。
- **Decode 泛化规格**(用户):H=64/kv=1/D=512、softmax_scale=1/sqrt(512)、Sq=1、
  **B∈[1,128]**、Nc·P<1M 且 1M 整除、P>1、**T∈[2048,8192] T%64==0**、
  attn_sink/topk_length 可选、causal=False、is_fp8_kvcache=True、num_splits=None;
  Q `[B,1,64,512]` BF16 / k_cache `[Nc,P,1,528]` FP8 字节容器 / indices
  `[B,1,T]` int32,可选 extra_k_cache(FP8 528/FP4 288);输出 O `[B,1,64,512]`
  BF16 + lse `[B,64,1]` FP32。
- **精度规格**(用户判据,TileLang vs Torch;`MLA_OUT_TOL`/`MLA_MAXLOG_TOL`/
  `MLA_LSE_TOL` 可调):prefill O@**1.6e-2**、max_logits@**1e-5**、lse@**1e-5**;
  decode O@**1.6e-2**、lse@**1e-5**(输出无 max_logits)。
- 性能:msprof_detail,30 预热/100 重复(上游 example 口径)。
- 对标 ops-transformer:[sparse_flash_mla](https://gitcode.com/cann/ops-transformer/tree/master/attention/sparse_flash_mla)
  + [metadata](https://gitcode.com/cann/ops-transformer/tree/master/attention/sparse_flash_mla_metadata)
  (prefill TND 同 BF16 / decode ops 侧反量化计入,见 `test_mla_baseline.py`)。

### 用例分布(mla)

> Prefill 参考实现为逐行 Python 循环,correctness 表 sq ≤ 1024;sq 上界
> (4096~64k)归入 `PREFILL_PERF_CASES` 专用性能表(不做 CPU 数值对比)。
> 两表均内置规格范围校验(Sq/Skv/T、B/T/tokens)。

| 分组 | case |
|---|---|
| Prefill 泛化(correctness) | `sq1_kv2048_t2048`(Sq/Skv/T 下界)、`sq8_kv4096_t2048_sink`、`sq64_kv8192_t4096`、`sq512_kv65536_t4096_sink`、`sq1024_kv8192_t8192`(T 上界)、`sq128_kv1048576_t2048`(Skv 上界 1M)、`sq1024_kv2048_t2048`(perf) |
| Prefill perf 专用(大 sq) | `sq4096_kv65536_t4096`、`sq16384_kv262144_t8192`、`sq65536_kv1048576_t2048`(全上界) |
| Prefill 专项(契约回归,规格外) | 变长 topk_length(零长度行)、全无效索引 |
| Decode 泛化(correctness) | `b1_t2048_tok65536_p64`(B/T 下界)、`b2_t2048_tok131072_p64_sink`、`b4_t4096_tok262144_p64_int8`、`b8_t8192_tok524288_p64_sink`(T/tokens 上界)、`b32_t8192_tok65536_p64`、`b128_t4096_tok65536_p64`(B 上界,perf)、`b1_t8192_tok524288_p64_float8_e4m3fn`、`b2_t2048_tok65536_p8`(P 变体)、`..._ex512_fp8`、`..._ex512_fp4`(extra) |
| Decode 专项(契约回归,规格外) | 变长 topk_length(零长度行)、全无效索引 |
| 性能 | prefill 4 条(1 correctness perf + 3 专用)+ decode 3 条 |

## FlashMLA bwd 算子说明(flashmla)

- kernel 实现来自 [yangsichan/tilelang-asc PR #36](https://github.com/yangsichan/tilelang-asc/pull/36)
  (buaazhangs:flashmla_bwd @ 8b69159),`flashmla/kernel_bwd.py` 为逐字平铺
  (`sparse_attention_bwd`:单 MixedKernel 融合 Δ 预处理 + 5-GEMM 反向循环 +
  SyncAll 屏障 + dKV FP32→BF16 转换)。**独立于 `mla/` 目录,两者无关联**。
- 契约(用户规格):`H=64`、`H_kv=1`、`D=512`、`scaling=1/sqrt(512)`、无独立
  causal(因果与无效位置由 Indices 控制)、`sink=True`;`nq/nk ∈ [1, 64k]` 无整除
  约束(支持非对齐如 4017),`topk ∈ [64, 2048]` 且 `%64==0`;Q/KV/O/dO/dQ/dKV
  BF16,LSE/Sink/Delta/dSink FP32,Indices INT32(-1 无效)。
- 调用层 3 个 workspace:`Delta [nq,64]`、`LSE_tot [nq,64]`、`dKV_accum [nk,512]`
  (atomic 累积,计时口径含清零,对齐 PR example)。
- **core_count 适配**:上游默认 36(950DT),测试运行时取
  `cube_core_num` 自动适配(28 核卡传 28)。
- 精度(逐元素 `|out-ref| <= atol + rtol*|ref|`,分块 FP32 参考,对齐 PR):
  dQ/dKV `atol=rtol=3e-2`(BF16),dSink `1e-2`(FP32);`nq > 4096` 冒烟
  (跑通 + 有限性,参考 CPU 分钟级 — 对齐 PR check 阈值)。
- 性能:`do_bench(msprof_detail, 5/10)`(PR example 口径),`PERF_ROUNDS`
  多轮中位数;`TFLOPS = 5*2*nq*64*topk*512`(5 GEMM,PR 口径)。
- PR 实测参考(950DT,486.6 TFLOPS 峰值):4096×4096 topk=640 → 2257us /
  380.6 TFLOPS / 78.2% MFU(vs ops 5257us,2.33x);topk=2048 → 85% MFU。

### 用例分布(flashmla)

> 13 correctness + 9 perf;`nq=nk` 建议值系列(2048~32768, topk=640)+
> topk 覆盖(64/128/2048)+ 非对齐(4017×4019)+ 非方阵(nq<nk / nq>nk)+
> PR 回归边界(全无效行 / nb=1 / nq<core_count)。

| 分组 | case |
|---|---|
| PR 回归边界 | `q65-k95-t128_allinv`(全无效行)、`q65-k128-t64`(nb=1)、`q4-k128-t128`(nq<core_count) |
| 规格主 shape | `q2048/4096/8192/16384/32768-k同-t640`(nq=nk 建议值系列,perf) |
| topk 覆盖 | `q4096-k4096-t128`(小 topk)、`q4096-k4096-t2048`(上界,perf) |
| 非对齐/非方阵 | `q4017-k4019-t640`(perf)、`q4096-k8192-t2048`(nq<nk,perf)、`q16384-k8192-t640`(nq>nk) |

## RMSNorm 算子说明(rmsnorm)

- kernel 实现来自 [yangsichan/tilelang-asc PR #40](https://github.com/yangsichan/tilelang-asc/pull/40)
  (lyz-hw:ascend-rmsnorm-bf16 @ a868efd),`rmsnorm/kernel.py` 逐字平铺
  (`_rms_norm_fwd_kernel → rms_norm_fwd` / `_rms_norm_bwd_kernel → rms_norm_bwd`,
  `@tilelang.jit` 直调);launcher(`rmsnorm_op.py`,PR 原名 `rmsnorm.py`,平铺
  防目录同名阴影改名)与 FP32 autograd 参考(`reference.py`)亦逐字。
- 契约(用户规格):`batch_size ∈ [1, 1048576]` 动态无整除约束;`dim ∈ [64, 8192]`
  且 `%64==0` 静态;`has_gamma` 静态 True/False;`aiv_cores ∈ {56, 64}`(运行时取
  `vector_core_num`,950PR=56);`axis=-1`;BF16 输入输出(X/Y/DY/DX BF16,
  RSTD/DG FP32)。
- **两处以 PR head 实现为准的规格差异**:① epsilon = 1e-7(kernel/参考一致,
  规格文本 1e-5);② DG 无需调用方清零(head `a868efd` 起每核无条件写
  DG_PARTIAL 含零向量,launcher `sum` 归约后按 gamma dtype 返回)。
- 精度(逐元素,分块 FP32 autograd 参考):Y/RSTD/DX/DG `atol=rtol=1e-2`
  (PR test 口径);大 batch(`>8192` 行)参考分块计算(行独立 + DG 贡献可加)。
- 性能:do_bench(msprof_detail, 10/50),fwd/bwd 独立 perf 用例;fwd 单 kernel,
  bwd 含 DG partial 归约(launcher 完整口径);输出有效带宽 GB/s;
  `PERF_ROUNDS` 多轮中位数。
- PR 实测参考(950PR 56 AIV,msprof op kernel boundary):`1048576×8192`
  fwd 22641us / bwd 35004us;vs CANN fwd 1.0~1.46x、bwd 1.23~2.12x。

### 用例分布(rmsnorm)

> 23 correctness(PR 8 条回归 + 规格泛化 5 + perf 镜像 10)+ 10 fwd perf +
> 10 bwd perf;`dim` 上下界(64/8192)、batch 上下界(1/1048576)、奇数行、
> 非 2 幂 dim、单行、两行/块配对、column-first/register-cache 调度分支全覆盖。

| 分组 | case |
|---|---|
| PR 回归(调度分支) | `r1-d64`(单行+dim 下界)、`r4-d1792`、`r64-d1792`(两行/块)、`r65-d1792`(奇数尾)、`r128-d256`(gamma 寄存器)、`r129-d192_nogamma`(非 2 幂 dim)、`r4096-d1792`(column-first)、`r256-d8192`(dim 上界) |
| 规格泛化 | `r2-d64`、`r3-d4096`、`r33-d512_nogamma`、`r1000-d8192`、`r16384-d8192`(分块参考) |
| 性能(rows×dim) | `r2/r64/r1024/r16384/r131072/r1048576-d1792`、`r1048576-d64`(上下界角)、`r1048576-d8192`(全上界角)、`r65536-d4096`、`r242144-d1792`(非常规大数) |

### 性能基准(MHA / KDA / QSA / GQA-FIA / MLA / FlashMLA / RMSNorm / Lightning Indexer / Compressor / M3 Sparse GQA / Lightning Indexer bwd / M-GroupGemm)

| 算子 | 基准脚本 | 对标算子 | 状态 |
|---|---|---|---|
| MHA | `mha/test_mha_baseline.py` | `cann_ops_transformer.ops.flash_attn` (Ascend 950 系列) | ✅ 可用(8 条用例, 不支持平台优雅 skip) |
| GQA | `gqa/test_gqa_baseline.py` | ops-transformer `fused_infer_attention_score` 构建的 **FIA V5**(`aclnnFusedInferAttentionScoreV5`) | ✅ 需已安装 FIA vendor,缺失优雅 skip(6 条用例) |
| KDA | `kda/test_kda_baseline.py` | `cann_ops_transformer.ops.chunk_kda_fwd` | ✅ 可用(11 条用例, 规格网格代表点) |
| QSA | `qsa/test_qsa_baseline.py` | `cann_ops_transformer.ops.generic_block_sparse_attention` (GBSA) | ✅ 可用(12 条用例, requests 规格点) |
| DSA | `dsa/test_dsa_gbsa_baseline.py` | `cann_ops_transformer.ops.generic_block_sparse_attention` (GBSA) | ✅ 可用(4+4 条用例) |
| mHC | `mhc/test_mhc_baseline.py` | ops-transformer **experimental/mhc**(`mhc_pre_ext`/`mhc_post_ext`/`mhc_res_ext`) | ⚠️ 需编译安装 vendor(2 条用例) |
| MLA | `mla/test_mla_baseline.py` | `cann_ops_transformer.ops.sparse_flash_mla` (AscendC SparseFlashMla) | ✅ 可用(10 条用例: prefill 5 + decode 5, 不支持平台优雅 skip) |
| FlashMLA bwd | `flashmla/test_flashmla_bwd_baseline.py` | `cann_ops_transformer.ops.sparse_flash_mla_grad` (AscendC SparseFlashMlaGrad) | ✅ 冷 L2 kernel-only 口径(PR 对比口径,ratio 可交叉验证 2.33x 等);4 条用例 |
| FlashMLA bwd (do_bench) | `flashmla/test_flashmla_bwd_baseline_dobench.py` | 同上 | ✅ do_bench 全核口径(仓库统一口径,TL 数字与主测试 perf 直接对齐);4 条用例 |
| RMSNorm | `rmsnorm/test_rmsnorm_baseline.py` | CANN RMSNorm / RMSNormGrad(ascend-transformer-boost) | 🔶 ops 侧 Python 入口探测式(atb / ascend_transformer_boost / torch_npu 候选),未适配时输出 [ops][probe] 诊断并 skip(TL 数字照常输出);10 条用例×fwd/bwd |
| Lightning Indexer | `lightning_indexer/test_lightning_indexer_baseline.py` | `aclnnQuantLightningIndexerV2`(libopapi_transformer.so, native_acl ctypes 直绑) | 🔶 需 CANN ops-transformer 的 libopapi_transformer.so(可 `INDEXER_ACL_LIB` 指定);8 条用例(PR Report 对标表核心点) |
| Compressor fwd | `compressor_fwd/test_compressor_fwd_baseline.py` | ops-transformer `compressor`(实测 CANN 9.3.0.B080 命中 `_compressor_forward`,schema 关键字绑定) | ✅ 已实测命中(9 条用例,全部来自 PR performance.csv,打印 CSV 参考值);未命中时 [baseline-probe] 诊断并 skip |
| Compressor bwd | `compressor_bwd/test_compressor_bwd_baseline.py` | ops-transformer `compressor_grad`(实测命中 `_compressor_backward`: d_cmp_kv/softmax_score 参数名,无 out_cu_seqlens,4 张量返回) | ✅ schema 已实测适配(别名表含 dcmpkv/softmaxscore;shape 不符回退展平比较;调用失败打印诊断并 skip);10 条用例(含 t32768/t131072 大点,默认全部运行) |
| M3 Sparse GQA | `m3_sparse_gqa/test_m3_sparse_gqa_baseline.py` | ops-transformer **experimental/attention/minimax_sparse_attention_split_kv**(`torch.ops.custom.npu_minimax_sparse_attention_split_kv`, PA paged + TND) | ⚠️ 需编译安装该算子 torch_ops_extension(build_and_install.sh);同场景 CSR 复用 opst golden;未安装时 [baseline-probe] 诊断并 skip(TL 数字照常输出);7 条用例(含 4k/8k 大场景,默认全部运行) |
| M-GroupGemm | `mgroupgemm/test_mgroupgemm_baseline.py` | ops-transformer **gmm/grouped_matmul**(aclnnGroupedMatmulV5, 需求 commit 6a038b4;M 轴分组单 Tensor 场景: x[M,K]+weight(g,N/K)+group_list cumsum, splitItem=3, BF16 非量化) | 🔶 入口探测(torch_npu.npu_grouped_matmul → torch.ops 各源) + 签名/weight 朝向/group_list 语义四变体自适应;分组切片对照 3e-2/99.5%;未命中时 [baseline-probe] 诊断并 skip;6 条用例(含 m64k 大点,默认全部运行) |
| Lightning Indexer bwd | `lightning_indexer_bwd/test_lightning_indexer_bwd_baseline.py` | ops-transformer `sparse_lightning_indexer_kl_loss_grad`(官方 torchapi 适配:KL 融合反向 `dI=y·Σp−p`,配套 metadata 预生成,TND 3D 视图 + mask_mode=0) | ✅ 已实测走通(4k/8k 数值门 PASS);baseline 用 p=valid 均匀分布反推同一 dI 喂 tilelang → dq/dk/dw 数值级门(3e-2/99.5%,双 scale 尝试)+ softmax_out 核对;16k-causal 点因 native 主算子设备端崩溃(507015,粘性毒化进程流)暂时移出(shape 仍在主测试 perf 表);7 条用例(含 64k/1M/batch128 上界,默认全部运行) |

- MHA 基准:先 `flash_attn_metadata` 再 `flash_attn`(BSND、B=1、H=1、同 seed 同输入、
  `softmax_scale=1/sqrt(D)`、`mask_mode=0` 全量注意力),双侧对齐 tilelang MHA 单头
  kernel(对齐点静态编译最优口径、非对齐点动态编译),msprof 2/5;8 个基准点覆盖
  规格 sq/T∈[128,64k]:下界 128、非对齐 4097、非方阵 8192×16k、64k×64k 上界。
  仅 Ascend 950PR/950DT 支持,不可用时优雅 skip(不阻塞主套件)

- GQA 基准:对标 ops-transformer 源码构建安装的 FIA V5(50 参数 ABI, BSND、B=1、
  KV head=1),调用方式与运行时绑定逐字参照 `gqa_demo` 仓库的
  `compare_gqa_fia.py` + `fia_online_build`;每个基准点在独立子进程运行
  (FIA 必须在进程内首次 NPU 操作前进入),双侧同 seed 输入,BF16,
  判据 `atol=rtol=1.6e-2`,do_bench msprof(tilelang 30w/20r, FIA 10w/20r);
- KDA 基准:上游 `bench_kda_ascendc_vs_tilelang.py` 调用方式,双侧相同输入
  (同一份打包张量 + 同一份 cu_seqlens),msprof 2/5;基准点 11 条覆盖
  T 上下界 / H×N 网格代表点 / varlen 非对齐路径
- QSA 基准:上游 `compare_gbsa.py` 调用方式,GBSA 需 metadata,msprof 10/20;
  基准点全部为 requests 形式 (泛化规格范围):decode 24K/256K/1M、B=32/128 批量、
  prefill 32K/256K/1M/T=32K、混合 C03、混合 prefill、超 1M 总量(12 条)
- MLA 基准(用户 prefill/decode 双规格):对标 ops `sparse_flash_mla`(两段 metadata
  调用)—— **prefill** 走 TND 布局,双侧同一份 BF16 Q/KV/indices 零布局转换
  (cu_seqlens_q=[0,Sq] / cu_seqlens_cmp_kv=[0,Skv]),5 点覆盖 Sq∈[1,64k] /
  Skv∈[2048,1M] / T∈[2048,8192] 含全上界;**decode** tilelang 直接消费 FP8 cache,
  ops 侧计时内含 FP8 反量化 + B>1 的 BSND 复制(用户口径:标杆不支持 FP8 KV),
  5 点覆盖 B∈[1,128] / T / tokens;msprof_detail 30/100;不可用时优雅 skip
- 均支持 `*_ROUNDS`(多轮)和 `*_ASSERT_FASTER`(验收断言);**全局变量 `PERF_ROUNDS`
  优先于各算子局部 `*_ROUNDS`,`PERF_ASSERT_FASTER` 优先于局部 `*_ASSERT_FASTER`**
  (如 `PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest ...` 一次设置全部基准的验收+多轮),
  各算子局部变量仍可单独覆盖
- **主测试 perf 同样受 `PERF_ROUNDS` 控制**:多轮 do_bench 取**中位数**作为最终性能结果
  (默认 1 轮=各算子上游口径;>1 时输出每轮 `[perf] round i/N`,最终 `[perf][tilelang]`
  行为中位数并标注"N 轮中位数")——汇总表的 tilelang耗时(us) 以中位数为准
  (中间轮输出不带 `[perf][tilelang]` 前缀,不影响汇总解析)
- **主测试 perf 已覆盖全部基准对齐点**(各算子 `*_BASELINE_CASES` 的每个 shape 在
  主测试 perf 表中都有 `perf=True` 镜像,标注"基准镜像"):baseline 因依赖缺失
  skip 时,主测试 perf 仍能给出这些 shape 的 tilelang 单侧耗时;汇总表中同一
  shape 的 tilelang 耗时列与 ratio 列可直接对齐
- mHC 基准(实验性):对标 ops-transformer **experimental/mhc** 的三个独立算子
  (`mhc_pre_ext` / `mhc_post_ext` / `mhc_res_ext`,需按 experimental/mhc README
  cmake + setup.py 编译安装 vendor):Pre 对标 `mhc_pre`(N 归 1 加权求和)、
  Post 对标 `mhc_res`(N×N 矩阵混合);由于 tilelang mHC 是一次 launch 完成完整
  计算(Pre 含投影/RMS/系数、Post 含广播+矩阵混合),ops 侧是简单 einsum 算子,
  数学不完全同构——性能对比以"同 shape 等效元素量"为口径;不可用时优雅 skip

### GBSA 性能基准(dsa/test_dsa_gbsa_baseline.py)

对标 [ops-transformer](https://gitcode.com/cann/ops-transformer/tree/master/attention/generic_block_sparse_attention)
的 GBSA 算子(主算子 + [metadata 前置算子](https://gitcode.com/cann/ops-transformer/tree/master/attention/generic_block_sparse_attention_metadata)):

- **依赖**:`cann_ops_transformer` 包(ops-transformer 仓库安装;fork 验证用 commit
  `aaad76f2`),未安装时优雅 skip,不影响 DSA 主套件;
- **口径**:GBSA 侧被计时内容 = 索引适配(mask 折叠,pack_indices 口径)+ metadata 生成 +
  主算子(完整调用链,输入在 NPU);tilelang 侧 = kernel 调用;ratio = GBSA / TileLang;
- **语义对齐**:GBSA 侧使用 TND 布局(实测服务器 CANN 9.2.0 的 metadata 算子仅支持
  TND qInputLayout,BNSD 报 EZ1001),Q/K/V 由 DSA 的 `[B,H,S,D]` 转为
  `(B·S,H,D)/(B·T,H,D)` 并配 `cu_seqlens` 前缀和(转换计入 GBSA 侧计时);
  `block_shape=[1,1]` token 级稀疏对齐 per-position top-k;逐位置 mask 折叠进稀疏
  索引(升序、唯一、前 count 位);
- **基准点**:`sq=16/T=2048`、`B=2/sq=32/T=512`、`sq=17/T=2049`、`sq=448/T=4096`
  (fork README 测量 shape;`sq=1/T=4097`、`sq=8192/T=8192` 注释中按需打开);
- **计时参数**:GBSA 5 预热/20 重复(完整调用链),tilelang 30/100;backend 由
  `DSA_BENCH_BACKEND` 控制(默认 msprof_detail,`wall` 为端到端口径),两侧一致;
- **交叉验证**:双侧输出均对 FP32 golden 校验(大 shape 采样 16 行,atol=rtol=1e-2),
  同时验证适配逻辑正确性;
- **多轮验收**:`DSA_GBSA_ROUNDS=3` 多轮 A/B 交替测量取中位数并输出范围;
  `DSA_GBSA_ASSERT_FASTER=1` 断言 ratio > 1(tilelang 必须更快),用于正式验收;
- **BNSD 变体**(`test_dsa_gbsa_baseline_bnsd.py`):保留"零拷贝"原方案——DSA 的
  Q/K/V 即 GBSA 的 BNSD 布局,原张量直传(无 TND 布局转换开销),供支持 BNSD
  qInputLayout 的新版 CANN 验证;仅支持 TND 的 CANN 上优雅 skip(识别 EZ1001);
  与主基准共用基准点表、mask 折叠与多轮计时逻辑;
- `DSA_GBSA_BASELINE=0` 可强制跳过全部基准用例。

## mHC 算子说明(mhc)

- kernel 来自 [yangsichan/tilelang-asc](https://github.com/yangsichan/tilelang-asc/tree/053ddb470aefcbc6972d994739983734eeb4eaf8/examples/ascend/mhc)
  (commit 053ddb4),**多文件结构**(Pre 入口 + MK/Whole-M 双实现 + Post),
  已逐字节复制到本目录;唯一改动是 `mhc_pre.py` / `mhc_pre_large.py` 的包内相对导入
  改为平铺导入(kernel 实现零改动,同步上游时整文件替换)。
- 契约:`H ∈ {4096, 5120, 7168}`,N 取值 1..8192(serving 范围);
  Pre 按 N 自动在 MK(`N ≤ 2304` 等)与 Whole-M(`N ≥ 3585` 等)间分发,
  中间区域按 MK tile 完整性分发;容量默认 **28 AIC / 56 AIV**(与测试卡一致)。
- 精度规格(fork 开发口径):`layer_input`(BF16)atol=0.03125/rtol=1e-3;
  FP32 输出(pre/post/comb)atol=5e-5/rtol=1e-3;Post 输出(BF16)atol=0.03125/rtol=1e-3。
- 性能:msprof_detail,30 预热/500 测量(fork bench 口径),计时含每次调用的
  新鲜输出分配(Pre 还含 MK workspace 分配);`MHC_BENCH_BACKEND` 可换口径。
- Pre 首次调用会 JIT 编译一个 C++ 分配扩展(需 Ninja 与 C++ 编译器,上游要求一致)。

### 用例分布(mhc)

| 分组 | case |
|---|---|
| CPU 路由(无需 NPU) | mk/large 分发边界(2304/2305/2400/2401 等 10 组)、非默认核数 6 组、非法几何 6 组 |
| Pre 正确性 | `pre_h4096_n16`(冒烟)、`pre_h4096_n1_zero`(零输入 RMS)、`pre_h5120_n33`(残块尾)、`pre_h7168_n129`(系数批次)、`pre_h4096_n2305`(large 空 AIV 半区)、`pre_h5120_n2400`(m240 完整)、`pre_h7168_n2401`、`pre_h4096_n3137_flat`([N,4] 形态)、`pre_h5120_n3584`(m256 完整)、`pre_h7168_n3585`(自然边界)、`pre_h4096_n8192`(perf) |
| Post 正确性 | 单 token、持久循环尾、双隐藏 tile、批处理、小核数(c4)、`post_h4096_b4096`(perf) |
| 专项回归 | bind 换流执行 + 原地参数更新 + 新鲜输出、缓存接受新输入对象、非法输入拒绝(Pre/Post 各 2 组)、**Pre/Post 同流集成** |

## 用例分布(gqa)

| 分组 | case |
|---|---|
| 冒烟/小 shape | `s1-128_g-1_s2-128`、`s1-128_g-2_s2-256`、`s1-256_g-2_s2-512` |
| 中 shape | `s1-1024_g-8_s2-1024`、`s1-512_g-4_s2-1024`(非方阵) |
| 28 核专项(num_blocks=28) | `s1-128_g-28_s2-1024`(1 tile/核)、`s1-896_g-32_s2-2048`(8 tiles/核)、`s1-8192_g-28_s2-8192`、`s1-7168_g-32_s2-8192`、`s1-7168_g-32_s2-7168`(方形,均 64 tiles/核) |
| 上游回归参考(num_blocks=32) | `s1-8192_g-32_s2-8192` |
| FIA 基准(gqa_fia_) | `s1-7168_g-32_s2-7168_nb28`(上游默认)、`s1-8192_g-28_s2-8192_nb28`、`s1-7168_g-32_s2-8192_nb28`(非方阵)、`s1-8192_g-32_s2-8192_nb32`、`s1-896_g-32_s2-2048_nb28`、`s1-1024_g-8_s2-1024`(自动核数) |

## Lightning Indexer 算子说明(lightning_indexer)

- kernel 逐字复制自 [tilelang-asc PR #33](https://github.com/yangsichan/tilelang-asc/pull/33)
  (`prefill.py`/`prefill_scale_fp8.py`/`decode.py`/`selection.py` + 入口封装,
  原 `__init__.py` 改名 `indexer_api.py`)。
- 契约:H=32, D=128, topk=512;quant_mode 1/2/3 (FP32/FP8/混合);
  ratio ∈ {1,2};prefill sq×sk、decode sq=1。
- 精度判据:membership-based Top-K 验证(不依赖输出顺序,PR README 明确
  "不保证 score/index 顺序"):vis≤width 精确集合匹配;vis>width 用 BF16 截断
  + FP8 Cube 舍入容差(BF16 级 ~0.8%)区间重叠判定。
- 已修复的 kernel 问题(2026-12-15 同步上游):decode `use_par2` 分片 Top-K 的 radix
  直方图会读到 `shard_len(=keys/8)` 之后按 256 对齐的边界,旧版行尾 UB 未初始化——
  shard_len 非 256 倍数的 sk(4608→576/5120→640/7168→896/9728→1216/25600→3200)
  返回越界索引且缺槽(508≠512);2 的幂 sk 的 shard 恰为 256 倍数所以正常,
  sk<4096 不走分片也正常(此前"与 AIC 核数相关"的推测不成立)。上游以"行尾补零"
  修复,本地 `decode.py` 已同步,非幂 sk 用例保留作回归守卫。
- 对标:`test_lightning_indexer_baseline.py` 用 `native_acl.py`
  (ctypes 直绑 `aclnnQuantLightningIndexerV2`,复制自 dangyw18/Private-ascend)
  双跑;8 条用例对齐 PR Report 对标表。

## Compressor fwd 算子说明(compressor_fwd)

- kernel/API/参考逐字复制自 [tilelang-asc PR #35](https://github.com/yangsichan/tilelang-asc/pull/35)
  `examples/ascend/compressor/`(fwd 套件),仅包内导入平铺 + 文件名加 `cf_` 前缀
  (防跨目录 `kernel`/`reference` 模块阴影)。
- 契约:H ∈ {4096, 7168};(D,r,c) ∈ {(512,128,1),(512,4,2),(128,4,2),(512,2,2),
  (128,2,2)}(C4A/C4Li/C128A + r2 扩展);N ≤ min(T,4096),T ≤ 131072;
  五输出 compressed/out_cu_seqlens/kv_state_out/score_state_out/processed_lens_out。
- 精度判据(PR compare_outputs 口径):FP32 输出逐元素 `|a-e| ≤ 1e-3+1e-3|e|`;
  int 元数据精确;**未写入 state slot 逐位不变**;CPU golden = 冻结 DeepSeek
  Compressor 类(AST 截到 FP32 池化边界,SHA256 校验)。
- 用例:17 精度(ragged/空序列/2^53 巨历史/M=0/decode 完成窗/r2/Pro,含 2 个
  T2048 大 golden,默认全部运行) + 链式续算一致性 + 主机侧契约拒绝 + 输入只读
  逐位校验;12 perf 点全部对齐 PR performance.csv。
- 首次运行按 (H,D,r,c,N) 组合编译 prepare+short+long 三个 kernel,全量约 15~25
  分钟编译属正常;`-k "not perf"` 可先跑精度。

## Compressor bwd 算子说明(compressor_bwd)

- kernel/API/参考逐字复制自 [tilelang-asc PR #39](https://github.com/yangsichan/tilelang-asc/pull/39)
  `examples/ascend/compressor/`(bwd 套件),仅包内导入平铺 + `cb_` 前缀防冲突。
- 契约:dense [B,S,H] 或 packed [T,H] + cu_seqlens;BF16/FP16 输入,
  d_cmp FP32 或同 dtype;softmax/kv [M, c·r, D] FP32;输出 d_x/d_wkv/d_wgate
  (同 dtype)+ d_ape FP32;r ∈ [2,128],c ∈ {1,2},D ∈ {128,512},cD % 256 == 0;
  M=0 时四路全零。
- 精度判据(上游 ops-transformer 对标口径):每路输出 ≥99.5% 元素通过 dtype 级
  isclose(BF16 rtol=0.0078125/atol=1e-4,FP16 0.02/0.02,FP32 0.005/2.5e-5),
  失败元素归一化相对误差 <10,非有限不匹配=0;窗格外 d_x 精确零;重放逐位一致。
  参考 = FP32 backward_math + BF16 舍入对齐版 backward_rounded。
- 用例:21 精度(Flash/Pro × C4A/C4Li/C128A × dense/packed/ragged/compact/
  seqused/start_pos/r2/r3/M=0/非 256 倍数 H) + FP32 d_cmp 精度保留 + 非法契约
  拒绝 + CPU autograd 自检;10 perf 点(含 T=32768/T=131072 两个大点)与 5 个大 T
  精度用例**默认全部运行**, 无 LARGE 环境变量门控(baseline 同样包含全部 10 点)。

## M3 Sparse GQA 算子说明(m3_sparse_gqa)

- kernel/运行时/参考逐字复制自 [tilelang-asc PR #37](https://github.com/yangsichan/tilelang-asc/pull/37)
  `examples/ascend/m3_sparse_gqa/`,仅包内导入平铺 + `m3_` 前缀防跨目录模块冲突。
- 契约(num_heads_q=32 / kv=2 / D=128 / page=128 静态):batch [1,64]、
  total_q [1,64k]、pages [1,4096]、columns [1,1024] 动态无整除约束;
  topk ∈ {16,64};dtype ∈ {BF16,FP16,FP8_E4M3FN};kv_layout ∈ {NHD,HND};
  causal visible=clamp(prefix+q_offset+1,0,seq_len),无效槽 -1,重复选页 +log(mult)。
- 调度:auto 分桶——columns≤32 融合单 kernel(tile-q8, M=128);columns>32
  紧凑调度(tile-q4 + qgroup_schedule,LUT≤64/线性>64);动态 shape kernel cache
  按 (mode,compact,dtype,topk,strides,cores,scale) 复用。
- 精度判据(上游 testing.check_output,vs CPU FP32 参考):BF16 atol=4e-3/rtol=2e-2,
  FP16 2e-3/1.5e-2,FP8 0.0625/0.20;边界采样行(页对齐/首尾/中点)+ 全量行(小 case)+
  输出全有限 + 输入只读逐位校验。
- 用例:18 精度(dtype×layout 6 + ragged 边界 3 + 紧凑调度 2 + topK 3 + batch64/
  空请求/非对齐/长单请求/fp16-HND) + q4/q8 双调度一致 + 动态 cache miss→hit +
  FP8 双路径一致;16 perf 点(上游 14 spec 全镜像 + total_q/pages/batch 上界 2 个,
  **默认全部运行**, 不再受环境变量控制)。
- 对标:AscendC `minimax_sparse_attention_split_kv`(experimental,需
  torch_ops_extension 编译安装)。场景由 opst golden `make_case` 统一生成
  (select_idx_decode 即 tilelang idx 格式,block_table/k2q CSR/seq/prefix 一份数据
  两侧消费),native O vs tilelang O 用 isclose(3e-2) 满足率 ≥99.5% 门;
  `M3GQA_OPS_INNER_PRECISE` 切 native 精度档;baseline 4k/8k 大场景默认运行,
  无 LARGE 环境变量门控。

## Lightning Indexer bwd 算子说明(lightning_indexer_bwd)

- kernel/参考/入口逐字复制自 [tilelang-asc PR #38](https://github.com/yangsichan/tilelang-asc/pull/38)
  `examples/ascend/lightning_indexer/`(bwd 套件, 与 fwd 的 PR#33 同目录不同文件),
  仅相对导入平铺 + `lib_` 前缀防冲突。
- 契约:H=32, D=128, K=512 静态;q/k/dq/dk BF16,w/dw/dI/dk_workspace FP32,
  indices INT32(行内唯一有效 ∈[0,S_k), 无效 <0/>=S_k 掩蔽);B∈[1,128]、
  S_q∈[1,64k]、S_k∈[1,1M]、scale 任意有限 FP32 运行期动态;num_cores∈{28,32,36}
  按 SKU 一次编译零重编译;BK 固定 128(NUM_K_TILES=4)。
- 精度判据(上游 SPEC_THRESHOLDS, vs FP32 参考):dq/dk cos≥0.9995 且
  rel_L2≤1e-2,dw cos≥0.9998/rel_L2≤5e-3;NaN/Inf 即失败;输出 NaN 哨兵预填
  (漏写可检出);无效槽 dI=NaN 必须隔离;全负 ReLU 严格全零;输入只读逐位校验。
- 用例:11 表驱动精度(4 种 Top-K 分布 × B/S_q/S_k/scale 组合, 含 B=128、S_k=1
  上下界) + 4 专项(defensive 欠满网格/NaN 隔离/OOB 哨兵、sink 热点+全负全零、
  accumulate_dk 跨层累加+原地缓冲更新、单编译动态复用+aux 路径一致) +
  CPU gradcheck/双参考等价 + 索引生成器不变量;8 perf 点(run.py 基准 shape
  B1-Q32k-K16k 在内, 64k/1M/batch128 上界)与大 shape 精度用例(causal-8k)**默认
  全部运行**, baseline 同样包含全部 7 个非排除点;无 LARGE 环境变量门控;离线
  CCE 审计(`LIBWD_COMPILE_AUDIT=1`, 需 bisheng)。
- 对标:`sparse_lightning_indexer_kl_loss_grad`(官方 torchapi 文档适配)——KL 融合
  反向,不接收外部 dI(`dI=y·Σp−p` 由 `attn_softmax_l1_norm` 推导),必配
  `*_metadata` 预生成分核表;baseline 以 p=valid 均匀分布反推同一 dI 喂 tilelang,
  实现 dq/dk/dw 数值级对齐(3e-2/99.5%,双 scale 尝试)+ softmax_out 核对,
  metadata 不计入计时。实测 4k/8k 全通过;**16k-causal 场景 native 主算子设备端
  崩溃(507015)且粘性毒化进程流,该点已移出对标表**(shape 仍在主测试 perf,
  tilelang 数字正常;建议 `pytest -n 5` 进程隔离跑对标)。

## M-GroupGemm 算子说明(mgroupgemm)

- 来源 [tile-ai/tilelang main](https://github.com/tile-ai/tilelang/tree/main/examples/ascend/deepgemm)
  (commit d6ae2bc),整包逐字复制为 `deepgemm/` 子包——上游自带相对导入,无需平铺;
  Cython 启发式模块 `tilelang_deepgemm_heuristics` 随 tilelang-asc 原生库分发,
  缺失时用 `mgroupgemm/build_heuristics.py` 本地 cythonize 构建。
- **2026-12-16 同步 [tilelang-asc PR #48](https://github.com/yangsichan/tilelang-asc/pull/48)**
  (FP8 m-grouped 优化,api/config/compute/epilogue/fp8_gemm + 新增 kernels/grouped_sf.py):
  (1) 联合 SF 打包 kernel `build_grouped_sf`(单 AIV grid 同时打包 SFA+SFB,按 psum 边界
  清零 A padding 行,UE8M0 设备断言);(2) `use_grouped_fp8_schedule` fast-path
  (仅 `num_cores==28`、N=4096/K=1536、FP8→BF16 identity、无累加的 950PR 对齐输入):
  block 256×256×256、direct_store 直写 BF16、`adaptive_n` 尾波双核分裂
  (full_waves<5 且 tail≤14 时相邻两核各算半个 `MAD_N`);(3) `_prepare_scales`
  快速路径直接产出 (pairs,m)/(g,pairs,n) int16 布局;(4) FP8 kernel 的 SF chunk
  循环显式化 + l1_sf 注解由 write_counter 改普通版本化(影响所有 fp8 gemm 通用路径)。
  回归验证:本仓库现有 fp8 精度用例(非 28 核/非 4096×1536/非 fp32 scale 自动回退
  generic 启发式路径;28 核 4096×1536 fp32 单位/2 幂 scale 走 fast-path)。
- PR#48 测试点整合(原 GitCode PR #1 的 `test_fp8_schedule.py` 并入主测试):
  ① `test_fp8_dynamic_m_and_groups_reuse_kernels`:12 种 M/G 布局(含空组前置/
  432 行分裂/满波边界/2 轮 scale tile)断言 `build_fp8_gemm` 与 `build_grouped_sf`
  均只编译一次、返回同一 kernel 对象;② `test_fp8_grouped_sf_trailing_padding`:
  直接校验 packed int16 行(0x7F7F/末组后整段 padding/NaN padding 行);
  ③ `test_fp8_fastpath_exact_oracle[4]`:fp8-m1024/m8k/m32k-g8 与 fp8-scale-reuse
  (K=8704 走 generic)的 exact oracle(rtol=atol=0)、原地改 ends 的 split↔wide 切换、
  非均匀 2^k scale、NaN padding scale。性能门不另设——3 个 fp8 点已在
  `test_mgroupgemm_baseline.py`(`PERF_ASSERT_FASTER=1` 即要求 tilelang 中位优于 native)。
- 被测入口:`m_grouped_bf16_gemm_nt_contiguous` / `m_grouped_fp8_gemm_nt_contiguous`
  (compiled_dims="nk", N=4096/K=1536 编译静态;G<128、M_alloc<1M 且 %256==0 动态;
  psum layout 必开;分组边界 start_g=align(end_{g-1}) 由调用者保证)。
- 精度判据:沿用上游"小整数精确"口径——输入取 [-2,2] 整数使 BF16/FP8 与 FP32
  累加完全精确,有效行区间 [start_g,end_g) 与 CPU 参考 **rtol=atol=0** 逐位一致;
  输出 NaN 哨兵抓漏写;padding 输入行置零。
- 用例:9 bf16(上游 parity、G=1 单组、组边界恰对齐、空组 M_g=0、混合间隙、
  G=127 上界、N4096K1536 工作尺寸均匀/不均匀)+ FP32 输出 + 3 fp8(单位 scale、
  间隙组、工作尺寸)+ UE8M0 非单位 2 幂 scale + int16 打包 scale 直通 +
  契约拒绝(psum=False / M 非 256 倍数 / layout 非 int32);
  6 perf 点(bf16/fp8 × m8k/m32k g8、fp8 m1024 g1、m64k g64)**默认全部运行**,
  无 LARGE 环境变量门控, baseline 同样包含全部 6 点(含 m64k 大点)。
- 对标:需求单写的 "ops-transformer compressor grad" 与本算子语义无关(疑笔误),
  baseline 按分组 matmul 家族(m_grouped_matmul/mc2 等)探测,dump 全部候选
  schema;确认目标后用 `MGEMM_OPS_OP=` 指定或回传 schema 我来适配。

## 混合部署验证说明(mixed_triton_tilelang)

验证 **triton-ascend 算子**与 **tilelang 算子**在同进程/跨进程部署形态下的共存性
(功能正确性,不含性能对比):

- **triton 侧**:matmul kernel 复制自 triton-ascend 官方教程
  `third_party/ascend/tutorials/03-matrix-multiplication.py`(fp16 输入/fp32 累加,
  含 `extension.parallel` 双 vector core 写出与 autotune),判据 `atol = rtol = 1e-3`;
- **tilelang 侧**:复用 `gqa/test_gqa.py` 的 GQA kernel(小 shape `S1=128, G=2, S2=256`,
  进程内共享编译缓存),判据与 GQA 规格一致(`atol = rtol = 1.6e-2`);
- **场景矩阵**:

| 场景 | 用例 | 验证点 |
|---|---|---|
| 同进程·导入 | `test_same_process_import_order` | 双框架双向导入顺序(子进程) |
| 同进程·先后 | `test_same_process_tilelang_then_triton` / `test_same_process_triton_then_tilelang` | 先后执行双向顺序,双方结果正确 |
| 同进程·交替 | `test_same_process_interleaved` | 多轮 GQA↔matmul 交替,无状态串扰 |
| 跨进程·顺序 | `test_cross_process_sequential` | 两个 worker 进程先后运行(双向) |
| 跨进程·并发 | `test_cross_process_concurrent` | 两个 worker 同卡并行,资源不冲突 |

- **worker 约定**:独立可执行(`python mixed_triton_tilelang/worker_*.py`),
  成功输出 `WORKER_PASS` 且退出码 0,失败输出 `WORKER_FAIL` 且退出码 1;
- **超时控制**:环境变量 `MIXED_WORKER_TIMEOUT`(秒,默认 900),编译较慢时调大;
- 需替换为实际 triton 算子时,改 `triton_matmul.py` 并保持
  `run_triton_matmul_check` 接口不变,上层用例无需改动。
