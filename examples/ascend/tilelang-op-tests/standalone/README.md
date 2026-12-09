# standalone —— 独立单算子测试

存放**独立运行**的单算子测试脚本, 与回归套件 (`gqa/` `mha/` `dsa/` `mhc/`
`mixed_triton_tilelang/`) 相互隔离:

- 根 `conftest.py` 声明 `collect_ignore = ["standalone"]`,
  `tools/generate_testcases.py` 的全量收集不含本目录, `testcases.txt`
  回归清单与 `tools/run_tests.sh` 全量回归均不涉及;
- 需要执行时**显式指定文件路径** (pytest 对命令行显式传入的文件始终收集,
  不受目录扫描忽略影响)。

## gemm/test_gemm_general.py

`T.gemm` (TileLang Ascend 语言层) 泛化测试, 43 条用例:
L1(NT) / L0(NN/NT/TN/TT) × fp16/bf16/fp32/int8/fp8e4m3fn ×
对齐/非对齐形状 × 输出类型 × `clear_accum` 累加 × GM 张量 2D~4D
(批维由 kernel 显式 `T.serial` 循环, 单次 `T.gemm` 恒为 2D region);
参考实现为 CPU float64 (`op(A) @ op(B)` 按批维逐批计算, 按输出类型舍入)。

```bash
# Ascend 服务器 (tilelang + torch_npu + CANN 环境就绪)
python -m pytest standalone/gemm/test_gemm_general.py -v
```

也可整文件拷贝到 tilelang 仓库 `testcases/functional/` 下按原路径运行。

## simd/test_simd_vld_general.py

`T.simd.vld` (TileLang Ascend SIMD 向量加载) 泛化测试, 32 条用例:
18 种 dist (NORM/BRC/US/DS/UNPK/UNPK4/BLK/E2B 全支持集) × 匹配位宽 dtype,
外加 NORM 模式下规格列出的全部源类型; 判定为 vld 装入寄存器后 vsts
NORM_B32 整寄存器 256 B dump, 与 CPU 参考字节布局逐字节比较。

```bash
python -m pytest standalone/simd/test_simd_vld_general.py -v
```

注意: `pset` 谓词宽度与寄存器元素位宽匹配 (官方测试口径);
`bool` / 64 位 dtype 用例在 tilelang 源码层面无先例 (见文件头
"风险用例"), 失败时优先怀疑这两类再排查 kernel。

## simd/test_simd_pset_general.py

`T.simd.pset` (谓词寄存器生成) 泛化测试, 45 条用例 (elem_width 8/16/32 ×
全部 15 种 dist 完整交叉)。观测方式: 带掩码的 `vsts` 只写选中 lane,
dst 预置 0, 输出非零 lane = 掩码选中 lane, 与 CPU 参考逐字节比较。

```bash
python -m pytest standalone/simd/test_simd_pset_general.py -v
```

注意: `elem_width=32` 用 int32 承载数据 (pset 只关心位宽, 字节语义一致)——
torch_npu 落到 aclnn 的算子 (zeros 等) 不支持 DT_UINT32 (EZ1001)。

## simd/test_simd_vld2_general.py

`T.simd.vld2` (双寄存器去交织加载) 泛化测试, 14 条用例:
DINTLV_B8/B16/B32 × 支持表①全部 11 种源数型。观测方式: even/odd 两个
寄存器分别 vsts dump 到 UB 前后半区, 与 CPU 参考
`cat(src[::2], src[1::2])` 逐字节比较。

```bash
python -m pytest standalone/simd/test_simd_vld2_general.py -v
```

注意: 输出侧 32 位粒度由 int32 承载 (vsts 按寄存器元素类型整寄存器写出,
字节语义一致) —— torch_npu 落到 aclnn 的算子 (zeros 等) 不支持
DT_UINT32 (EZ1001); 源侧 uint32 只经 view + 搬运, 不过 aclnn。

## simd/test_simd_vsstb_general.py

`T.simd.vsstb` (32B 块跨步存储) 泛化测试, 14 条用例:
block_stride 0~3 × repeat_stride 0~2 × 8/16/32 位 × 掩码 (PAT_ALL / 窄掩码
PAT_VL1)。dst 预置哨兵, 与 CPU 参考按块语义布局逐字节比较。stride 编码与
官方用例一致 (`(block_stride << 16) | repeat_stride`)。

```bash
python -m pytest standalone/simd/test_simd_vsstb_general.py -v
```

注意: 32 位粒度由 int32 承载 (vsstb 按源寄存器元素类型整块写出, 字节语义
一致) —— torch_npu 落到 aclnn 的算子不支持 DT_UINT32 (EZ1001)。

## simd/test_simd_vsts_general.py

`T.simd.vsts` (寄存器存储, 分布/掩码) 泛化测试, 15 条用例:
11 种 dist 全部覆盖 (NORM_B8/16/32、ONEPT_B8/16/32、PK_B16/B32、PK4_B32)
× PAT_ALL / PAT_VL1 掩码。dst 预置哨兵, 与 CPU 参考按 dist 布局逐字节比较。
dist 分发已对照源码 kVstFn 表 (NORM→vsts_norm, ONEPT→vsts_1st, PK→
vsts_pack_b16/b32, PK4→vsts_pack_quarter)。

```bash
python -m pytest standalone/simd/test_simd_vsts_general.py -v
```

注意: 32 位粒度由 int32 承载 (vsts 按寄存器元素类型整块写出, 字节语义一致)
—— torch_npu 落到 aclnn 的算子不支持 DT_UINT32 (EZ1001)。

## simd/test_simd_vdup_general.py

`T.simd.vdup` (标量广播) 泛化测试, 22 条用例: ZEROING 13 条 (9 种支持表
dtype × PAT_ALL/PAT_VL1) + MERGING 9 条 (9 dtype × 全关/全开/交替掩码, 社区
官方 alloc_local+Old 预载入套路)。vdup → vsts(NORM_B<w>) dump, 与 CPU
参考逐字节比较。前端签名 (src, dtype_str, mask, mode) 已对照源码。

```bash
python -m pytest standalone/simd/test_simd_vdup_general.py -v
```

注意: 输出承载 32 位用 int32; 占位输入 A (含 uint32 用例) 用 uint8 zeros
+ view 构造, 避开 torch_npu 的 DT_UINT32/EZ1001 支持缺口。

## simd/test_simd_vdupv_general.py

`T.simd.vdupv` (向量 lane 广播) 泛化测试, 33 条用例: ZEROING 15 条
(pos × dtype × PAT_ALL/PAT_VL1) + MERGING 18 条 (2 pos × 9 dtype ×
全关/全开/交替掩码, 社区官方套路)。vld → vdupv → vsts(NORM_B<w>) dump,
与 CPU 参考逐字节比较。前端签名/IR 四参数已对照源码。

```bash
python -m pytest standalone/simd/test_simd_vdupv_general.py -v
```

注意: 输出承载 32 位用 int32; 源 uint32 用例经 uint8 view + 搬运构造,
避开 torch_npu 的 DT_UINT32/EZ1001 支持缺口。

## l0alloc/test_alloc_l0a_general.py

`T.alloc_l0a` (L0A 分配) 泛化测试, 18 条用例: IR/源码层 14 条
(11 种支持表 dtype × 对齐/非对齐/满载 shape, 断言源码含 `__ca__`)
+ 容量边界 1 条 + 官方同构 gemm kernel 的 `__ca__/__cb__/__cc__` 兜底 1 条
+ 运行正确性 1 条 (64×64×64 bf16 GEMM, L1→L0A staging, 与官方
test_tilelang_ascend_copy_oob.py 同构) + 已知缺陷直接 FAIL 1 条
(`test_defect_l0a_over_capacity_not_rejected`: 写-only 超尺寸 L0A 未被拒绝,
当前实现不报错 → 断言应报错即 FAIL, 不 xfail 豁免)。

```bash
python -m pytest standalone/l0alloc/test_alloc_l0a_general.py -v
```

注意: L0A 无 GM 回读路径 (copy_op 仅支持 L1→L0A/L0B 与 L0C→UB/GM), IR kernel
为 GM→L1→L0A 单向 staging; 容量负向用例走显式放置守卫
(`T.annotate_buffer_addresses` 放到 65536 越界 → ValueError "capacity")——本版本
上写-only 超尺寸 L0A 与 gemm sub-K 切分都不触发自动容量报错 (详见文件头)。
缺陷复现与源码定位见 `l0alloc/DEFECT_l0a_over_capacity.md`。

## l0alloc/test_alloc_l0b_general.py

`T.alloc_l0b` (L0B 分配) 泛化测试, 18 条用例: IR/源码层 14 条
(11 种支持表 dtype × 对齐/非对齐/满载 shape, 断言源码含 `__cb__`)
+ 容量边界 1 条 + 官方同构 gemm kernel 的 `__ca__/__cb__/__cc__` 兜底 1 条
+ 运行正确性 1 条 (64×64×64 bf16 GEMM, L1→L0B staging, 与官方
test_tilelang_ascend_copy_oob.py 同构) + 已知缺陷直接 FAIL 1 条
(`test_defect_l0b_over_capacity_not_rejected`: 写-only 超尺寸 L0B 未被拒绝,
当前实现不报错 → 断言应报错即 FAIL, 不 xfail 豁免)。

```bash
python -m pytest standalone/l0alloc/test_alloc_l0b_general.py -v
```

注意: L0B 无 GM 回读路径 (copy_op 仅支持 L1→L0A/L0B 与 L0C→UB/GM), IR kernel
为 GM→L1→L0B 单向 staging (草稿中的 `T.copy(l0b, B)` 回读已移除, 该路径官方
无先例); 容量负向用例走显式放置守卫 (`T.annotate_buffer_addresses` 放到 65536
越界 → ValueError "capacity")——写-only 超尺寸 L0B 与 gemm sub-K 切分都不触发
自动容量报错, 同 L0A (见文件头)。

## l0alloc/test_alloc_l0c_general.py

`T.alloc_l0c` (L0C 累加器分配) 泛化测试, 8 条用例: dtype (float32/int32) 2 条
+ layout 开关 2 条 + 满载 (256,256) fp32 = 256 KiB 1 条, 断言源码含 `__cc__`
+ 容量负向 1 条 (显式放置到 262144 越界 → ValueError "capacity")
+ 运行正确性 1 条 (K 分 4 段累加, `clear_accum=(kk==0)`, bf16 输入→fp32 累加,
与整段 matmul 比对) + 已知缺陷直接 FAIL 1 条
(`test_defect_l0c_over_capacity_not_rejected`: (320,320) fp32 L0C = 400 KiB 超载
是否被 gemm 路径自然拒绝, 当前断言应报错, 不报错即 FAIL, 不 xfail 豁免)。

```bash
python -m pytest standalone/l0alloc/test_alloc_l0c_general.py -v
```

注意: L0C→GM 回读受支持 (copy_op L0C→UB/GM); L0A/L0B 显式 staging 后
`T.gemm(a_l0, b_l0, acc)` (与 L0A/L0B 测试同款已验证路径); 满载用例同时压满
L0C/L0A/L0B, k=64 由 gemm sub-K 切分吸收——若该用例意外红优先怀疑此处而非
kernel。容量负向走显式放置守卫, 与 L0A/L0B 约定一致 (见文件头)。

**实测发现 (layout=False 限制)**: `alloc_l0c(layout=False)` 不挂 L0C 规范布局
(layout_map, allocate.py:101-105), 而 L0C→UB/GM 回读强制要求规范布局
(copy.cc:714/882 ICHECK) → `layout=False` + 回读 lower 直接 InternalError
("L0C->GM copy expects a canonical Ascend L0C layout on source acc")。官方全部
alloc_l0c 用例均用默认 layout=True。故测试对该组合仅做写-only 变体断言语言层
接受该参数; 若规格要求 layout=False 可回读, 属规格/实现缺口。

## l0alloc/test_alloc_l1_general.py

`T.alloc_l1` (L1 分配) 泛化测试, 22 条用例: dtype 14 条 (整张支持表含
uint64/int64/bool, IR 层 only) + shape 5 条 (最小 16×16 / 对齐 64×64 /
非 2 的幂 17×64 / 常见 tile 128×128 / 满载 512×512 fp16 = 512 KiB) — 断言源码
含 `__cbuf__` + 容量负向 1 条 (显式放置到 524288 越界 → ValueError "capacity")
+ 运行正确性 1 条 (64×64×64 bf16 GEMM, L1 直传 `T.gemm`, 官方
example_gemm.py:74 同款) + 已知缺陷直接 FAIL 1 条
(`test_defect_l1_over_capacity_not_rejected`: (1024,1024) fp16 L1 = 2 MiB 未被
拒绝, 断言应报错即 FAIL, 不 xfail 豁免)。

```bash
python -m pytest standalone/l0alloc/test_alloc_l1_general.py -v
```

注意 (2026-12-08 开发确认拷贝矩阵后定稿, GM→L1 为用户补漏确认): **T.copy
支持路径为 L1→L0A/B、L1→L0A/B_MX、L0C→GM、L0C→UB、UB→L1、GM→L1、
GM→UB、UB→GM——L1→UB 不支持**。
本文件消费链定型为 **GM→L1→L0A 单向 staging** (l0a/l0b 文件同款, 全 dtype
服务器全绿), L1 数据出口只有 L1→L0A/B (读出需经 gemm→L0C); 大 shape 因
L0A 64 KiB 上限按行切片。此前两条路线均出契约: L1→GM 直拷撞
`MarkScalarDcacheBypass` (向量值 store 未实现); L1→UB→GM 诱发 "outside VF
blocks cannot convert vector type uint8x8/int16x4" (**伪 codegen 缺口,
诊断已撤回**——l0a 文件 2-D 全 dtype 含 8/16-bit 全绿证明与 dtype/维度
无关)。**L1 超载缺陷已修**
(超尺寸 L1 现在会被 lower 拒绝, `test_defect_l1_over_capacity_not_rejected`
转绿转守护)。此前 20 条 #4054 失败的上游修复已合入确认 (本文件全程裸
lower 无 workaround)。L1 直传 `T.gemm` 是官方规范写法 (example_gemm.py,
runtime_gemm 实测过); uint64/int64/bool 仅 IR 层 (lower + 源码断言), 不建
NPU 张量, 避开 aclnn 的 DT_UINT32/EZ1001 支持缺口。容量负向走显式放置
守卫, 与 L0A/L0B/L0C 约定一致 (见文件头)。

## l0alloc/test_alloc_local_general.py

`T.alloc_local` (局部 buffer 分配) 测试, 6 条运行用例 (NPU 必需, 无则 skip):
SimtVF 每线程标量 `B=A*2` 4 条 (fp32 lanes4/16、fp16 lanes4、int32 lanes4, 乘用
Python int 常量避免跨型 cast) + 非整除尾部 1 条
(`simt_fp32_nondiv_510`: N=510, threads=128, lanes=4, 草稿缺 `if idx<n` 守卫会
越界读 A[510/511], 已补);
+ SimdVF 两寄存器槽位 `B=A+2` 1 条 (`simd_fp32_two_regs`:
`T.simd.alloc_local((2,), "float32")` + vld/vadds/vsts, 与 vdupv merging 同款
已验证写法——注意不可用 "float32x64" 那种 simtvf 线程级向量字符串做 SimdVF
dtype)。

```bash
python -m pytest standalone/l0alloc/test_alloc_local_general.py -v
```

判定: SimtVF `allclose(b, a*2)`; SimdVF `allclose(b, a+2)` (rtol/atol=1e-5)。
本文件 kernel 无 GM↔L1 拷贝 (simt 无 T.copy; simd 仅 GM/UB↔UB 拷贝, 已上板验证),
预计不触发 #4054 的 SIMT 布局规划器; 若 server 出现 "Target context required",
按 #4054 workaround 给 lower/compile 加 `with tvm.target.Target("ascend"):`
包装即可 (l1 文件已实测该路径)。

## l0alloc/test_alloc_shared_general.py

`T.alloc_shared` (UB 分配, `scope="shared.dyn"` → `__ubuf__`) 泛化测试,
25 条用例: dtype 14 条 (整张支持表, IR 层 only) + shape 6 条 (最小 1 /
对齐 17 / 非 2 的幂 1000 / 常见 tile 4096 / 2D 64×64 / 3D 4×8×16) — 断言源码
含 `__ubuf__` + buffer 名 + 容量满载 1 条 (63488 fp32 = 248 KiB =
`kAscendUBMemoryBytes`) + 容量负向 1 条 (显式放置到 253952 越界 → ValueError
"capacity") + 静态域报错 1 条 (`scope="shared"` → codegen LOG(FATAL) "Static
shared memory…", **error 分支连 `.kernel_source` 触发**) + 运行 1 条 (N=1024
SimtVF 向量加 `c=a+b`) + **已知缺陷直接 FAIL 1 条**
(`test_defect_ub_over_capacity_not_rejected`: 裸写 (63496,) fp32 = 248 KiB+32 B
未被拒绝, 断言应报错即 FAIL, 不 xfail 豁免)。

```bash
python -m pytest standalone/l0alloc/test_alloc_shared_general.py -v
```

注意: 两类负向机制不同——静态域 `scope="shared"` 报错在 **codegen 阶段**
(LOG(FATAL), codegen_ascend.cc:3105), error 分支必须访问 `.kernel_source` 而非
只 `lower` (否则 DID NOT RAISE); 超载负向走显式放置守卫 (`T.annotate_buffer_addresses`
放到 253952 越界 → ValueError "capacity"), 因为**本版本上裸写超尺寸 UB 不自动报错**
(实测: merge_ub_allocations 的 end/bytes 检查仅在合并/调度路径触发, 裸 kernel
不经过——L0A/L0B/L0C/L1/UB 五个 scope 全部同族, 见文件头缺陷说明)。拷贝全部
GM/UB↔UB 界限, 预计不触发 #4054; 若出现 "Target context required" 按 #4055
workaround 加 `with tvm.target.Target("ascend"):` 包装。

## l0alloc/test_alloc_ss_general.py

`T.alloc_ss` (跨核标量 SRAM, `shared.ss` → 设备码 `volatile __ssbuf__`,
3072 B 池) 泛化测试, 11 条用例: dtype 2 条 (uint32/uint64, 规格全表, IR 层) +
shape 3 条 (单槽 1 / 两槽 2 / 满载 768 uint32 = 3072 B, 前 2 条断言源码
`shared.ss`/`__ssbuf__` + 标量写读可 lower) + 负向 5 条 (int32/float32 →
`"uint32 or uint64"`、超容量 (1024,) → `"3072"`、零维度 (0,) → `"positive"`、
动态 shape → `"static shape"`) + 运行 1 条 (MixedKernel 内 AIV 写 SS flag →
AIC `T.view` uint64 打包读 → 二次 `T.gemm` 的 `clear_accum` 由 flag 驱动,
`c=a*b`, flag=0 → 2AB / flag=1 → AB, rtol/atol=2e-2)。

```bash
python -m pytest standalone/l0alloc/test_alloc_ss_general.py -v
```

要点: **负向是官方同款裸调** `T.alloc_ss(shape, dtype)`——frontend 在调用处直接
抛 ValueError (allocate.py:58/64/69), 无需包 kernel/lower; 动态 shape 用
`tvm.tirx.Var("n", "int32")` 作维度 (folder 已内置 tirx stub)。实测两条 SS 结构
铁律: ① SS 必须在 **MixedKernel** 下 (纯 `T.Kernel(1)` 在 codegen
codegen_ascend.cc:3134 "SS buffers require a MIX kernel with two AIVs" 崩), 且
消费端要落到 AIC (IR kernel 抄官方 `_publish_to_cube`: L1 cube 拷贝 + `T.view`
打包 + `Out[0]=packed[0]`); ② runtime **不能显式关 auto_schedule**
(`pass_configs={"tl.enable_auto_schedule": False}` 会让 MixedKernel frame 不展开
成 CUBE/VECTOR 块, codegen 判不出 kMix 两 AIV 同样崩——本文件初版就是这样 FAIL
的), 跨核 flag 发布顺序靠 SS 读后写数据依赖 + automatic sync, 不需要手动钉。
uint32 flag 输入走 uint8 拷贝 + `.view(torch.uint32)` 纯 view 避开 aclnn
DT_UINT32。GM→L1 拷贝在 MixedKernel 内 (官方 `_publish_to_cube` 同款, CI 通过),
预计不触发 #4054。

## l0alloc/test_alloc_var_general.py

`T.alloc_var` (单元素变量, 默认 `local.var` 域; 真实签名
`alloc_var(dtype, *args, scope="local.var", init=None)`,
tilelang/language/allocate.py:95-168) 泛化测试, 20 条用例: dtype 14 条
(整张支持表, IR 层, 统一带初值 assertion `v = <init>`) + 参数形式 3 条
(无初值 lower / 位置 init / 关键字 init) + 冲突 1 条 (`T.alloc_var(dtype,
"local.var", init=7)` → 被解读为 init 重复指定 → TypeError) + 运行 2 条
(SimtVF `B=A+1` 用 alloc_var 作每线程基线索引; SimdVF `B=A*2` 用
`alloc_var("float32x64", init=T.simd.vdup(...))` 向量寄存器变量 → vmuls)。

```bash
python -m pytest standalone/l0alloc/test_alloc_var_general.py -v
```

要点: ① 快照存在三个同名 `alloc_var`——simd.py:234 (SimdVF 向量寄存器) /
vmi.py:73 (VMI 专用 `*, size`) / 通用版 (allocate.py:103, 本文件走这个,
SimdVF 向量变量也走它); ② 冲突文案 "Initializer specified multiple times in
alloc_var."; ③ codegen 对 local.var 标量发 `T v = 0;` 再叠加 buffer_store 的
`v = <init>;`, 引用只印变量名, SimdVF 内向量 dtype 发 `vector_<T> vid;`;
④ 初值断言用**宽松正则** `\bv\s*=[^;\n]{0,80}(<init>|true)`——常量打印形式随
dtype 而异 (int32 裸 `v = 7`, 其它整型 cast, 浮点十六进制带 `/*7.000000*/`
注释, bool 可能 true), 字面 `"v = 7"` 只对 int32 成立 (初版 13 条 FAIL 实测);
⑤ runtime 用 `init=tx*lanes` 让变量真正参与 (裸第二次赋值会重绑 python 名使
变量死代码); ⑥ SimdVF 消费算子必须选 **vadd(vec,vec)**——vmuls 的第二参数是
标量 `asc_mul_scalar(vector, float)`, 把向量寄存器变量传给它在 bisheng C++
重载解析处直接 no matching function (初版实测), flashmla:586 是 vadd(vec,vec)
先例; ⑦ 无 GM↔L1, 预计不触发 #4054。

## l0alloc/test_dual_copy_general.py

`T.dual_copy` (双目标/对半搬运, `dual_copy(src, dst, *, unit_flag_ctrl=None,
l2_cache_ctrl=0)`, copy_op.py:53) 泛化测试, 13 条用例: 四路径 IR 7 条
(L0C→UB m/n 切分 [gemm 生产者 + 硬件双目标, nd2nz 骨架]、GM→UB m/n、
UB→GM m、UB→L1 m [bf16]、GM→UB 一维 (128,)→(64,)) + 负向 4 条
(frontend ValueError: 秩不一致 / 双维同时减半歧义 / L0C dtype 不一致 /
未知 l2_cache_ctrl) + 运行 2 条 (GM→UB→GM 往返 `C==A`; GEMM→L0C→
dual_copy→UB→GM 对账 GEMM 参考, rtol/atol=2e-2)。

```bash
python -m pytest standalone/l0alloc/test_dual_copy_general.py -v
```

要点: ① **dual_copy 是 mixed-kernel 操作** (copy_op.py:62-70 docstring:
必须有 Cube 侧工作, 纯 Vector kernel 借它升双 AIV 不支持)——正向 kernel 全部
`T.MixedKernel(1)` + Cube 锚 (gemm 链或 GM→L1 seed 拷贝, 官方
nd2nz/padded_nz/SS `_publish_to_cube` 同款), **勿显式关 auto_schedule**
(SS 实测关掉 frame 不展开); ② 负向全部 frontend 调用期抛, 无需 MIX 结构;
③ 草稿的 `error_no_2to1` 原用例 (48,48)→(24,48) 实为**合法 M 切分**——正确
构造是双维同时减半 (48,64)→(24,32) 触发 "Cannot infer"; ④ L0C→UB 硬件路径
要求秩 >=2、N 切分要求完整 N 是 32 的倍数、静态完整维必须为偶; ⑤ L0C dtype
检查仅 src scope 为 shared.l0c 时触发 (dav-950 fixpipe 无量化前转换);
⑥ **实测 UB→L1 软件 dual copy 曾触发 #4054** (布局推断走
InferSIMTLayout→GetVectorizeSize→Target::Current, target.cc:219; 其余路径走
MTE/DMA 不受影响)。**上游修复已合入 (2026-12-04 确认)**, 本文件全程保持
裸 lower 从未加过 workaround, path_ub_l1_m 复跑即应转绿。顺带修正:
ub_l1 消费链**不再走 L1→GM 直拷 (当前版本不支持)**, 改 L1→UB→GM 两跳;
runtime 走 lower_with_context 自带上下文不受影响。

## l0alloc/test_fill_general.py

`T.fill(buffer, value)` (标量填充, fill_op.py:11; 整块 Buffer 或
BufferRegion 切片 `buf[0:64]` / `buf[:8, :]`) 泛化测试, 21 条用例:
dtype 13 条 (规格支持表①全表含 float8_e4m3fn, 运行时逐字节回读) +
shape 4 条 (1 元素 / 非对齐 17 / 1000 / 2D 16×16) + 区域填充 2 条
(一维前半段 + 二维行切片, 哨兵 9 验证只覆盖目标段) + 填充值 1 条 (0) +
负向 1 条 (float8_e5m2 规格②「编译报错」)。

```bash
python -m pytest standalone/l0alloc/test_fill_general.py -v
```

要点: ① **write-only 输出不传参**——官方 `out = kernel()()` 零参数调用
(草稿 `compiled(c)` 传输出张量已删); ② 填充值用 `T.Cast(dt, value)`
(flashmla/官方标准写法; 草稿 `T.cast` 小写未验证), bool 填 1 (const(3, bool)
语义可疑); ③ 逐字节比对 (`view(torch.uint8)`), 填充值 3/9/1/0 在所有格式
均可精确表示, 字节相等即数值相等; ④ **float8_e4m3fn 填充值通路**——
`T.Cast` 到 fp8 数值转换不被支持 (用户定位根因: 曾致 bisheng 段错误),
改走 `T.reinterpret` (op.py:382): kernel 带 `value_u8: (1,) uint8` 输入
传 E4M3FN 编码字节 (如 3.0 -> 0x44),
`value = T.reinterpret(value_u8[0], "float8_e4m3fn")`, 调用端用 torch
fp32→fp8 cast + uint8 view 算出编码字节 (out_idx=1); `error_float8_e5m2`
负向仍走 T.Cast (规格②要求编译报错), 其异常很可能是同款段错误而非
规格设想的清洁拒绝 (如需区分请查看异常文案); ⑤ fill 前端无任何 dtype
检查 (fill_op.py 全文无校验); ⑥ 上板已排除:
uint32/uint64/bool 框架侧输出分配无 EZ1001; ⑦ torch dtype 惰性解析
(`getattr(torch, dt)`, 模块级取 torch.uint8 在本地收集环境不可用);
⑧ 仅 UB↔GM 拷贝, 预计不触发 #4054。

### 设备契约 (输入必须在 NPU 上)

ascend kernel 经 `tilelang.compile(..., target="ascend", out_idx=...)`
编译后, host stub 会把**第一个 torch.Tensor 输入**作为 allocator anchor,
其设备类型必须等于编译目标 (ascend = DLPack `kDLExtDev` = 12, 与 torch_npu
的 NPU 张量一致), 输出也在 anchor 所在设备分配。传 CPU 张量 (`kDLCPU` = 1)
会报:

```
RuntimeError: kernel: allocator anchor has the wrong device type; expected: 1, got: 12
```

脚本内已处理: 导入 torch_npu 注册 npu 设备 → CPU 固定种子生成输入 →
搬运到 NPU 喂 kernel → `torch.npu.synchronize()` → 回 CPU 与 float64
参考比较 (Ascend 不支持 fp64 matmul)。
