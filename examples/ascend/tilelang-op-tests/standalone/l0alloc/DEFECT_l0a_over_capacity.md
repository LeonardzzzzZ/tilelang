# 缺陷:写-only 超尺寸 L0A 分配不被拒绝(静默通过)

- 关联测试:`standalone/l0alloc/test_alloc_l0a_general.py`
  `test_defect_l0a_over_capacity_not_rejected`(当前直接 FAIL,修复后应转 PASS)
- 状态:**已复现,上报待定位**
- 复现环境:Python 3.14.8,tilelang + torch_npu + CANN(Ascend 服务器)

## 概述

`T.alloc_l0a` 分配一个**超过 L0A 64 KiB 物理容量**的 buffer,且该 buffer 仅被写入、
不被 `T.gemm` 消费时,`tilelang.lower(fn, target="ascend")` **成功返回、不报任何
错误**。期望行为是像同模块 `alloc_ss` 和 UB 的 merge 分配一样,在分配/编译期拒绝。

## 最小复现

```python
import tilelang
import tilelang.language as T

def _ir_kernel(shape, dtype):
    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            l1 = T.alloc_l1(shape, dtype)
            l0 = T.alloc_l0a(shape, dtype)   # (128,512) fp16 = 128 KiB
            T.copy(A, l1)
            T.copy(l1, l0)                    # 写-only,无 gemm 消费
    return kernel

fn = _ir_kernel((128, 512), "float16")       # L0A 128 KiB > 64 KiB 容量
src = tilelang.lower(fn, target="ascend")    # 实际:不抛异常
print("lower succeeded")                     # 期望:应在此报错
```

## 实际 vs 期望

| | |
|---|---|
| **实际** | `lower` 成功;生成的 kernel 会把 128 KiB 写入 64 KiB 物理 L0A,越界冲刷相邻存储池(L0B/L0C/L1) |
| **期望** | 分配或编译期拒绝,报容量超限错误(文案含 "capacity" 之类) |

## 判定边界

- 仅当 L0A 是**写-only**(不进入 `T.gemm`)时静默通过。**被 gemm 消费的超尺寸 L0A
  是设计内行为**:`gemm_mad._compute_tile_k_sub` 会把 K 切成子块适配 L0 容量,
  那是特性、不应报错。
- 显式放置守卫 `T.annotate_buffer_addresses({l0: 65536})` 会正确抛
  `ValueError: shared.l0a byte address must be below the 65536-byte capacity`
  ——证明容量常量与守护逻辑存在,只是**自动分配路径没有走到这个检查**。

## 源码定位(供开发参考)

1. **`alloc_l0a` 前端无容量检查**
   (`tilelang/ascend/language/allocate.py` 约 73 行,只 `sblock_alloc_buffer`)。
   同文件 `alloc_ss`(约 68 行)是 `elements*bytes > 3072` 时前端直接 `ValueError`
   ——同一个模块存在不一致。
2. **地址放置只查起始地址**
   (`buffer_addresses.h` 约 63 行):`ICHECK_LT(address, capacity)`。单个超大
   buffer 放在地址 0 时 `0 < 65536` 恒真,尺寸(溢出段)不被校验。
3. **对照:UB 的 merge 分配查的是整个区间**
   (`merge_ub_allocations.cc` 约 462-475 行):
   `ICHECK(begin >= 0 && begin <= capacity && bytes <= capacity - begin)`,
   即 `bytes` 也参与校验。L0A/L0B/L1/L0C 缺同等守卫。
4. **容量常量**:L0A/L0B = 64 KiB(`kAscendL0ABMemoryBytes`);auto_schedule 有
   `SetMemoryLimit("shared.l0a", GetL0AMemoryLimit(target))`,
   容量抑制机制存在,只是对"单个超尺寸 buffer"未生效。

## 影响面

- 无效程序(越界写)被编译器静默接受,直到运行时产生难观测的相邻缓冲污染;
- L0A 无 GM 回读路径,常规验证无法直接观测该越界,属于"看不见的越界"类问题。

## 建议修复方向

- 在 `alloc_l0a/alloc_l0b/alloc_l1/alloc_l0c` 分配期(或放置期)增加按 buffer 的
  **字节尺寸 ≤ 作用域容量**校验,与 `alloc_ss` 前端检查、`merge_ub_allocations`
  的区间检查对齐;
- 或复用 `annotate_buffer_addresses` 的 `address >= capacity` 判定
  (pipeline 里已有该容量常量)。