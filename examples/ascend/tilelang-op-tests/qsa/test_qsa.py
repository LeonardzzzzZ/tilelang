# -*- coding: utf-8 -*-
"""QSA (Qwen Sparse Attention) 算子 pytest 测试脚本 (kernel 独立文件, 其余自包含).

来源参考 (voidLitchi/tilelang, 分支 qsa-exp-test, examples/ascend/qsa):
    - kernel 实现:   kernel.py (本目录逐字复制, 无改动 —— 其导入均为 tilelang
                     绝对导入, 可直接平铺使用; 同步上游时整文件替换)
    - 编译入口:      compile.py (compile_qsa, 整合进本文件 §2)
    - 输入与参考:    testing.py (整合进本文件 §3)
    - 正确性用例:    test_qsa.py (整合进本文件 §5)
    - 性能口径:      run.py (msprof, 30 预热 / 20 重复, useful TFLOPS)
    仓库地址: https://github.com/voidLitchi/tilelang/tree/qsa-exp-test/examples/ascend/qsa
    2026-12-09 kernel 更新: yangsichan/tilelang-asc PR #30 commit 944bcdb
    (动态 tiles 计数 / L2 cache hints / 4-slot VALID / 无效 chunk 跳过, 接口不变)

说明
    QSA 是 Qwen3.8-Flash-Next 的固定稀疏 GQA 契约: 每 query 按 4-token 稀疏
    单元从 KV 选取 (逻辑宽度 2051, 物理宽度 2176, -1 为无效槽)。
    kernel 为持久化混合 Cube/Vector 调度 (显式 pipe 事件, 自动调度关闭)。

契约 (kernel 固定)
    调用侧逻辑视图:  Q [T, 24, 256] BF16, K/V [T_kv, 2, 256] BF16,
                     Indices [T, 2176] int32 (-1 无效), O [T, 24, 256] BF16;
    kernel 物理视图:  Q/O pad 为 [T, 2, 16, 256] (每 KV 头 12 逻辑行 + 4 零行),
                     K/V 尾部 pad 3 零行 (run_qsa 内自动完成);
    固定属性: 24 Q 头 / 2 KV 头 / 组 12 / head_dim 256 / scale 0.0625 /
              BF16 输入输出 / FP32 累加 / 3 级流水;
    aic_count ∈ (28, 32, 36), 本表默认 28 (匹配实际测试卡; 上游命令行默认 32);
    shape 边界: tokens ∈ [1, 262144], kv ∈ [4, 4194301] (int32 GM 偏移上限);
    动态模式: dynamic_shape=True 时 num_tokens / padded_kv 为符号维度,
              一次编译可多 shape 复用 (静态断言仅要求 tokens>0, kv>=4)。

运行环境
    - Ascend NPU 服务器: CANN + torch_npu + tilelang (tilelang.ascend)
    - 实际测试卡 28 个 cube 核心

运行方式
    pytest qsa/test_qsa.py -v -s               # 全部用例
    pytest qsa/test_qsa.py -v -k "not perf"    # 跳过性能用例
    pytest qsa/test_qsa.py -v -k "t4096"       # 按 shape 过滤

精度规格 (上游口径)
    逐元素 rtol = atol = 1e-2, 对比 CPU FP32 稀疏 GQA 参考;
    双 tile 交接回归用全零输入做精确比对 (rtol = atol = 0)。

环境变量
    QSA_BENCH_BACKEND    性能计时 backend, 默认 msprof (上游 run.py 口径)

shape 泛化用例表 (QSA_CASES) 支持两种形式:
    a) tokens/kv 单一打包视图 (契约下界/上游回归 + aic 覆盖);
    b) requests 多请求 varlen 打包 (泛化规格: s_b ∈ [24K,1M], B ∈ [1,128],
       T ∈ [1,32K], S_kv ∈ [24K,4,194,301], 非 4 对齐起点, 动态编译复用);
    性能用例标记 perf=True 的代表 shape 同时覆盖 decode/prefill/批量/混合。
"""

import os
import statistics
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import pytest

try:
    import torch
    import tilelang
    from tilelang.profiler import do_bench
    from kernel import (
        HEAD_DIM,
        LOGICAL_TOP_K,
        NUM_HEADS,
        NUM_KV_HEADS,
        PAD_M,
        PHYSICAL_TOP_K,
        SUPPORTED_AIC_COUNTS,
        qsa_fwd,
    )
except ImportError as exc:  # pragma: no cover - 仅在依赖缺失的环境触发
    pytest.skip(f"缺少运行依赖 (tilelang / torch): {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. 常量与编译入口 (compile.py 整合; aic 默认 28 匹配测试卡)
# ---------------------------------------------------------------------------

TOKENS_MAX = 262144     # kernel int32 GM 偏移上限 (README)
KV_MAX = 4194301        # 同上 (padded_kv * 512 <= 2^31)
DEFAULT_AIC = 28        # 实际测试卡 28 cube 核 (上游命令行默认 32, 均受支持)
PERF_WARMUP = 30        # 上游 run.py 口径
PERF_REPEAT = 20

# 泛化规格边界 (多请求 varlen 打包契约)
REQ_BATCH_MAX = 128          # Batch B ∈ [1, 128]
REQ_SB_MIN = 24576           # 单请求 KV 长度 s_b ∈ [24K, 1M] (24576 ~ 1,048,576)
REQ_SB_MAX = 1048576
REQ_T_MAX = 32768            # Query 总行数 T ∈ [1, 32K] (规格上限; kernel 寻址上限 262144)


def compile_qsa(num_tokens, kv_length, *, dynamic_shape=False, aic_count=DEFAULT_AIC):
    """编译一个静态或动态 QSA kernel (固定 Qwen 契约, 自动调度关闭)."""
    assert aic_count in SUPPORTED_AIC_COUNTS, "aic_count must be 28, 32, or 36"
    program = qsa_fwd(num_tokens, kv_length, aic_count=aic_count, dynamic_shape=dynamic_shape)
    return tilelang.compile(
        program,
        target="ascend",
        out_idx=-1,
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        },
    )


# ---------------------------------------------------------------------------
# 2. 输入生成与参考实现 (testing.py 整合)
# ---------------------------------------------------------------------------

def gen_indices(total_q, total_kv, seed=0):
    """按 4-token 整块生成物理槽位索引 (上游 testing.gen_indices)."""
    assert total_q > 0 and total_kv >= 4
    torch.manual_seed(seed)
    num_blocks = total_kv // 4
    indices = torch.full((total_q, PHYSICAL_TOP_K), -1, dtype=torch.int32)
    counts = torch.full((total_q,), LOGICAL_TOP_K, dtype=torch.int64)
    offsets = torch.arange(4, dtype=torch.int64)
    for row in range(total_q):
        n_blocks = min(int(counts[row]) // 4, num_blocks)
        blocks, _ = torch.randperm(num_blocks)[:n_blocks].sort()
        ids = blocks.unsqueeze(1) * 4 + offsets.unsqueeze(0)
        indices[row, : n_blocks * 4] = ids.reshape(-1).to(torch.int32)
    return indices


def gen_request_indices(requests, seed=0):
    """按多请求 varlen 契约生成物理槽位索引 (上游 compare_gbsa.selections 复刻).

    泛化规格 (Qwen 打包契约):
        - 每个请求 ``(q_b, s_b)`` 满足 1 <= q_b <= s_b, s_b 为本请求独立 KV 段长;
        - 请求按序压入打包 KV (段起点 start 累加, 允许非 4 对齐);
        - 请求内第 i 行 (0..q_b-1) 的因果可见行数 visible = s_b - q_b + 1 + i
          (只见本请求 KV 段内前 visible 行); 每行最多选 min(逻辑块数, visible//4)
          个升序 4-token 整块 (绝对 GM 位置 = start + 4*块号 + 偏移), 末尾不足 4
          的 tail 行作为残块紧跟其后 (保证每行覆盖至其 causal 边界)。
    """
    import random

    rng = random.Random(seed)
    total_q = sum(q for q, _ in requests)
    slots = torch.full((total_q, PHYSICAL_TOP_K), -1, dtype=torch.int32)
    lane = torch.arange(4, dtype=torch.int32)
    row = start = 0
    for q_b, s_b in requests:
        for visible in range(s_b - q_b + 1, s_b + 1):
            n, tail = divmod(visible, 4)
            count = min(LOGICAL_TOP_K // 4, n)
            selected = sorted(rng.sample(range(n), count))
            blocks = torch.tensor(selected, dtype=torch.int32)
            slots[row, : 4 * count] = (start + 4 * blocks[:, None] + lane).flatten()
            slots[row, 4 * count : 4 * count + tail] = start + 4 * n + lane[:tail]
            row += 1
        start += s_b
    return slots


def split_indices(indices):
    """返回安全 GM 索引与有效槽位 mask (上游 testing.split_indices)."""
    valid = (indices >= 0).to(torch.int32).contiguous()
    safe = indices.clamp_min(0).to(torch.int32).contiguous()
    return safe, valid


def pad_q_heads(q):
    """Q 重排到 KV 组并把每组 12 行补零到 16 行 (上游 testing.pad_q_heads)."""
    assert tuple(q.shape[1:]) == (NUM_HEADS, HEAD_DIM)
    grouped = q.reshape(q.shape[0], NUM_KV_HEADS, NUM_HEADS // NUM_KV_HEADS, HEAD_DIM)
    padding = grouped.new_zeros(q.shape[0], NUM_KV_HEADS, PAD_M - NUM_HEADS // NUM_KV_HEADS, HEAD_DIM)
    return torch.cat((grouped, padding), dim=2).contiguous()


def ref_sparse_gqa(q, k, v, indices):
    """CPU FP32 稀疏 GQA 参考实现 (上游 testing.ref_sparse_gqa, 逐行循环)."""
    assert tuple(q.shape[1:]) == (NUM_HEADS, HEAD_DIM)
    assert tuple(k.shape[1:]) == (NUM_KV_HEADS, HEAD_DIM)
    assert tuple(v.shape) == tuple(k.shape)
    assert indices.shape == (q.shape[0], PHYSICAL_TOP_K)
    group = NUM_HEADS // NUM_KV_HEADS
    qf = q.float().view(q.shape[0], NUM_KV_HEADS, group, HEAD_DIM)
    out = torch.zeros_like(qf, dtype=torch.float32)
    for row in range(q.shape[0]):
        ids = indices[row][indices[row] >= 0].long()
        if ids.numel() == 0:
            continue
        scores = torch.einsum("hgd,nhd->hgn", qf[row], k[ids].float()) * (HEAD_DIM**-0.5)
        probs = scores.softmax(dim=-1)
        out[row] = torch.einsum("hgn,nhd->hgd", probs, v[ids].float())
    return out.reshape(q.shape[0], NUM_HEADS, HEAD_DIM)


def make_inputs(total_q, total_kv, seed=0):
    """生成随机输入 (上游 testing.make_inputs)."""
    torch.manual_seed(seed)
    q = torch.randn(total_q, NUM_HEADS, HEAD_DIM, device="npu", dtype=torch.bfloat16)
    k = torch.randn(total_kv, NUM_KV_HEADS, HEAD_DIM, device="npu", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    indices = gen_indices(total_q, total_kv, seed=seed).to("npu")
    return q, k, v, indices


def make_request_inputs(requests, seed=0):
    """按多请求契约生成打包输入 (上游 compare_gbsa.run_case 复刻).

    返回打包 Q [T,24,256] / K,V [S_kv,2,256] / 槽位索引 [T,2176]
    (T = Σ q_b, S_kv = Σ s_b; indices 由 gen_request_indices 生成)。
    """
    total_q = sum(q for q, _ in requests)
    total_kv = sum(kv for _, kv in requests)
    torch.manual_seed(seed)
    q = torch.randn(total_q, NUM_HEADS, HEAD_DIM, device="npu", dtype=torch.bfloat16)
    k = torch.randn(total_kv, NUM_KV_HEADS, HEAD_DIM, device="npu", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    indices = gen_request_indices(requests, seed=seed).to("npu")
    return q, k, v, indices


def fill_contract_corners(indices, kv_length):
    """覆盖空选、短前缀与残块尾 (上游 testing.fill_contract_corners)."""
    assert indices.shape[1] == PHYSICAL_TOP_K
    assert kv_length >= 4
    if indices.shape[0] > 0:
        indices[0] = -1
    if indices.shape[0] > 1:
        indices[1, :8] = -1
    if indices.shape[0] > 2:
        indices[2, -4:] = torch.tensor(
            [kv_length - 3, kv_length - 2, kv_length - 1, -1],
            dtype=torch.int32,
            device=indices.device,
        )


def run_qsa(kernel, q, k, v, indices):
    """调用 kernel 并返回去 pad 的 [T, 24, 256] 结果 (上游 testing.run_qsa)."""
    import torch.nn.functional as F

    safe, valid = split_indices(indices)
    q_padded = pad_q_heads(q)
    k_padded = F.pad(k, (0, 0, 0, 0, 0, 3)).contiguous()
    v_padded = F.pad(v, (0, 0, 0, 0, 0, 3)).contiguous()
    output = kernel(q_padded, k_padded, v_padded, safe, valid)
    return output[:, :, : NUM_HEADS // NUM_KV_HEADS, :].reshape(q.shape[0], NUM_HEADS, HEAD_DIM)


def _prepare_inputs(q, k, v, indices):
    """性能计时用的预处理输入 (计时 lambda 内只含 kernel 调用, 上游 run.py 口径)."""
    import torch.nn.functional as F

    safe, valid = split_indices(indices)
    q_padded = pad_q_heads(q)
    k_padded = F.pad(k, (0, 0, 0, 0, 0, 3)).contiguous()
    v_padded = F.pad(v, (0, 0, 0, 0, 0, 3)).contiguous()
    return q_padded, k_padded, v_padded, safe, valid


# ---------------------------------------------------------------------------
# 3. 用例表
#    QSA_CASES;  —— 泛化规格 (多请求 varlen 打包, requests 形式):
#              每个请求 (q_b, s_b) 满足 1 <= q_b <= s_b, s_b ∈ [24K, 1M];
#              批量 B ∈ [1, 128]; 总查询行 T ∈ [1, 32K];
#              总 KV 长 S_kv = Σ s_b ∈ [24K, 4,194,301] (多请求可超 1M);
#              请求按序压入打包 KV, 起点允许非 4 对齐; 动态编译一次多形状复用。
#    KERNEL_CONTRACT_CASES —— kernel 契约下界回归 (非泛化规格, 验证 raw kernel
#              单视图 kv∈[4,4194301] 的下界与 aic 分支)。
#    公共字段:
#        dynamic        默认 False; True 时符号维度编译 (requests 形式恒为动态)
#        aic            持久 block 数, 默认 28 (匹配测试卡), 可选 28/32/36
#        seed           随机数据种子, 默认 0
#        perf           是否纳入性能用例, 默认 False
# ---------------------------------------------------------------------------

# kernel 契约下界回归 (非泛化规格): 单视图 kv∈[4,4194301] 的下界/空选/残块/aic 分支
KERNEL_CONTRACT_CASES = [
    dict(tokens=1, kv=4),                          # 单 token / 最小 KV
    dict(tokens=3, kv=8),                          # 少 token, 空 tile / 残块路径
    dict(tokens=16, kv=2048),                      # 上游 small 契约
    dict(tokens=64, kv=4096),                      # 上游 dynamic 复用目标
    dict(tokens=4096, kv=32768, aic=32),           # aic=32 分支
    dict(tokens=16, kv=2048, aic=36),              # aic=36 分支
]

QSA_CASES = [
    # 单请求 decode: s_b 下界 / 中档 / 上界 (1M)
    dict(requests=[(1, 24576)], perf=True),        # decode, s_b=24K (规格下界, perf)
    dict(requests=[(1, 262144)], perf=True),       # decode, s_b=256K (perf)
    dict(requests=[(1, 1048576)], perf=True),    # decode, s_b=1M (规格上界, perf)
    # 单请求 prefill (q_b <= s_b)
    dict(requests=[(4096, 32768)], perf=True),     # prefill 小, S_kv=32K (perf)
    dict(requests=[(4096, 262144)], perf=True),    # prefill 256K KV (perf)
    dict(requests=[(4096, 1048576)], perf=True),  # prefill 1M KV (perf)
    dict(requests=[(32768, 32768)], perf=True),   # T=32K 上限, q_b=s_b (perf)
    # 等长批量 (decode / prefill)
    dict(requests=[(1, 24577)] * 32, perf=True),   # decode 批量 B=32, 等长 (perf)
    dict(requests=[(1, 24576)] * 128, perf=True), # B=128 上限, S_kv≈3.15M (perf)
    dict(requests=[(4096, 65536)] * 4),            # prefill 等长批量 B=4
    # 不等长混合打包 (非 4 对齐起点)
    dict(requests=[(1, 24577), (14, 32770), (15, 65539)], perf=True),  # 上游 C03 (perf)
    dict(requests=[(4096, 32768), (2048, 65536), (1024, 131072)], perf=True),  # 混合 prefill (perf)
    dict(requests=[(1, 1048576), (2, 1048576), (3, 1048576)], perf=True),  # 多请求超 1M 总量 (perf)
]


def _case_id(cfg: dict) -> str:
    if cfg.get("requests"):
        reqs = cfg["requests"]
        t = sum(q for q, _ in reqs)
        s = sum(kv for _, kv in reqs)
        parts = [f"b{len(reqs)}", f"t{t}", f"skv{s}"]
    else:
        parts = [f"t{cfg['tokens']}", f"kv{cfg['kv']}"]
    if cfg.get("dynamic"):
        parts.append("dyn")
    if cfg.get("aic", DEFAULT_AIC) != DEFAULT_AIC:
        parts.append(f"aic{cfg['aic']}")
    return ("qsa_" + "_".join(parts)).lower()


def validate_case(cfg: dict) -> None:
    """静态校验 shape 配置满足 kernel 硬性约束, 不满足时给出中文报错."""
    tag = _case_id(cfg)
    if cfg.get("aic", DEFAULT_AIC) not in SUPPORTED_AIC_COUNTS:
        raise ValueError(
            f"[{tag}] aic_count 仅支持 {SUPPORTED_AIC_COUNTS}, 当前 {cfg.get('aic')}"
        )
    if cfg.get("requests"):
        reqs = cfg["requests"]
        if not reqs:
            raise ValueError(f"[{tag}] requests 列表不能为空")
        if not 1 <= len(reqs) <= REQ_BATCH_MAX:
            raise ValueError(
                f"[{tag}] Batch B={len(reqs)} 超出规格范围 [1, {REQ_BATCH_MAX}]"
            )
        total_q = sum(q for q, _ in reqs)
        total_kv = sum(kv for _, kv in reqs)
        if not 1 <= total_q <= REQ_T_MAX:
            raise ValueError(
                f"[{tag}] 总查询行 T={total_q} 超出规格范围 [1, {REQ_T_MAX}]"
            )
        if not REQ_SB_MIN <= total_kv <= KV_MAX:
            raise ValueError(
                f"[{tag}] 总 KV 长 S_kv={total_kv} 超出规格范围 "
                f"[{REQ_SB_MIN}, {KV_MAX}]"
            )
        for q_b, s_b in reqs:
            if not (1 <= q_b <= s_b):
                raise ValueError(f"[{tag}] 请求 (q_b={q_b}, s_b={s_b}) 需满足 1 <= q_b <= s_b")
            if not REQ_SB_MIN <= s_b <= REQ_SB_MAX:
                raise ValueError(
                    f"[{tag}] 请求 s_b={s_b} 超出规格范围 [{REQ_SB_MIN}, {REQ_SB_MAX}]"
                )
        return
    tokens, kv = cfg["tokens"], cfg["kv"]
    if not 0 < tokens <= TOKENS_MAX:
        raise ValueError(f"[{tag}] tokens={tokens} 超出契约范围 [1, {TOKENS_MAX}] (int32 GM 偏移上限)")
    if not 4 <= kv <= KV_MAX:
        raise ValueError(f"[{tag}] kv={kv} 超出契约范围 [4, {KV_MAX}]")


_KERNEL_CACHE = {}


def build_qsa_kernel(cfg: dict):
    """编译 (并缓存) QSA kernel; 动态模式整个进程共享一个编译产物.

    requests 形式恒为动态编译 (上游 compare_gbsa 一次编译多形状复用),
    kernel 编译占位 shape 与具体 requests 无关。
    """
    if cfg.get("requests"):
        validate_case(cfg)
        aic = cfg.get("aic", DEFAULT_AIC)
        key = (None, None, True, aic)
        if key not in _KERNEL_CACHE:
            print(f"[compile] {_case_id(cfg)} (aic={aic}, dynamic=True, requests) ...")
            _KERNEL_CACHE[key] = compile_qsa(1, 4, dynamic_shape=True, aic_count=aic)
        return _KERNEL_CACHE[key]

    dynamic = bool(cfg.get("dynamic"))
    aic = cfg.get("aic", DEFAULT_AIC)
    key = (None if dynamic else cfg["tokens"], None if dynamic else cfg["kv"], dynamic, aic)
    if key not in _KERNEL_CACHE:
        validate_case(cfg)
        print(f"[compile] {_case_id(cfg)} (aic={aic}, dynamic={dynamic}) ...")
        _KERNEL_CACHE[key] = compile_qsa(
            cfg["tokens"], cfg["kv"], dynamic_shape=dynamic, aic_count=aic
        )
    return _KERNEL_CACHE[key]


CASE_IDS = [_case_id(c) for c in QSA_CASES]
PERF_CASES = [c for c in QSA_CASES if c.get("perf")]
PERF_IDS = [_case_id(c) for c in PERF_CASES]
CONTRACT_IDS = [_case_id(c) for c in KERNEL_CONTRACT_CASES]


# ---------------------------------------------------------------------------
# 4. pytest 用例
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_op_timeout_ms(30000)
    return torch.device("npu")


def _make_case_inputs(cfg: dict):
    """按用例形式分发输入生成 (requests 多请求 / tokens-kv 单一打包视图)."""
    if cfg.get("requests"):
        return make_request_inputs(cfg["requests"], seed=cfg.get("seed", 0))
    q, k, v, indices = make_inputs(cfg["tokens"], cfg["kv"], seed=cfg.get("seed", 0))
    fill_contract_corners(indices, cfg["kv"])
    return q, k, v, indices


def test_case_configs_satisfy_kernel_constraints():
    """静态校验 QSA_CASES 用例表满足 kernel 硬性约束 (无需 NPU, 秒级)."""
    assert QSA_CASES, "QSA_CASES 用例表不能为空"
    for cfg in QSA_CASES + KERNEL_CONTRACT_CASES:
        validate_case(cfg)


@pytest.mark.parametrize("cfg", KERNEL_CONTRACT_CASES, ids=CONTRACT_IDS)
def test_qsa_kernel_contract(cfg, npu_device):
    """kernel 契约下界回归 (非泛化): 单视图 kv∈[4,4194301] 下界/残块/aic 分支."""
    kernel = build_qsa_kernel(cfg)
    q, k, v, indices = _make_case_inputs(cfg)
    expected = ref_sparse_gqa(q, k, v, indices)
    output = run_qsa(kernel, q, k, v, indices)
    torch.npu.synchronize()
    out_f, ref_f = output.float(), expected
    max_abs = (out_f - ref_f).abs().max().item()
    assert torch.allclose(out_f, ref_f, rtol=1e-2, atol=1e-2), (
        f"QSA kernel 契约回归超出容差: max_abs={max_abs:.4e} (atol=rtol=1e-2)\n"
        f"  cfg={cfg}"
    )
    print(f"[correctness] kernel_contract {_case_id(cfg)}: max_abs={max_abs:.4e} PASS")


@pytest.mark.parametrize("cfg", QSA_CASES, ids=CASE_IDS)
def test_qsa_correctness(cfg, npu_device):
    """正确性用例: kernel 输出 vs CPU FP32 稀疏 GQA 参考 (含契约角落填充).

    判据 (逐元素): |out - ref| <= atol + rtol * |ref|, atol = rtol = 1e-2 (上游口径)。
    """
    kernel = build_qsa_kernel(cfg)
    q, k, v, indices = _make_case_inputs(cfg)
    expected = ref_sparse_gqa(q, k, v, indices)
    output = run_qsa(kernel, q, k, v, indices)
    torch.npu.synchronize()

    out_f, ref_f = output.float(), expected
    max_abs = (out_f - ref_f).abs().max().item()
    assert torch.allclose(out_f, ref_f, rtol=1e-2, atol=1e-2), (
        f"QSA 数值超出容差: max_abs={max_abs:.4e} (atol=rtol=1e-2)\n"
        f"  cfg={cfg}, dynamic={bool(cfg.get('dynamic'))}, "
        f"aic={cfg.get('aic', DEFAULT_AIC)}"
    )
    print(f"[correctness] {_case_id(cfg)}: max_abs={max_abs:.4e} (atol=rtol=1e-2) PASS")


def test_dynamic_shape_reuse(npu_device):
    """动态 kernel 跨 shape 复用: 一次编译先后跑两组 shape (上游同名回归)."""
    kernel = build_qsa_kernel(dict(tokens=16, kv=2048, dynamic=True))
    for seed, (num_tokens, kv_length) in enumerate(((16, 2048), (64, 4096))):
        q, k, v, indices = make_inputs(num_tokens, kv_length, seed=seed)
        fill_contract_corners(indices, kv_length)
        expected = ref_sparse_gqa(q, k, v, indices)
        output = run_qsa(kernel, q, k, v, indices)
        torch.npu.synchronize()
        torch.testing.assert_close(output.float(), expected, rtol=1e-2, atol=1e-2)
    print("[correctness] qsa_dynamic_reuse: 16:2048 与 64:4096 复用同一 kernel PASS")


def test_requests_dynamic_reuse(npu_device):
    """多请求 varlen 动态复用: 同一动态 kernel 跨不同批量/长度打包 (规格核心场景)."""
    kernel = build_qsa_kernel(dict(requests=[(1, 24576)]))
    batches = [
        [(1, 262144)],                                   # 单请求 decode 大 KV
        [(1, 24577), (14, 32770), (15, 65539)],          # 不等长混合 (非 4 对齐)
        [(4096, 65536)] * 4,                             # 等长 prefill 批量
    ]
    for seed, requests in enumerate(batches):
        q, k, v, indices = make_request_inputs(requests, seed=seed)
        expected = ref_sparse_gqa(q, k, v, indices)
        output = run_qsa(kernel, q, k, v, indices)
        torch.npu.synchronize()
        torch.testing.assert_close(output.float(), expected, rtol=1e-2, atol=1e-2)
    print("[correctness] qsa_requests_dynamic_reuse: 单请求/混合/批量复用同一 kernel PASS")


def test_two_tile_handoff(npu_device):
    """双 tile 交接回归: 全零 Q/K, V 前后两半取不同常数, 精确比对 (上游同名回归)."""
    tokens, kv_length = 16, 2048
    kernel = build_qsa_kernel(dict(tokens=tokens, kv=kv_length))
    query = torch.zeros(tokens, 24, 256, dtype=torch.bfloat16, device="npu")
    key = torch.zeros(kv_length, 2, 256, dtype=torch.bfloat16, device="npu")
    indices = torch.full((tokens, 2176), -1, dtype=torch.int32, device="npu")
    indices[:, :256] = torch.arange(256, dtype=torch.int32, device="npu")
    masked = indices.clone()
    masked[:, 128:] = -1
    for first, second in ((0, 2), (4, -2), (-2, 0)):
        value = torch.zeros_like(key)
        value[:128].fill_(first)
        value[128:256].fill_(second)
        for selection, expected in ((indices, (first + second) / 2), (masked, first)):
            output = run_qsa(kernel, query, key, value, selection)
            torch.testing.assert_close(output, torch.full_like(output, expected), rtol=0, atol=0)
    print("[correctness] qsa_two_tile_handoff: 精确比对 PASS")


def _bench_us(fn, backend):
    """do_bench 计时, 返回微秒 (兼容 msprof 的 float 与 msprof_detail 的统计对象)."""
    prof = do_bench(fn, backend=backend, _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e3
    return float(prof) * 1000


def _rounds_us(fn, backend):
    """PERF_ROUNDS 全局变量控制多轮 do_bench 取中位数 (默认 1 轮 = 上游口径)。

    中间轮输出 '[perf] round i/N' (不带 [perf][tilelang] 前缀, 不影响汇总解析);
    最终中位数由调用方打印为 [perf][tilelang] 行 —— 汇总表以中位数为准。
    """
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for r in range(rounds):
        us = _bench_us(fn, backend)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {r + 1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


@pytest.mark.parametrize("cfg", PERF_CASES, ids=PERF_IDS)
def test_qsa_perf(cfg, npu_device):
    """性能用例: tilelang 耗时 (us, 3 位小数) + useful TFLOPS (按有效槽位折算).

    计时 lambda 只含 kernel 调用 (输入预处理在计时外), backend 默认 msprof
    (上游 run.py 口径); useful FLOPS = 4 · tokens · 24 · 256 · 有效槽位占比。
    requests 形式的 perf 输入与 baseline (test_qsa_baseline.py) 完全一致
    (selections + 同 seed 7, 延迟 import 避免模块级循环) —— [perf][tilelang]
    数字可与 baseline 直接对齐; correctness 用例的输入契约覆盖不受影响。
    """
    kernel = build_qsa_kernel(cfg)
    if cfg.get("requests"):
        # 与 baseline 同源输入: selections(requests, seed=7) 的 slots + 同 seed 张量
        from test_qsa_baseline import selections  # 延迟 import (baseline 模块级 import 本文件)

        seed = 7
        _, _, slots, _ = selections(cfg["requests"], seed)
        torch.manual_seed(seed)
        torch.npu.manual_seed_all(seed)
        total_q = sum(q for q, _ in cfg["requests"])
        total_kv = sum(kv for _, kv in cfg["requests"])
        q = torch.randn(total_q, NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=npu_device)
        k = torch.randn(total_kv, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=npu_device)
        v = torch.randn_like(k)
        indices = slots.to(npu_device)
    else:
        q, k, v, indices = _make_case_inputs(cfg)
    prepared = _prepare_inputs(q, k, v, indices)
    kernel(*prepared)  # 预热 (首次调用包含初始化)
    torch.npu.synchronize()

    backend = os.environ.get("QSA_BENCH_BACKEND", "msprof")
    us = _rounds_us(lambda: kernel(*prepared), backend)
    if cfg.get("requests"):
        total_r = sum(q for q, _ in cfg["requests"])
    else:
        total_r = cfg["tokens"]
    valid_slots = float((indices >= 0).sum()) / total_r
    useful_flops = 4 * total_r * NUM_HEADS * HEAD_DIM * valid_slots
    tflops = useful_flops / (us * 1e-6) / 1e12
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(
        f"[perf][tilelang] {_case_id(cfg)}: {us:.3f} us | {tflops:.1f} useful TFLOPS{suffix} "
        f"| 有效槽位占比 {valid_slots:.2%} ({backend}, {PERF_WARMUP}w/{PERF_REPEAT}r)"
    )
    assert us > 0, "性能计时结果异常 (<= 0 us)"
