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

shape 泛化用例表 (QSA_CASES) 当前为上游测试 shape 全量移植 (小/decode/prefill/
    动态) + 边界补充 (契约下界、残块、aic 覆盖);
    具体泛化规格确认后直接替换/扩充该表即可。
"""

import os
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
# 3. shape 泛化用例表
#    TODO(shape 泛化规格): 当前为上游测试 shape 全量移植 + 边界补充, 规格确认后
#    直接替换/扩充本表。字段说明:
#        tokens / kv    packed 行数 / KV 行数 (tokens ∈ [1, 262144], kv ∈ [4, 4194301])
#        dynamic        默认 False; True 时符号维度编译, 一次编译多 shape 复用
#        aic            持久 block 数, 默认 28 (匹配测试卡), 可选 28/32/36
#        seed           随机数据种子, 默认 0
#        perf           是否纳入性能用例, 默认 False
# ---------------------------------------------------------------------------

QSA_CASES = [
    dict(tokens=1, kv=4),                          # 契约下界: 单 token / 最小 KV
    dict(tokens=3, kv=8),                          # 少 token, 空 tile / 残块路径
    dict(tokens=16, kv=2048),                      # 上游 small
    dict(tokens=64, kv=4096),                      # 上游 dynamic 复用目标 shape
    dict(tokens=128, kv=65536, perf=True),         # 上游 decode 契约 (perf)
    dict(tokens=4096, kv=32768, perf=True),        # 上游 prefill 契约 (perf)
    dict(tokens=128, kv=65536, dynamic=True),      # decode 动态
    dict(tokens=4096, kv=32768, dynamic=True, perf=True),  # prefill 动态 (perf)
    dict(tokens=256, kv=8192),                     # 中等规模补充
    dict(tokens=4096, kv=32768, aic=32),           # 上游命令行默认 aic=32
    dict(tokens=16, kv=2048, aic=36),              # aic=36 覆盖
]


def _case_id(cfg: dict) -> str:
    parts = [f"t{cfg['tokens']}", f"kv{cfg['kv']}"]
    if cfg.get("dynamic"):
        parts.append("dyn")
    if cfg.get("aic", DEFAULT_AIC) != DEFAULT_AIC:
        parts.append(f"aic{cfg['aic']}")
    return ("qsa_" + "_".join(parts)).lower()


def validate_case(cfg: dict) -> None:
    """静态校验 shape 配置满足 kernel 硬性约束, 不满足时给出中文报错."""
    tag = _case_id(cfg)
    tokens, kv = cfg["tokens"], cfg["kv"]
    if not 0 < tokens <= TOKENS_MAX:
        raise ValueError(f"[{tag}] tokens={tokens} 超出契约范围 [1, {TOKENS_MAX}] (int32 GM 偏移上限)")
    if not 4 <= kv <= KV_MAX:
        raise ValueError(f"[{tag}] kv={kv} 超出契约范围 [4, {KV_MAX}]")
    if cfg.get("aic", DEFAULT_AIC) not in SUPPORTED_AIC_COUNTS:
        raise ValueError(
            f"[{tag}] aic_count 仅支持 {SUPPORTED_AIC_COUNTS}, 当前 {cfg.get('aic')}"
        )


_KERNEL_CACHE = {}


def build_qsa_kernel(cfg: dict):
    """编译 (并缓存) QSA kernel; 动态模式整个进程共享一个编译产物."""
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


def test_case_configs_satisfy_kernel_constraints():
    """静态校验 QSA_CASES 用例表满足 kernel 硬性约束 (无需 NPU, 秒级)."""
    assert QSA_CASES, "QSA_CASES 用例表不能为空"
    for cfg in QSA_CASES:
        validate_case(cfg)


@pytest.mark.parametrize("cfg", QSA_CASES, ids=CASE_IDS)
def test_qsa_correctness(cfg, npu_device):
    """正确性用例: kernel 输出 vs CPU FP32 稀疏 GQA 参考 (含契约角落填充).

    判据 (逐元素): |out - ref| <= atol + rtol * |ref|, atol = rtol = 1e-2 (上游口径)。
    """
    kernel = build_qsa_kernel(cfg)
    q, k, v, indices = make_inputs(cfg["tokens"], cfg["kv"], seed=cfg.get("seed", 0))
    fill_contract_corners(indices, cfg["kv"])
    expected = ref_sparse_gqa(q, k, v, indices)
    output = run_qsa(kernel, q, k, v, indices)
    torch.npu.synchronize()

    out_f, ref_f = output.float(), expected
    max_abs = (out_f - ref_f).abs().max().item()
    assert torch.allclose(out_f, ref_f, rtol=1e-2, atol=1e-2), (
        f"QSA 数值超出容差: max_abs={max_abs:.4e} (atol=rtol=1e-2)\n"
        f"  shape: tokens={cfg['tokens']}, kv={cfg['kv']}, "
        f"dynamic={bool(cfg.get('dynamic'))}, aic={cfg.get('aic', DEFAULT_AIC)}"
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


def _bench_ms(fn, backend):
    """do_bench 计时, 返回毫秒 (兼容 msprof 的 float 与 msprof_detail 的统计对象)."""
    prof = do_bench(fn, backend=backend, _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    if hasattr(prof, "dur_ns"):
        return prof.dur_ns / 1e6
    return float(prof)


@pytest.mark.parametrize("cfg", PERF_CASES, ids=PERF_IDS)
def test_qsa_perf(cfg, npu_device):
    """性能用例: tilelang 耗时 (ms, 3 位小数) + useful TFLOPS (按有效槽位折算).

    计时 lambda 只含 kernel 调用 (输入预处理在计时外), backend 默认 msprof
    (上游 run.py 口径); useful FLOPS = 4 · tokens · 24 · 256 · 有效槽位占比。
    """
    kernel = build_qsa_kernel(cfg)
    q, k, v, indices = make_inputs(cfg["tokens"], cfg["kv"], seed=cfg.get("seed", 0))
    fill_contract_corners(indices, cfg["kv"])
    prepared = _prepare_inputs(q, k, v, indices)
    kernel(*prepared)  # 预热 (首次调用包含初始化)
    torch.npu.synchronize()

    backend = os.environ.get("QSA_BENCH_BACKEND", "msprof")
    ms = _bench_ms(lambda: kernel(*prepared), backend)
    valid_slots = float((indices >= 0).sum()) / cfg["tokens"]
    useful_flops = 4 * cfg["tokens"] * NUM_HEADS * HEAD_DIM * valid_slots
    tflops = useful_flops / (ms * 1e-3) / 1e12
    print(
        f"[perf][tilelang] {_case_id(cfg)}: {ms:.3f} ms | {tflops:.1f} useful TFLOPS "
        f"| 有效槽位占比 {valid_slots:.2%} ({backend}, {PERF_WARMUP}w/{PERF_REPEAT}r)"
    )
    assert ms > 0, "性能计时结果异常 (<= 0 ms)"
