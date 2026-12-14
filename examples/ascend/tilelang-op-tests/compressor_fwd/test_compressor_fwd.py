# -*- coding: utf-8 -*-
"""Compressor forward (状态化 KV 压缩池化) pytest 测试脚本.

来源参考 (yangsichan/tilelang-asc PR #35, examples/ascend/compressor):
    - kernel 实现:   kernel.py    (逐字, 1532 行, M256 投影 + 分组池化)
    - 调用封装:      fwd.py       (逐字, 仅包内导入改平铺; compressor_fwd /
                     prepare_compressor 两接口)
    - 参考实现:      reference.py + reference/compressor_original.py.txt
                     (逐字, 冻结 DeepSeek Compressor 类, AST 截到 FP32 池化边界;
                     r2 扩展启用 overlap)
    - 输入生成:      testing.py   (make_inputs, 逐字; 平铺导入)
    - 设备核数:      device_info.py (逐字)

算子契约 (用户规格 + PR README):
    N ∈ [1, 4096] 且 N ≤ T; T ∈ [1, 131072]; H ∈ {4096(Flash), 7168(Pro)};
    (D, r, c) ∈ {(512,128,1), (512,4,2), (128,4,2), (512,2,2), (128,2,2)};
    场景: C4A=(2,4,512), C4Li=(2,4,128), C128A=(1,128,512) + r2 扩展.
    输入 x[T,H] bf16 / w_kv,w_score[cD,H] bf16 / ape[r,cD] fp32 /
    cu_seqlens[N+1] int32 / processed_lens[N] int64 / kv,score_state[N,cr,cD] fp32;
    输出 compressed[M,D] fp32 / out_cu_seqlens / kv,score_state_out /
    processed_lens_out (M = Σ((pᵢ+Lᵢ)//r - pᵢ//r), 允许 M=0).

精度判据 (PR compare_outputs 口径):
    FP32 输出逐元素 |a-e| <= 1e-3 + 1e-3*|e|; 元数据(int)精确;
    未写入的 state slot 逐位(bitwise)保持; 仅 compressed[:out_cu[-1]] 有效.

运行方式
    pytest compressor_fwd/test_compressor_fwd.py -v -s
    pytest compressor_fwd/test_compressor_fwd.py -v -k "not perf"
    COMPRESSOR_LARGE=1 pytest compressor_fwd/test_compressor_fwd.py -v -s
"""

import os
import statistics
import sys
import tempfile
from pathlib import Path

import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import torch
    import torch_npu  # noqa: F401
    import tilelang  # noqa: F401
    from tilelang.profiler import do_bench
    from cf_api import compressor_fwd, prepare_compressor
    from cf_reference import compare_outputs, official_golden
    from cf_testing import make_inputs
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

SUPPORTED_SHAPES = {
    (512, 128, 1),
    (512, 4, 2),
    (128, 4, 2),
    (512, 2, 2),
    (128, 2, 2),
}
HIDDEN_SET = (4096, 7168)
T_MAX, N_MAX = 131072, 4096

PERF_WARMUP = 10
PERF_REPEAT = 50
_SHARED = Path(tempfile.gettempdir()) / "compressor_fwd_shared"

# ---------------------------------------------------------------------------
# 1. 用例表 (label 进 case id; lengths/past 对齐 PR testing.cases 的
#    smoke/typical/decode/large 谱系, 控制 CPU golden 的重放代价)
# ---------------------------------------------------------------------------

FWD_CASES = [
    # ---- 精度: 三大场景 × Flash/Pro ----
    dict(label="c4a-t128", H=4096, D=512, r=4, c=2, lengths=[128], past=[0]),
    dict(label="c4li-t128", H=4096, D=128, r=4, c=2, lengths=[128], past=[0]),
    dict(label="c128a-t512", H=4096, D=512, r=128, c=1, lengths=[512], past=[0]),
    # 尾段/解码: 历史恰好差 1 token 完成一个压缩窗
    dict(label="c4a-tail17", H=4096, D=512, r=4, c=2, lengths=[17], past=[3]),
    dict(label="c4li-decode1", H=4096, D=128, r=4, c=2, lengths=[1], past=[3]),
    dict(label="c128a-decode1", H=4096, D=512, r=128, c=1, lengths=[1], past=[127]),
    # ragged 打包 + 非零历史 + 环回绕
    dict(label="c4a-ragged", H=4096, D=512, r=4, c=2,
         lengths=[127, 1, 128, 256], past=[0, 3, 5, 11]),
    # 空序列 + 2^53 巨历史 (TileLang-only 边界)
    dict(label="c128a-empty-hugehist", H=4096, D=512, r=128, c=1,
         lengths=[0, 5, 12], past=[2**53 + 127, 127, 257]),
    # M=0 边界 (全部序列不足一窗)
    dict(label="c4a-zerowin", H=4096, D=512, r=4, c=2,
         lengths=[1, 1, 1], past=[0, 0, 0]),
    # r2 扩展 (kernel 契约支持 (512,2,2)/(128,2,2))
    dict(label="r2c2-d512-t9", H=4096, D=512, r=2, c=2, lengths=[9], past=[1]),
    dict(label="r2c2-d128-t9", H=4096, D=128, r=2, c=2, lengths=[9], past=[3]),
    # Pro (H7168) 抽样
    dict(label="pro-c4a-packed", H=7168, D=512, r=4, c=2,
         lengths=[32, 64, 30, 2], past=[0, 1, 3, 7]),
    dict(label="pro-c128a-t128", H=7168, D=512, r=128, c=1, lengths=[128], past=[0]),
    dict(label="pro-c4li-t128", H=7168, D=128, r=4, c=2, lengths=[128], past=[1]),
    # 非对齐尾 T (129/513 边界带)
    dict(label="c4li-t129", H=4096, D=128, r=4, c=2, lengths=[129], past=[0]),
    # ---- 性能 (performance.csv 对齐点, past=0) ----
    dict(label="perf-h7168-d128-r4-t128-n1", H=7168, D=128, r=4, c=2,
         lengths=[128], past=[0], perf=True),
    dict(label="perf-h7168-d128-r4-t512-n4", H=7168, D=128, r=4, c=2,
         lengths=[128, 128, 128, 128], past=[0, 0, 0, 0], perf=True),
    dict(label="perf-h7168-d128-r4-t2048-n1", H=7168, D=128, r=4, c=2,
         lengths=[2048], past=[0], perf=True),
    dict(label="perf-h7168-d128-r4-t8192-n1", H=7168, D=128, r=4, c=2,
         lengths=[8192], past=[0], perf=True),
    dict(label="perf-h7168-d128-r4-t8192-n4", H=7168, D=128, r=4, c=2,
         lengths=[2047, 1, 2048, 4096], past=[0, 0, 0, 0], perf=True),
    dict(label="perf-h7168-d512-r4-t8192-n1", H=7168, D=512, r=4, c=2,
         lengths=[8192], past=[0], perf=True),
    dict(label="perf-h7168-d512-r128-t512-n1", H=7168, D=512, r=128, c=1,
         lengths=[512], past=[0], perf=True),
    dict(label="perf-h7168-d512-r128-t8192-n1", H=7168, D=512, r=128, c=1,
         lengths=[8192], past=[0], perf=True),
    dict(label="perf-h4096-d512-r4-t8192-n1", H=4096, D=512, r=4, c=2,
         lengths=[8192], past=[0], perf=True),
    dict(label="perf-h4096-d512-r4-t8192-n4", H=4096, D=512, r=4, c=2,
         lengths=[2047, 1, 2048, 4096], past=[0, 0, 0, 0], perf=True),
    dict(label="perf-h4096-d128-r4-t512-n4", H=4096, D=128, r=4, c=2,
         lengths=[128, 128, 128, 128], past=[0, 0, 0, 0], perf=True),
    dict(label="perf-h4096-d512-r128-t512-n1", H=4096, D=512, r=128, c=1,
         lengths=[512], past=[0], perf=True),
    # ---- 大精度 (opt-in: CPU golden 重放较慢) ----
    dict(label="large-c4a-t2048", H=4096, D=512, r=4, c=2, lengths=[2048],
         past=[0], large=True),
    dict(label="large-pro-c4li-t2048", H=7168, D=128, r=4, c=2, lengths=[2048],
         past=[0], large=True),
]

_IS_LARGE = os.environ.get("COMPRESSOR_LARGE") == "1"
CORRECTNESS_CASES = [c for c in FWD_CASES if not c.get("perf")]


def _case_id(cfg: dict) -> str:
    return f"cf_h{cfg['H']}-d{cfg['D']}-r{cfg['r']}c{cfg['c']}-{cfg['label']}"


def _upstream_case(cfg: dict) -> dict:
    lengths = list(cfg["lengths"])
    return {
        "id": _case_id(cfg),
        "H": cfg["H"],
        "D": cfg["D"],
        "r": cfg["r"],
        "c": cfg["c"],
        "lengths": lengths,
        "past": list(cfg["past"]),
        "T": sum(lengths),
        "N": len(lengths),
    }


def validate_case_cfg(cfg: dict) -> None:
    tag = _case_id(cfg)
    if cfg["H"] not in HIDDEN_SET:
        raise ValueError(f"[{tag}] H={cfg['H']} 不在规格 {{4096, 7168}}")
    if (cfg["D"], cfg["r"], cfg["c"]) not in SUPPORTED_SHAPES:
        raise ValueError(f"[{tag}] (D,r,c)=({cfg['D']},{cfg['r']},{cfg['c']}) 不在 kernel 契约集合")
    if len(cfg["lengths"]) != len(cfg["past"]):
        raise ValueError(f"[{tag}] lengths/past 数量不一致")
    total = sum(cfg["lengths"])
    n = len(cfg["lengths"])
    if total < 1 or total > T_MAX:
        raise ValueError(f"[{tag}] T={total} 超出 [1, {T_MAX}]")
    if n > min(total, N_MAX):
        raise ValueError(f"[{tag}] N={n} 超出 min(T,4096)={min(total, N_MAX)}")
    if any(x < 0 for x in cfg["past"]) or any(p + l >= 2**63 for p, l in zip(cfg["past"], cfg["lengths"])):
        raise ValueError(f"[{tag}] processed_lens 非法 (负数或 p+L 溢出)")


# ---------------------------------------------------------------------------
# 2. 运行辅助
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


def _cpu_inputs(case_cfg, seed):
    case = _upstream_case(case_cfg)
    _SHARED.mkdir(parents=True, exist_ok=True)
    tensors, _ = make_inputs(torch, case, seed, _SHARED)
    return case, tuple(tensors[n] for n in
                       ("x", "w_kv", "w_score", "ape", "cu_seqlens",
                        "processed_lens", "kv_state", "score_state"))


def _flops_bytes(cfg):
    H, D, r, c = cfg["H"], cfg["D"], cfg["r"], cfg["c"]
    T, N = sum(cfg["lengths"]), len(cfg["lengths"])
    width = c * D
    flops = 4.0 * T * H * width          # 两个投影 GEMM (kv+score)
    nbytes = (T * H * 2 + 2 * width * H * 2 + r * width * 4 + (N + 1) * 4 + N * 8
              + 4 * N * c * r * width + int(min(T, T // r + N)) * D * 4 + (N + 1) * 4 + N * 8)
    return flops, nbytes


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("COMPRESSOR_FWD_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _rounds_us(fn):
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for i in range(rounds):
        us = _bench_us(fn)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {i + 1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


# ---------------------------------------------------------------------------
# 3. 静态契约 / CPU golden 自检 (无 NPU 也可跑)
# ---------------------------------------------------------------------------

def test_case_configs_satisfy_kernel_constraints():
    assert FWD_CASES
    for cfg in FWD_CASES:
        validate_case_cfg(cfg)


def test_golden_decode_history_completion_r4():
    """CPU golden: 历史 r-1 + 1 token 恰好完成 1 个压缩窗 (PR 上游自检)."""
    h, d, r, c = 32, 8, 4, 2
    x = torch.zeros(1, h, dtype=torch.bfloat16)
    weights = torch.zeros(c * d, h, dtype=torch.bfloat16)
    ape = torch.zeros(r, c * d)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    past = torch.tensor([r - 1], dtype=torch.int64)
    kv, score = torch.full((1, c * r, c * d), 2.0), torch.zeros(1, c * r, c * d)
    for slot in range(r - 1):
        kv[0, slot, d:] = slot + 1
    inputs = (x, weights, weights, ape, cu, past, kv, score)
    result = official_golden(*inputs, r=r, c=c, safe_capacity=True)
    torch.testing.assert_close(result["compressed"], torch.full((1, d), (r - 1) / 2), rtol=0, atol=0)
    assert result["out_cu_seqlens"].tolist() == [0, 1]
    compare_outputs(result, result, inputs, r=r, c=c)


def test_golden_poison_detection():
    """compare_outputs 必须捕获保留 slot 的逐位破坏 (bitwise 判据有效性)."""
    h, d, r, c = 32, 8, 4, 2
    x = torch.zeros(1, h, dtype=torch.bfloat16)
    weights = torch.zeros(c * d, h, dtype=torch.bfloat16)
    ape = torch.zeros(r, c * d)
    cu, past = torch.tensor([0, 1], dtype=torch.int32), torch.tensor([r - 1], dtype=torch.int64)
    kv, score = torch.full((1, c * r, c * d), 2.0), torch.zeros(1, c * r, c * d)
    inputs = (x, weights, weights, ape, cu, past, kv, score)
    result = official_golden(*inputs, r=r, c=c, safe_capacity=True)
    corrupt = {name: value.clone() for name, value in result.items()}
    corrupt["kv_state_out"][0, 0, :1].view(torch.int32).bitwise_xor_(1)
    with pytest.raises(AssertionError, match="bitwise"):
        compare_outputs(corrupt, result, inputs, r=r, c=c)


# ---------------------------------------------------------------------------
# 4. NPU 精度: 全五输出 vs CPU 官方 golden
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", CORRECTNESS_CASES, ids=[_case_id(c) for c in CORRECTNESS_CASES])
def test_compressor_fwd_correctness(cfg, npu_device):
    """compressor_fwd 五输出 vs official_golden (1e-3 逐元素 + 元数据精确 + 保留位逐位)."""
    if cfg.get("large") and not _IS_LARGE:
        pytest.skip("设置 COMPRESSOR_LARGE=1 启用大 T 精度用例 (CPU golden 较慢)")
    validate_case_cfg(cfg)
    case, cpu_inputs = _cpu_inputs(cfg, cfg.get("seed", 20260808))
    dev_inputs = tuple(t.npu() for t in cpu_inputs)
    before = [t.cpu().contiguous().view(torch.uint8).clone() for t in dev_inputs]

    result = compressor_fwd(*dev_inputs, r=cfg["r"], c=cfg["c"], D=cfg["D"])
    torch.npu.synchronize()

    golden = official_golden(*cpu_inputs, r=cfg["r"], c=cfg["c"])
    compare_outputs(result, golden, cpu_inputs, r=cfg["r"], c=cfg["c"])

    # 输入只读契约: kernel 调用后设备张量逐位不变
    for name, snapshot, tensor in zip(
        ("x", "w_kv", "w_score", "ape", "cu_seqlens", "processed_lens", "kv_state", "score_state"),
        before, dev_inputs,
    ):
        assert torch.equal(tensor.cpu().view(torch.uint8), snapshot), f"输入 {name} 被 kernel 修改"

    valid = int(golden["out_cu_seqlens"][-1])
    tag = _case_id(cfg)
    print(f"[correctness] {tag}: T={case['T']} N={case['N']} M={valid} PASS "
          f"(五输出全检 + 输入只读)")
    del result, dev_inputs, before
    torch.npu.empty_cache()


def test_compressor_fwd_chain_decode(npu_device):
    """链式续算: 分两次调用 (state/processed_lens 显式衔接) 与单次调用结果一致."""
    cfg = dict(label="chain", H=4096, D=128, r=4, c=2, lengths=[12], past=[0])
    case, cpu_inputs = _cpu_inputs(cfg, 4242)
    x, w_kv, w_score, ape, cu, past, kv, score = cpu_inputs
    single = compressor_fwd(*[t.npu() for t in cpu_inputs], r=4, c=2, D=128)
    torch.npu.synchronize()

    # 第 1 步: 前 5 token
    step1 = compressor_fwd(x[:5].npu(), w_kv.npu(), w_score.npu(), ape.npu(),
                           torch.tensor([0, 5], dtype=torch.int32).npu(),
                           torch.tensor([0], dtype=torch.int64).npu(),
                           kv.clone().npu(), score.clone().npu(), r=4, c=2, D=128)
    torch.npu.synchronize()
    # 第 2 步: 剩余 7 token, 用 step1 的 state/processed_lens 续算
    step2 = compressor_fwd(x[5:].npu(), w_kv.npu(), w_score.npu(), ape.npu(),
                           torch.tensor([0, 7], dtype=torch.int32).npu(),
                           step1["processed_lens_out"].clone(),
                           step1["kv_state_out"].clone(), step1["score_state_out"].clone(),
                           r=4, c=2, D=128)
    torch.npu.synchronize()

    n1 = int(step1["out_cu_seqlens"][-1])
    n2 = int(step2["out_cu_seqlens"][-1])
    chained = torch.cat([step1["compressed"][:n1], step2["compressed"][:n2]])
    valid = int(single["compressed"].shape[0])  # compressor_fwd 输出容量
    single_valid = int(single["out_cu_seqlens"][-1])
    assert n1 + n2 == single_valid, f"链式输出数 {n1}+{n2} != 单次 {single_valid}"
    a, b = chained.float(), single["compressed"][:single_valid].float()
    ok = torch.isfinite(a) & torch.isfinite(b) & ((a - b).abs() <= 1e-3 + 1e-3 * b.abs())
    assert bool(ok.all()), f"链式与单次不一致元素 {int((~ok).sum())}"
    assert int(valid) >= single_valid
    print(f"[correctness] cf_chain: 分步 {n1}+{n2} == 单次 {single_valid} 全部 1e-3 一致 PASS")
    del single, step1, step2
    torch.npu.empty_cache()


def test_compressor_fwd_contract_validation(npu_device):
    """主机侧校验: shape/dtype/连续性/别名必须被拒绝 (PR README 契约)."""
    cfg = dict(label="valid", H=4096, D=128, r=4, c=2, lengths=[8], past=[0])
    _, inputs = _cpu_inputs(cfg, 7)
    dev = [t.npu() for t in inputs]
    with pytest.raises(ValueError, match="processed_lens"):
        compressor_fwd(dev[0], dev[1], dev[2], dev[3], dev[4], dev[5].to(torch.int32),
                       dev[6], dev[7], r=4, c=2, D=128)
    with pytest.raises(ValueError, match="alias"):
        outs = {
            "compressed": torch.empty(3, 128, device=npu_device),  # capacity=min(T, T//r+N)=3
            "out_cu_seqlens": torch.empty(2, dtype=torch.int32, device=npu_device),
            "kv_state_out": dev[6],  # 与输入别名
            "score_state_out": torch.empty(1, 8, 256, device=npu_device),
            "processed_lens_out": torch.empty(1, dtype=torch.int64, device=npu_device),
        }
        from cf_api import prepare_compressor as _prep
        _prep(*dev, r=4, c=2, D=128, outputs=outs)
    with pytest.raises(ValueError, match="unsupported compressor shape"):
        from cf_kernel import Config
        Config(128, 1, 4096, 256, 4, 2, 28, True)  # D=256 不在契约
    del dev
    torch.npu.empty_cache()


# ---------------------------------------------------------------------------
# 5. 性能 (prepare_compressor 复用缓冲, prepare+fused 两个 launch 都计入)
# ---------------------------------------------------------------------------

PERF_CASES = [c for c in FWD_CASES if c.get("perf")]


@pytest.mark.parametrize("cfg", PERF_CASES, ids=[_case_id(c) for c in PERF_CASES])
def test_compressor_fwd_perf(cfg, npu_device):
    validate_case_cfg(cfg)
    case, cpu_inputs = _cpu_inputs(cfg, 20260808)
    dev_inputs = tuple(t.npu() for t in cpu_inputs)

    runner = prepare_compressor(*dev_inputs, r=cfg["r"], c=cfg["c"], D=cfg["D"])
    runner()
    torch.npu.synchronize()
    valid = int(runner.outputs["out_cu_seqlens"][-1].cpu())
    assert valid >= 0

    us = _rounds_us(lambda: runner())
    flops, nbytes = _flops_bytes(cfg)
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] compressor_fwd_{_case_id(cfg)} H={cfg['H']} D={cfg['D']} "
          f"r={cfg['r']} c={cfg['c']} T={case['T']} N={case['N']}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s | "
          f"{flops / (us * 1e-6) / 1e12:.1f} TFLOPS{suffix}")
    del runner, dev_inputs
    torch.npu.empty_cache()
    assert us > 0
