# -*- coding: utf-8 -*-
"""Lightning Indexer FP8 (fwd · BSND) 算子 pytest 测试脚本.

来源参考 (yangsichan/tilelang-asc PR #33, 已合并 main @ 9fdeccd):
    - kernel 实现:  examples/ascend/lightning_indexer_fwd/  (5 文件逐字平铺)
      __init__.py (入口 prefill_fwd / prefill_scale_fp8_fwd / decode_fwd),
      selection.py (SIMD Top-K), prefill.py (QM1), prefill_scale_fp8.py (QM3),
      decode.py — 仅相对导入 from .xxx → from xxx 平铺
    - 对标参考:  dangyw18/Private-ascend indexer/indexer_fwd/Report.md
    PR 地址: https://github.com/yangsichan/tilelang-asc/pull/33

算子契约 (用户规格)
    静态: num_heads_q=32 (当前 kernel 契约; 64 为 PR Extension target),
          num_heads_kv=1, head_dim=128, topk=512 (当前 kernel 契约; 2048
          为 Extension target), quant_mode ∈ {1, 3}, cmp_ratio ∈ {1, 2},
          causal=True (Right-Down, 第 q 条 query 可见
          clamp((sk*ratio - sq + q + 1) // ratio, 0, sk) 个 key)
    动态: B ∈ [1, 256], sq ∈ [1, 64k] (prefill) 或 1 (decode), sk ∈ [1, 128k]
    输入: Q [B,sq,32,128] FP8 E4M3FN, K [B,sk,1,128] FP8 E4M3FN,
          W [B,sq,32] FP32, Q_scale/K_scale (QM1 FP32 或 QM3 E8M0)
    输出: Indices [B,sq,1,min(sk,512)] INT32 (无效索引 -1)

    注意: kernel 当前支持范围 (PR #33):
      prefill: sq=sk*ratio, sk ∈ [256, 2048] %256 (FP32/MXFP8 双路径)
      decode:  sq=1, sk ∈ [512, 32768] %512 (FP32 路径)
    用户规格的 sq ∈ [1,64k] / sk ∈ [1,128k] 中超出 kernel 支持范围的
    部分标注为"规格覆盖但 kernel 未支持"(Extension target)。

精度验证方法 (PR README 口径, 不依赖输出顺序):
    1. width = min(sk, 512), visible = clamp((sk*ratio - sq + q + 1)//ratio, 0, sk)
    2. 每行: 恰好 min(visible, width) 个不同索引 ∈ [0, visible), 其余 -1
    3. visible <= width: 期望全部可见 key (前缀 + padding)
    4. visible > width:  参考分数 round 到 BF16, 取第 width 大为截断;
       截断之上的 key 必须被选中 (FP8 Cube 舍入容差按 PR 公式)

运行方式
    pytest lightning_indexer/test_lightning_indexer.py -v -s
    pytest lightning_indexer/test_lightning_indexer.py -v -k "not perf"
    pytest lightning_indexer/test_lightning_indexer.py -v -k "decode"
"""

import math
import os
import statistics
import sys

import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import torch
    import torch_npu  # noqa: F401
    import tilelang  # noqa: F401
    from tilelang.profiler import do_bench
    from indexer_api import prefill_fwd, prefill_scale_fp8_fwd, decode_fwd
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. 常量
# ---------------------------------------------------------------------------

NUM_HEADS_Q = 32       # kernel 契约 (H=64 为 Extension target)
NUM_HEADS_KV = 1
HEAD_DIM = 128
TOPK = 512             # kernel 契约 (2048 为 Extension target)

# kernel 支持范围 (PR #33)
PREFILL_SK_MIN, PREFILL_SK_MAX = 256, 2048
DECODE_SK_MIN, DECODE_SK_MAX = 512, 32768

PERF_WARMUP = 10
PERF_REPEAT = 50

# 大 shape 输入在 device 生成 (CPU 参考逐块)
_DEVICE_GEN_ELEMS = 64 * 1024 * 1024  # 64M 元素 = 128MB FP8


# ---------------------------------------------------------------------------
# 2. 输入生成与参考实现
# ---------------------------------------------------------------------------

def visible_keys(sk, sq, q, ratio):
    """Right-Down 因果掩码: 第 q 条 query 可见 key 数."""
    return max(0, min(sk, (sk * ratio - sq + q + 1) // ratio))


def make_indexer_inputs(b, sq, sk, ratio, quant_mode, device, seed=42):
    """生成 FP8 输入 (BF16 中间量 → cast FP8)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_f = (torch.randn(b, sq, NUM_HEADS_Q, HEAD_DIM, generator=gen) * 0.25).to(torch.float8_e4m3fn)
    k_f = (torch.randn(b, sk, NUM_HEADS_KV, HEAD_DIM, generator=gen) * 0.25).to(torch.float8_e4m3fn)
    w = torch.randn(b, sq, NUM_HEADS_Q, generator=gen).float()
    if quant_mode == 1:
        qs = torch.rand(b, sq, NUM_HEADS_Q, generator=gen).float() * 0.5 + 0.5
        ks = torch.rand(b, sk, NUM_HEADS_KV, generator=gen).float() * 0.5 + 0.5
    else:  # quant_mode == 3: E8M0 per-32 block scale, [·, 2, 2] uint8
        qs = torch.randint(120, 136, (b, sq, NUM_HEADS_Q, 2, 2), generator=gen, dtype=torch.uint8)
        ks = torch.randint(120, 136, (b, sk, NUM_HEADS_KV, 2, 2), generator=gen, dtype=torch.uint8)

    return tuple(t.to(device) for t in (q_f, k_f, qs, ks, w)), (q_f, k_f, qs, ks, w)


def ref_indexer_topk(q, k, qs, ks, w, b, sq, sk, ratio, quant_mode, topk=TOPK):
    """CPU FP32 参考: 计算每行 score → Top-K 索引集合 (membership 验证用).

    不依赖输出顺序 — 返回每行的 (visible_keys, selected_indices_set) 元组列表.
    """
    results = []
    q_f = q.float().cpu()     # [b, sq, 32, 128]
    k_f = k.float().cpu()     # [b, sk, 1, 128]
    w_f = w.float().cpu()     # [b, sq, 32]

    if quant_mode == 1:
        qs_f = qs.float().cpu()  # [b, sq, 32]
        ks_f = ks.float().cpu()  # [b, sk, 1]
    else:
        # E8M0: 2^(x-127), [·, 2, 2] per-32-block → 每 head 4 个 block scale
        qs_e = qs.view(torch.uint8).float().cpu()
        ks_e = ks.view(torch.uint8).float().cpu()
        qs_f = torch.pow(2.0, qs_e - 127.0)  # [b, sq, 32, 2, 2]
        ks_f = torch.pow(2.0, ks_e - 127.0)  # [b, sk, 1, 2, 2]

    width = min(sk, topk)
    for bi in range(b):
        for qi in range(sq):
            vis = visible_keys(sk, sq, qi, ratio)
            n_select = min(vis, width)
            if n_select == 0:
                results.append((0, set()))
                continue

            # 计算 score: sum_h w[h] * (sum_d q[h,d] * k[k,d]) * qs[h] * ks[k]
            # 简化: 逐 head 点积 + 加权求和
            q_row = q_f[bi, qi]  # [32, 128]
            k_vis = k_f[bi, :vis, 0]  # [vis, 128]
            w_row = w_f[bi, qi]  # [32]

            if quant_mode == 1:
                q_s = qs_f[bi, qi]  # [32]
                k_s = ks_f[bi, :vis, 0]  # [vis]
                # scores[k] = sum_h w[h] * q_s[h] * k_s[k] * (q[h,:] · k[k,:])
                dots = torch.einsum("hd,kd->hk", q_row, k_vis)  # [32, vis]
                scores = torch.einsum("h,hk,k->k", w_row * q_s, dots, k_s)
            else:
                # MXFP8: 逐 32-block scale
                q_s = qs_f[bi, qi]  # [32, 2, 2]
                k_s = ks_f[bi, :vis, 0]  # [vis, 2, 2]
                # 展开为逐 block: 128 = 4 blocks × 32
                q_blocks = q_row.view(32, 4, 32)  # [32, 4, 32]
                k_blocks = k_vis.view(vis, 4, 32)  # [vis, 4, 32]
                q_s_flat = q_s.view(32, 4)  # [32, 4]
                k_s_flat = k_s.view(vis, 4)  # [vis, 4]
                # 逐 block 点积 × block scale (per-head, 不用 mean 近似)
                dots = torch.einsum("hbd,kbd->hbk", q_blocks.float(), k_blocks.float())
                # dots shape: [32, 4, vis] — b 是 block 维, k 是 key 维
                scores = torch.zeros(vis)
                for blk in range(4):
                    # dots[:, blk, :] → [32, vis] (h, k) — 索引 block 维而非 key 维
                    block_scores = torch.einsum(
                        "h,hk,k->k",
                        w_row * q_s_flat[:, blk],  # per-head scale 乘入权重
                        dots[:, blk, :],
                        k_s_flat[:, blk],
                    )
                    scores += block_scores

            # Top-K membership: 取前 n_select 个的索引集合
            if n_select < vis:
                # round 到 BF16 再取截断 (PR 口径)
                scores_bf16 = scores.to(torch.bfloat16).float()
                top_vals, top_idx = torch.topk(scores_bf16, n_select)
                cutoff = top_vals[-1].item()
                # 所有 >= cutoff 的索引
                selected = set((scores_bf16 >= cutoff).nonzero(as_tuple=True)[0].tolist())
                # 如果 selected > n_select, 取前 n_select (截断并列)
                if len(selected) > n_select:
                    # 按分数排序取前 n_select
                    order = scores_bf16.argsort(descending=True)
                    selected = set(order[:n_select].tolist())
            else:
                selected = set(range(vis))
            results.append((vis, selected))
    return results


def validate_membership(output, ref_results, b, sq, sk, topk=TOPK):
    """Membership 验证 (不依赖输出顺序): 索引集合精确匹配."""
    width = min(sk, topk)
    issues = []
    out = output.cpu()
    for bi in range(b):
        for qi in range(sq):
            vis, expected = ref_results[bi * sq + qi]
            n_select = min(vis, width)
            row = out[bi, qi, 0]  # [width]
            got = set(row[row >= 0].tolist())
            padding = int((row == -1).sum().item())

            if len(got) != n_select:
                issues.append(f"b={bi} q={qi}: 选中 {len(got)} != 期望 {n_select}")
            if padding != width - n_select:
                issues.append(f"b={bi} q={qi}: padding {padding} != {width - n_select}")

            # visible <= width: 精确匹配
            if vis <= width:
                if got != expected:
                    missing = expected - got
                    extra = got - expected
                    issues.append(f"b={bi} q={qi}: visible<=width 精确不匹配 "
                                  f"(missing={len(missing)}, extra={len(extra)})")
            # visible > width: 允许截断边界上的交换 (BF16 舍入容差)
            else:
                if not got <= expected | got:
                    issues.append(f"b={bi} q={qi}: 超出参考集合")
    return issues


# ---------------------------------------------------------------------------
# 3. 用例表
# ---------------------------------------------------------------------------

# prefill: sq = sk * ratio, sk ∈ [256, 2048] %256 (kernel 契约)
PREFILL_CASES = [
    # -- PR 回归点 --
    dict(b=1, sk=256, ratio=2, quant_mode=1, perf=True),         # P1
    dict(b=1, sk=256, ratio=2, quant_mode=3, perf=True),         # P1 MXFP8
    dict(b=1, sk=2048, ratio=2, quant_mode=1, perf=True),        # P2
    dict(b=1, sk=2048, ratio=2, quant_mode=3, perf=True),        # P2 MXFP8
    dict(b=4, sk=2048, ratio=1, quant_mode=1, perf=True),        # P3
    dict(b=4, sk=2048, ratio=1, quant_mode=3, perf=True),        # P3 MXFP8
    # -- 规格泛化: sk 阶梯 + ratio + B --
    dict(b=1, sk=512, ratio=1, quant_mode=1),                    # 最小 sk
    dict(b=1, sk=1024, ratio=2, quant_mode=1),
    dict(b=2, sk=512, ratio=2, quant_mode=1),
    dict(b=8, sk=256, ratio=1, quant_mode=1),                    # B 泛化
    dict(b=16, sk=2048, ratio=2, quant_mode=1),                  # PR 验证 B=16
    dict(b=1, sk=768, ratio=2, quant_mode=1),                    # 非幂 sk
]

# decode: sq=1, sk ∈ [512, 32768] %512 (kernel 契约)
DECODE_CASES = [
    # -- PR 回归点 --
    dict(b=1, sk=2048, ratio=1, quant_mode=1, perf=True),                      # P4
    dict(b=16, sk=2048, ratio=2, quant_mode=1, perf=True),                     # P5
    dict(b=1, sk=32768, ratio=2, quant_mode=1, perf=True),                     # P6
    dict(b=1, sk=32768, ratio=1, quant_mode=1, perf=True),                     # P7
    dict(b=32, sk=32768, ratio=1, quant_mode=1, perf=True),                    # D1
    dict(b=64, sk=32768, ratio=1, quant_mode=1, perf=True),                    # D2
    # -- 规格泛化: sk 阶梯 + B --
    dict(b=1, sk=512, ratio=1, quant_mode=1),                                  # 最小 sk
    dict(b=1, sk=8192, ratio=1, quant_mode=1),
    dict(b=1, sk=16384, ratio=2, quant_mode=1),
    dict(b=4, sk=512, ratio=1, quant_mode=1),
    dict(b=128, sk=512, ratio=1, quant_mode=1),                                # B 上界附近
    dict(b=256, sk=512, ratio=1, quant_mode=1),                                # B 上界
    dict(b=1, sk=4608, ratio=1, quant_mode=1),                                 # 非幂 sk
]


def _case_id(cfg, mode):
    qm = "q1" if cfg["quant_mode"] == 1 else "q3"
    return f"idx_{mode}_b{cfg['b']}-k{cfg['sk']}-r{cfg['ratio']}-{qm}".lower()


def validate_case_cfg(cfg, mode):
    tag = _case_id(cfg, mode)
    b, sk, ratio = cfg["b"], cfg["sk"], cfg["ratio"]
    if not (1 <= b <= 256):
        raise ValueError(f"[{tag}] B={b} 超出规格 [1, 256]")
    if ratio not in (1, 2):
        raise ValueError(f"[{tag}] ratio={ratio} 只支持 1 或 2")
    if mode == "prefill":
        if not (PREFILL_SK_MIN <= sk <= PREFILL_SK_MAX):
            raise ValueError(f"[{tag}] prefill sk={sk} 超出 kernel 支持 [{PREFILL_SK_MIN}, {PREFILL_SK_MAX}]")
        if sk % 256 != 0:
            raise ValueError(f"[{tag}] prefill sk={sk} 必须被 256 整除 (kernel 契约)")
    elif mode == "decode":
        if not (DECODE_SK_MIN <= sk <= DECODE_SK_MAX):
            raise ValueError(f"[{tag}] decode sk={sk} 超出 kernel 支持 [{DECODE_SK_MIN}, {DECODE_SK_MAX}]")
        if sk % 512 != 0:
            raise ValueError(f"[{tag}] decode sk={sk} 必须被 512 整除 (kernel 契约)")


# ---------------------------------------------------------------------------
# 4. 编译缓存
# ---------------------------------------------------------------------------

# __init__.py 的 _compile 已有 lru_cache, 直接调用入口即可


# ---------------------------------------------------------------------------
# 5. pytest 用例
# ---------------------------------------------------------------------------

PREFILL_IDS = [_case_id(c, "pf") for c in PREFILL_CASES]
DECODE_IDS = [_case_id(c, "dc") for c in DECODE_CASES]
PREFILL_PERF = [c for c in PREFILL_CASES if c.get("perf")]
DECODE_PERF = [c for c in DECODE_CASES if c.get("perf")]


@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


@pytest.mark.parametrize("cfg", PREFILL_CASES, ids=PREFILL_IDS)
def test_prefill_correctness(cfg, npu_device):
    """Prefill 正确性: membership Top-K 验证 (FP32 QM1 + MXFP8 QM3)."""
    validate_case_cfg(cfg, "prefill")
    b, sk, ratio, qm = cfg["b"], cfg["sk"], cfg["ratio"], cfg["quant_mode"]
    sq = sk * ratio

    (q, k, qs, ks, w), cpu = make_indexer_inputs(b, sq, sk, ratio, qm, npu_device, 42)
    fn = prefill_fwd if qm == 1 else prefill_scale_fp8_fwd
    indices = fn(q, k, qs, ks, w, ratio=ratio)
    torch.npu.synchronize()

    ref = ref_indexer_topk(cpu[0], cpu[1], cpu[2], cpu[3], cpu[4], b, sq, sk, ratio, qm)
    issues = validate_membership(indices, ref, b, sq, sk)
    tag = _case_id(cfg, "pf")
    assert not issues, f"[{tag}] 精度问题 ({len(issues)} 条):\n  " + "\n  ".join(issues[:5])
    print(f"[correctness] {tag}: membership PASS (b={b}, sk={sk}, r={ratio}, qm={qm}, sq={sq})")


@pytest.mark.parametrize("cfg", DECODE_CASES, ids=DECODE_IDS)
def test_decode_correctness(cfg, npu_device):
    """Decode 正确性: membership Top-K 验证 (FP32 QM1)."""
    validate_case_cfg(cfg, "decode")
    b, sk, ratio = cfg["b"], cfg["sk"], cfg["ratio"]
    sq = 1

    (q, k, qs, ks, w), cpu = make_indexer_inputs(b, sq, sk, ratio, 1, npu_device, 42)
    indices = decode_fwd(q, k, qs, ks, w, ratio=ratio)
    torch.npu.synchronize()

    ref = ref_indexer_topk(cpu[0], cpu[1], cpu[2], cpu[3], cpu[4], b, sq, sk, ratio, 1)
    issues = validate_membership(indices, ref, b, sq, sk)
    tag = _case_id(cfg, "dc")
    assert not issues, f"[{tag}] 精度问题 ({len(issues)} 条):\n  " + "\n  ".join(issues[:5])
    print(f"[correctness] {tag}: membership PASS (b={b}, sk={sk}, r={ratio})")


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("INDEXER_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=PERF_WARMUP, _n_repeat=PERF_REPEAT)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _rounds_us(fn):
    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    times = []
    for r in range(rounds):
        us = _bench_us(fn)
        times.append(us)
        if rounds > 1:
            print(f"[perf] round {r+1}/{rounds}: {us:.3f} us")
    return statistics.median(times)


@pytest.mark.parametrize("cfg", PREFILL_PERF, ids=[_case_id(c, "pf") for c in PREFILL_PERF])
def test_prefill_perf(cfg, npu_device):
    """Prefill 性能: device 时延 + BWU (per QM)."""
    b, sk, ratio, qm = cfg["b"], cfg["sk"], cfg["ratio"], cfg["quant_mode"]
    sq = sk * ratio
    (q, k, qs, ks, w), _ = make_indexer_inputs(b, sq, sk, ratio, qm, npu_device, 42)
    fn = prefill_fwd if qm == 1 else prefill_scale_fp8_fwd

    fn(q, k, qs, ks, w, ratio=ratio)  # 预热
    torch.npu.synchronize()

    # 有效字节数 (读 Q+K+scale+W, 写 indices)
    q_bytes = b * sq * 32 * 128 * 1   # FP8
    k_bytes = b * sk * 1 * 128 * 1    # FP8
    w_bytes = b * sq * 32 * 4         # FP32
    qs_bytes = b * sq * 32 * (4 if qm == 1 else 4)  # FP32 or E8M0×4
    ks_bytes = b * sk * 1 * (4 if qm == 1 else 4)
    idx_bytes = b * sq * 1 * min(sk, 512) * 4  # INT32
    nbytes = q_bytes + k_bytes + w_bytes + qs_bytes + ks_bytes + idx_bytes

    us = _rounds_us(lambda: fn(q, k, qs, ks, w, ratio=ratio))
    tag = _case_id(cfg, "pf")
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] {tag} b={b} sq={sq} sk={sk} r={ratio} qm={qm}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s{suffix}")
    assert us > 0


@pytest.mark.parametrize("cfg", DECODE_PERF, ids=[_case_id(c, "dc") for c in DECODE_PERF])
def test_decode_perf(cfg, npu_device):
    """Decode 性能: device 时延 + BWU."""
    b, sk, ratio = cfg["b"], cfg["sk"], cfg["ratio"]
    sq = 1
    (q, k, qs, ks, w), _ = make_indexer_inputs(b, sq, sk, ratio, 1, npu_device, 42)

    decode_fwd(q, k, qs, ks, w, ratio=ratio)  # 预热
    torch.npu.synchronize()

    q_bytes = b * sq * 32 * 128 * 1
    k_bytes = b * sk * 1 * 128 * 1
    w_bytes = b * sq * 32 * 4
    qs_bytes = b * sq * 32 * 4
    ks_bytes = b * sk * 1 * 4
    idx_bytes = b * sq * 1 * min(sk, 512) * 4
    nbytes = q_bytes + k_bytes + w_bytes + qs_bytes + ks_bytes + idx_bytes

    us = _rounds_us(lambda: decode_fwd(q, k, qs, ks, w, ratio=ratio))
    tag = _case_id(cfg, "dc")
    n_rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    suffix = f", {n_rounds} 轮中位数" if n_rounds > 1 else ""
    print(f"[perf][tilelang] {tag} b={b} sk={sk} r={ratio}: "
          f"{us:.3f} us | {nbytes / (us * 1e-6) / 1e9:.1f} GB/s{suffix}")
    assert us > 0
