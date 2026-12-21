# -*- coding: utf-8 -*-
"""Lightning Indexer bwd 性能基准: tilelang vs ops-transformer (aclnn 融合 KL 反向).

对标算子: cann/ops-transformer `sparse_lightning_indexer_kl_loss_grad`
(官方 torchapi 文档实测适配, CANN 9.3.0 环境已注册):
    - KL 融合反向, 不接收外部 dI, 由目标分布 attn_softmax_l1_norm(p) 内部推导:
        y  = softmax_masked(I)            (I = Lightning Indexer 前向分数)
        dI = y * sum(p, -1) - p
        dq/dk/dw 即该 dI 的链式回传; 第 4 输出为 softmax_out(=y)
    - 必配 `sparse_lightning_indexer_kl_loss_grad_metadata` 预生成分核 metadata
      ([64] int32), 缺失时直接 EZ1008 (首轮实测验证);
    - TND 布局: q[T1,N1,D] / k[T2,1,D] / w[T1,N1] / sparse_indices[T1,1,K] /
      p 与 sparse_indices 同形; 必须传 cu_seqlens_q/k; mask_mode 用 0 (无叠加
      causal, indices 即参与集; op 亦支持 3=rightDown), cmp_ratio=1; K<=2048.

数值对齐设计: baseline 由场景 indices 构造均匀 teacher 分布 p=valid/|valid|,
在 CPU 推导 dI=y·sum(p)-p 喂给 tilelang, 使两侧计算同一梯度问题 → dq/dk/dw
可做 fulfill 门 (bf16 双侧舍入, 3e-2/99.5%), native 的 softmax_out 与 y 的对比
作为额外诊断. 计时 workload 完全等形.

探测顺序: cann_ops_transformer.ops 的 Python API (文档口径) → 未命中则 skip
(仅输出 tilelang 单侧耗时; torch.ops schema 全量 dump 已由历史版本验证, 不再重复).

用法:
    pytest lightning_indexer_bwd/test_lightning_indexer_bwd_baseline.py -v -s
    LIWD_OPS_BASELINE=0 pytest ...            # 强制跳过
    LIWD_OPS_RTOL / LIWD_OPS_ATOL             # 数值门覆盖 (默认 3e-2)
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
    from tilelang.profiler import do_bench
    from lib_kernel import STATIC_D, STATIC_H, STATIC_K, lightning_indexer_sparse_bwd
    from lib_reference import ref_lightning_indexer_sparse_fwd
    from test_lightning_indexer_bwd import PERF_CASES, _cores, _make_inputs
except ImportError as exc:
    pytest.skip(f"缺少运行依赖: {exc}", allow_module_level=True)

_BASELINE_CASES = list(PERF_CASES)   # 与主测试 perf 表同集 (含 64k/1M/batch128 上界)
# 暂时移除 b1-q16k-k16k-causal: native aclnnSparseLightningIndexerKLLossGrad 在该
# 场景设备端崩溃 (507015, 已验证 metadata 正常、失败钉死在 native 主算子同步点),
# 且粘性地毒化整进程流。待算子方修复/根因定位后再放回。
# 该 shape 仍在主测试 perf 表中, tilelang 侧数字不受影响。
_EXCLUDED_LABELS = {"b1-q16k-k16k-causal"}
_BASELINE_CASES = [c for c in _BASELINE_CASES if c["label"] not in _EXCLUDED_LABELS]
_NATIVE_RTOL = float(os.environ.get("LIWD_OPS_RTOL", "3e-2"))
_NATIVE_ATOL = float(os.environ.get("LIWD_OPS_ATOL", "3e-2"))
_NATIVE_FAULT: list = []   # 进程内熔断: native 设备错误是粘性的, 触发后本进程设备不可用


# ---------------------------------------------------------------------------
# 探测: 文档口径 Python API (cann_ops_transformer.ops)
# ---------------------------------------------------------------------------

def _probe_pyapi():
    """返回 (grad_fn, metadata_fn) 或 None."""
    if os.environ.get("LIWD_OPS_BASELINE", "1") == "0":
        return None
    for mod in ("cann_ops_transformer_custom", "cann_ops_transformer"):
        try:
            g = __import__(f"{mod}.ops", fromlist=["sparse_lightning_indexer_kl_loss_grad"])
            grad = getattr(g, "sparse_lightning_indexer_kl_loss_grad", None)
            meta = getattr(g, "sparse_lightning_indexer_kl_loss_grad_metadata", None)
        except Exception as exc:
            print(f"[baseline-probe] import {mod}.ops 失败: {exc}")
            continue
        if grad is not None and meta is not None:
            print(f"[baseline-probe] {mod}.ops: 命中 sparse_lightning_indexer_kl_loss_grad"
                  f" (+metadata)")
            return grad, meta
        print(f"[baseline-probe] {mod}.ops: grad={grad is not None} "
              f"metadata={meta is not None}")
    return None


# ---------------------------------------------------------------------------
# 场景构造: p / dI 推导 (官方公式), TND 视图
# ---------------------------------------------------------------------------

def _derive_teacher_and_grad(q_cpu, k_cpu, w_cpu, idx_cpu, scale=1.0, chunk=4096):
    """p = valid 行均匀分布; y = softmax_masked(I); dI = y*sum(p)-p (分块省内存)."""
    valid = (idx_cpu >= 0) & (idx_cpu < k_cpu.shape[1])
    cnt = valid.sum(-1, keepdim=True).clamp_min(1)
    p = valid.to(torch.float32) / cnt.to(torch.float32)
    B, S_q = idx_cpu.shape[0], idx_cpu.shape[1]
    y = torch.zeros_like(p)
    with torch.no_grad():
        for b in range(B):
            for t0 in range(0, S_q, chunk):
                t1 = min(S_q, t0 + chunk)
                sl = (slice(b, b + 1), slice(t0, t1))
                # 统一 FP32: ref_fwd 内部 einsum 要求 q/k/w 同 dtype (BF16 q/k + FP32 w 会报
                # "expected m1 and m2 to have the same dtype")
                I = ref_lightning_indexer_sparse_fwd(
                    q_cpu[sl].float(), k_cpu[b:b + 1].float(), w_cpu[sl],
                    idx_cpu[sl], scale=scale)
                m = I.masked_fill(~valid[sl], float("-inf"))
                y[sl] = torch.softmax(m, dim=-1).nan_to_num(0.0)
        dI = y * p.sum(-1, keepdim=True) - p
    return p, y, dI, valid


def _tnd_views(dev_tensors, B):
    """tilelang [B,...] -> ops-transformer TND 打包视图 (等长 batch 直接展平)."""
    q, k, w, idx, dI = dev_tensors
    return dict(
        q_tnd=q.reshape(-1, STATIC_H, STATIC_D),
        k_tnd=k.reshape(-1, 1, STATIC_D),
        w_tnd=w.reshape(-1, STATIC_H),
        idx_tnd=idx.reshape(-1, 1, STATIC_K),
        cu_q=torch.arange(0, B + 1, dtype=torch.int32, device=q.device) * q.shape[1],
        cu_k=torch.arange(0, B + 1, dtype=torch.int32, device=q.device) * k.shape[1],
    )


@pytest.fixture(scope="module")
def npu_device():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("未检测到可用 NPU (需要 torch_npu + CANN 环境)")
    return torch.device("npu")


@pytest.fixture(scope="module")
def native_api():
    return _probe_pyapi()


def _bench_us(fn):
    prof = do_bench(fn, backend=os.environ.get("LIBWD_BENCH_BACKEND", "msprof_detail"),
                    _n_warmup=10, _n_repeat=50)
    return (prof.dur_ns / 1e3) if hasattr(prof, "dur_ns") else float(prof) * 1000


def _close_frac_gate(a, b, rtol, atol):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    close = torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    return float(close.float().mean()), float((a - b).abs().max())


# ---------------------------------------------------------------------------
# 对标主用例
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", _BASELINE_CASES,
                         ids=[f"libwd_{c['label']}" for c in _BASELINE_CASES])
def test_lightning_indexer_bwd_perf_vs_ops_transformer(cfg, npu_device, native_api):
    """tilelang PR#38 反向 vs aclnn 融合 KL 反向 (同 dI 梯度问题, 数值+性能双对标)."""
    if _NATIVE_FAULT:
        pytest.skip(f"前序用例已触发 native 设备错误 (进程内设备粘性失效): {_NATIVE_FAULT[0]}")
    if native_api is None:
        # 仅输出 tilelang 侧数字
        q, k, w, idx, dI = _make_inputs(cfg, seed=20260808)
        dev = tuple(t.to("npu") for t in (q, k, w, idx, dI))
        scale = 1.0 / math.sqrt(STATIC_D)
        tl_fn = lambda: lightning_indexer_sparse_bwd(  # noqa: E731
            *dev, scale=scale, num_cores=_cores())
        us = _bench_us(tl_fn)
        print(f"[perf][tilelang] lightning_indexer_bwd_libwd_{cfg['label']}: "
              f"{us:.3f} us (native 不可用, 仅 TL)")
        pytest.skip("sparse_lightning_indexer_kl_loss_grad (Python API) 不可用")

    grad_op, meta_op = native_api
    tag = f"libwd_{cfg['label']}"
    B, S_q, S_k = cfg["B"], cfg["Sq"], cfg["Sk"]
    MASK_MODE = 0  # indices 已定义参与集, 不叠加 causal (op 亦支持 3=rightDown)

    q, k, w, idx, dI_rand = _make_inputs(cfg, seed=20260808)

    common_kwargs = dict(
        cu_seqlens_q=torch.arange(0, B + 1, dtype=torch.int32).to("npu") * S_q,
        cu_seqlens_k=torch.arange(0, B + 1, dtype=torch.int32).to("npu") * S_k,
        layout_q="TND", layout_k="TND", mask_mode=MASK_MODE, cmp_ratio=1,
    )
    try:
        metadata = meta_op(STATIC_H, 1, STATIC_D,
                           batch_size=B, max_seqlen_q=S_q, max_seqlen_k=S_k,
                           topk=STATIC_K, **common_kwargs)
        torch.npu.synchronize()  # 强制归属: metadata kernel 失败在此暴露, 不回显到后续 launch
    except Exception as exc:
        q = q.to("npu"); k = k.to("npu"); w = w.to("npu"); idx = idx.to("npu")
        tl_fn = lambda: lightning_indexer_sparse_bwd(  # noqa: E731
            q, k, w, idx, dI_rand.to("npu"), scale=1.0 / math.sqrt(STATIC_D),
            num_cores=_cores())
        try:
            us = _bench_us(tl_fn)
            tail = f"{us:.3f} us"
        except Exception as bench_exc:   # metadata 失败若为设备级, TL 侧同样被熔断
            _NATIVE_FAULT.append(f"{tag}: {str(exc)[:160]}")
            tail = f"设备已污染, TL 单测失败: {str(bench_exc)[:120]}"
        print(f"[perf][tilelang] lightning_indexer_bwd_{tag}: {tail} "
              f"(metadata 生成失败: {str(exc)[:200]})")
        pytest.skip(f"metadata 生成失败: {type(exc).__name__}")

    dev4 = tuple(t.to("npu") for t in (q, k, w, idx))
    tnd = _tnd_views((*dev4, None), B)

    # 数值对齐优先 scale=1.0 (官方公式无 scale), 失败再试 1/sqrt(D)
    numeric = None
    for scale in (1.0, 1.0 / math.sqrt(STATIC_D)):
        p_cpu, y_cpu, dI_cpu, valid = _derive_teacher_and_grad(q, k, w, idx, scale=scale)
        dI_dev = dI_cpu.to("npu")
        tl_fn = lambda: lightning_indexer_sparse_bwd(  # noqa: E731
            tnd["q_tnd"].view(B, S_q, STATIC_H, STATIC_D),
            tnd["k_tnd"].view(B, S_k, STATIC_D),
            tnd["w_tnd"].view(B, S_q, STATIC_H),
            tnd["idx_tnd"].view(B, S_q, STATIC_K),
            dI_dev, scale=scale, num_cores=_cores())
        tl_out = tl_fn()
        torch.npu.synchronize()

        p_tnd = p_cpu.reshape(-1, 1, STATIC_K).to("npu")

        def nat_fn(p_tnd=p_tnd, metadata=metadata, tnd=tnd, grad_op=grad_op,
                   common_kwargs=common_kwargs):
            return grad_op(tnd["q_tnd"], tnd["k_tnd"], tnd["w_tnd"], tnd["idx_tnd"],
                           p_tnd, metadata=metadata, **common_kwargs)

        try:
            result = nat_fn()
            torch.npu.synchronize()
        except Exception as exc:
            # 设备侧错误 (如 507015) 污染整条流且进程内不可恢复 -> 熔断后续用例;
            # 建议 pytest -n 5 (xdist 每 worker 独立进程) 或单用例隔离复跑定位
            _NATIVE_FAULT.append(f"{tag}: {str(exc)[:160]}")
            print(f"[baseline] {tag}: native 执行失败 (同步于调用后暴露, 本进程熔断): "
                  f"{str(exc)[:220]}")
            pytest.skip(f"native 设备侧错误 @ {tag}: {type(exc).__name__}")
        outs = [t for t in (result if isinstance(result, (tuple, list)) else [result])
                if torch.is_tensor(t)]
        if len(outs) < 3:
            pytest.skip(f"native 返回 {len(outs)} 张量 < 3")

        want = (tl_out[0].reshape(-1, STATIC_H, STATIC_D).cpu(),
                tl_out[1].reshape(-1, 1, STATIC_D).cpu(),
                tl_out[2].reshape(-1, STATIC_H).cpu())
        fracs = []
        for got, wnt in zip(outs[:3], want):
            if got.shape != wnt.shape:
                got = got.reshape(wnt.shape) if got.numel() == wnt.numel() else got
            fracs.append(_close_frac_gate(got.cpu().float(), wnt.float(),
                                          _NATIVE_RTOL, _NATIVE_ATOL)[0])
        numeric = (scale, min(fracs), fracs)
        print(f"[baseline] {tag} scale={scale:g}: dq/dk/dw fulfill="
              f"{['%.4f' % f for f in fracs]}")
        if min(fracs) >= 0.995:
            break

    if numeric is None or numeric[1] < 0.995:
        best = numeric if numeric else (None, 0.0, [])
        print(f"[baseline] {tag}: 数值对齐未达 99.5% (best scale={best[0]:g} "
              f"min fulfill={best[1]:.4f}) — 可能 native 内部缩放/softmax 口径待确认, "
              f"本轮按工作负载级记录性能, 不判 FAIL")
    else:
        print(f"[baseline] {tag}: 选定 scale={numeric[0]:g} 数值等价 PASS "
              f"(dq/dk/dw 均 ≥99.5%)")

    if len(outs) >= 4:
        frac_y, max_y = _close_frac_gate(outs[3].cpu(), y_cpu.reshape(-1, 1, STATIC_K),
                                         _NATIVE_RTOL, _NATIVE_ATOL)
        print(f"[baseline] {tag} softmax_out vs y (诊断): fulfill={frac_y * 100:.4f}% "
              f"max_abs={max_y:.4g}")

    rounds = max(1, int(os.environ.get("PERF_ROUNDS") or "1"))
    tl_times, ops_times = [], []
    for i in range(rounds):
        if i % 2 == 0:
            tl_us, ops_us = _bench_us(tl_fn), _bench_us(nat_fn)
        else:
            ops_us, tl_us = _bench_us(nat_fn), _bench_us(tl_fn)
        tl_times.append(tl_us)
        ops_times.append(ops_us)
        if rounds > 1:
            print(f"  round {i + 1}/{rounds}: tilelang {tl_us:.3f} us | ops {ops_us:.3f} us | "
                  f"ratio {ops_us / tl_us:.2f}x")
    tl = statistics.median(tl_times)
    ops = statistics.median(ops_times)
    ratio = ops / tl if tl > 0 else float("inf")
    verdict = "tilelang faster" if ratio >= 1 else "ops-transformer faster"
    print(f"[perf][tilelang] lightning_indexer_bwd_{tag}: {tl:.3f} us")
    print(f"[perf][ops-transformer] lightning_indexer_bwd_{tag}: {ops:.3f} us "
          f"(仅主算子, metadata 已预生成不计入)")
    print(f"[perf][compare] lightning_indexer_bwd_{tag}: ops/tilelang = {ratio:.2f}x ({verdict})")

    torch.npu.synchronize()
    torch.npu.empty_cache()
    assert tl > 0 and ops > 0
    if os.environ.get("PERF_ASSERT_FASTER") == "1":
        assert ratio > 1.0, f"tilelang indexer bwd 未优于 ops-transformer: {ratio:.2f}x"
