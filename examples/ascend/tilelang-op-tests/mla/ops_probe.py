# -*- coding: utf-8 -*-
"""ops sparse_flash_mla 合法参数组合探测器 (子进程隔离, v2).

用途: 定位 MLA 基准调用触发 aicore 异常 (507015 / retCode=0x26) 的参数根源。
v1 结论: K∈{512,2048,8192} × ratio∈{1,4} × mask∈{0,3} 全部失败 (含官方同款
K=512/ratio=4/mask=3), 说明问题不在 K/ratio/mask, 而在输入构造语义 ——
官方 CSA 的 cmp_kv 是"压缩后" KV (长度 = 压缩前/ratio + residual, 如官方
csa_g128_test_prefill_TND: 38 = 9*4 + 2), 且 indices 值域 [0, cmp_len)、
有效索引前缀 + 尾部 -1。

v2 探测组合 (TND, 每组合独立子进程):
    official   : 逐数值复刻官方 csa_g128_test_prefill_TND (S1=16, S_ori=38,
                 S_cmp=9, K=512, ratio=4, mask=3, residual=2, indices 按官方
                 mask=3 公式生成) —— 验证环境/算子本身可用
    scaled     : official 放大 (S_ori=2048, S_cmp=512, ratio=4, residual=0) ——
                 验证大 shape 下压缩语义可用
    fullkv     : 我们基准语义 (cmp_kv = 全量 KV Skv=2048, ori 占位 128,
                 ratio=1, mask=0, topk_length=fullK, indices randint+::32 -1),
                 K ∈ {512, 2048, 8192} —— 验证全量 cmp + 大 K 可用性

用法:
    python mla/ops_probe.py
    python mla/ops_probe.py --worker --mode official ...   (内部使用)
"""

import argparse
import math
import os
import subprocess
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

COMBOS = [
    # scaled 压缩语义 + 大 K (K=T 对齐 tilelang 计算量; cmp_len=K, ori=4K)
    ("scaled", 2048),
    ("scaled", 8192),
    # fullkv 变量隔离: mask=3 + 官方公式 indices (ratio=1, cmp=全量 2048)
    ("fullkv_mask3", 512),
    # fullkv 变量隔离: mask=0 + 前缀有效/尾部-1 indices (ratio=1, cmp=全量 2048)
    ("fullkv_idx", 512),
]


def _run_one(mode, k):
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--mode", mode, "--k", str(k)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=_THIS_DIR)
    out = (proc.stdout + proc.stderr).strip()
    if proc.returncode == 0 and "[probe] PASS" in out:
        return True, "PASS"
    lines = [ln for ln in out.splitlines() if ln.strip()]
    tail = lines[-3:] if lines else ["(no output)"]
    return False, " | ".join(ln[:150] for ln in tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=["official", "scaled", "fullkv", "fullkv_mask3", "fullkv_idx"], default="official")
    parser.add_argument("--k", type=int, default=512)
    args = parser.parse_args()

    if args.worker:
        _worker(args.mode, args.k)
        return

    print(f"[probe] 组合总数: {len(COMBOS)} (子进程隔离, 单组合超时 300s)")
    results = []
    for mode, k in COMBOS:
        ok, summary = _run_one(mode, k)
        results.append((mode, k, ok))
        status = "PASS" if ok else "FAIL"
        print(f"[probe] mode={mode:<8} K={k:<5} -> {status}" + ("" if ok else f"  {summary}"))
        sys.stdout.flush()

    print("\n[probe] ==== 汇总 ====")
    for mode, k, ok in results:
        print(f"  {mode:<8} K={k:<5} {'PASS' if ok else 'FAIL'}")
    passed = [(m, k) for m, k, ok in results if ok]
    if not passed:
        print("[probe] 全部失败: official 也 FAIL 说明环境/算子版本问题 (镜像官方用例都跑不通),")
        print("        需检查 CANN 9.3.0.B060 的 sparse_flash_mla 是否在此卡型可用;")
        print("        否则是构造语义问题, 请把 FAIL 摘要反馈")
    else:
        print(f"[probe] PASS: {passed}")


def _gen_official_indices(s1, n2, k, s_ori, s_cmp, ratio, residual):
    """镜像官方 gen_sparse_indices_tnd 的 mask=3 'full' 模式.

    valid_s2_max(i) = floor((restore(s_cmp,ratio,residual) - s1 + i + 1) / ratio);
    每行前 valid 个填 randperm(valid), 尾部 -1。
    """
    pre_len = s_cmp * ratio + residual  # restore_cmp_kv_length
    indices = torch_full((s1, n2, k), -1)
    for i in range(s1):
        valid = max(0, min(math.floor((pre_len - s1 + i + 1) / ratio), s_cmp))
        if valid == 0:
            continue
        perm = torch_randperm(valid)
        take = min(valid, k)
        indices[i, 0, :take] = perm[:take]
    return indices


def torch_full(shape, value):
    import torch

    return torch.full(shape, value, dtype=torch.int32)


def torch_randperm(n):
    import torch

    return torch.randperm(n).to(torch.int32)


def _worker(mode, k):
    """单组合 worker: 独立进程内构造输入 + metadata + 主算子."""
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    device = torch.device("npu", 0)

    from example_prefill import NUM_HEADS, HEAD_DIM, SM_SCALE, make_prefill_inputs, make_sink
    import importlib

    ops = importlib.import_module("cann_ops_transformer.ops")

    g = torch.Generator().manual_seed(20260808)

    if mode == "official":
        # 官方 csa_g128_test_prefill_TND 逐数值复刻
        s1, s_ori, s_cmp = 16, 38, 9
        ratio, mask = 4, 3
        residual = torch.tensor([2], dtype=torch.int32, device=device)
        q = torch.randn(s1, NUM_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        ori_kv = torch.randn(s_ori, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        cmp_kv = torch.randn(s_cmp, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        indices = _gen_official_indices(s1, 1, k, s_ori, s_cmp, ratio, 2).to(device)
        cmp_topk_length = None
    elif mode == "scaled":
        # 压缩语义: cmp_len=K (压缩后), ori=4K (压缩前), K 即索引容量
        s1, s_ori, s_cmp = 16, 4 * k, k
        ratio, mask = 4, 3
        residual = torch.tensor([0], dtype=torch.int32, device=device)
        q = torch.randn(s1, NUM_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        ori_kv = torch.randn(s_ori, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        cmp_kv = torch.randn(s_cmp, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        indices = _gen_official_indices(s1, 1, k, s_ori, s_cmp, ratio, 0).to(device)
        cmp_topk_length = None
    elif mode == "fullkv_mask3":
        # fullkv 但换 mask=3 + 官方公式 indices (隔离 mask 变量; ratio=1, cmp=全量)
        s1, s_ori, s_cmp = 16, 128, 2048
        ratio, mask = 1, 3
        residual = None
        q = torch.randn(s1, NUM_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        ori_kv = torch.randn(s_ori, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        cmp_kv = torch.randn(s_cmp, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        indices = _gen_official_indices(s1, 1, k, s_ori, s_cmp, ratio, 0).to(device)
        cmp_topk_length = None
    elif mode == "fullkv_idx":
        # fullkv 但 indices 前缀有效/尾部 -1 (隔离 indices 分布; ratio=1, mask=0)
        s1, s_ori, s_cmp = 16, 128, 2048
        ratio, mask = 1, 0
        residual = None
        q = torch.randn(s1, NUM_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        ori_kv = torch.randn(s_ori, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        cmp_kv = torch.randn(s_cmp, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        indices = torch_full((s1, 1, k), -1)
        take = min(s_cmp, k)
        for i in range(s1):
            indices[i, 0, :take] = torch_randperm(take)[:take]
        indices = indices.to(device)
        cmp_topk_length = torch.full((s1, 1), k, dtype=torch.int32, device=device)
    else:  # fullkv: 我们基准语义 (cmp_kv = 全量 KV, ratio=1, mask=0, randint+::32 -1)
        s1, s_ori, s_cmp = 16, 128, 2048
        ratio, mask = 1, 0
        residual = None
        q, cmp_kv, indices, _ = make_prefill_inputs(s1, s_cmp, k)
        ori_kv = torch.randn(s_ori, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16)
        cmp_topk_length = torch.full((s1, 1), k, dtype=torch.int32, device=device)

    q = q.to(device)
    ori_kv = ori_kv.to(device)
    cmp_kv = cmp_kv.to(device)
    if isinstance(indices, torch.Tensor) and indices.device.type == "cpu":
        indices = indices.to(device)
    sink = make_sink(enabled=True).to(device)

    cu_q = torch.tensor([0, s1], dtype=torch.int32, device=device)
    cu_ori = torch.tensor([0, s_ori], dtype=torch.int32, device=device)
    cu_cmp = torch.tensor([0, cmp_kv.shape[0]], dtype=torch.int32, device=device)

    metadata = ops.sparse_flash_mla_metadata(
        NUM_HEADS, 1, HEAD_DIM,
        cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_ori, cu_seqlens_cmp_kv=cu_cmp,
        cmp_topk_length=cmp_topk_length, cmp_residual_kv=residual,
        max_seqlen_q=s1, max_seqlen_ori_kv=s_ori, max_seqlen_cmp_kv=cmp_kv.shape[0],
        ori_topk=0, cmp_topk=k, cmp_ratio=ratio,
        ori_mask_mode=4, cmp_mask_mode=mask,
        ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="TND",
        has_ori_kv=True, has_cmp_kv=True,
    )
    out, _ = ops.sparse_flash_mla(
        q, ori_kv=ori_kv, cmp_kv=cmp_kv, cmp_sparse_indices=indices,
        cmp_topk_length=cmp_topk_length, cmp_residual_kv=residual,
        cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_ori, cu_seqlens_cmp_kv=cu_cmp,
        sinks=sink, metadata=metadata,
        softmax_scale=SM_SCALE, cmp_ratio=ratio,
        ori_mask_mode=4, cmp_mask_mode=mask,
        ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="TND",
        return_softmax_lse=False,
    )
    torch.npu.synchronize()
    assert out.shape == q.shape and out.dtype == q.dtype
    print(f"[probe] PASS mode={mode} K={k} out={tuple(out.shape)}")


if __name__ == "__main__":
    main()
