# -*- coding: utf-8 -*-
"""ops sparse_flash_mla 合法参数组合探测器 (子进程隔离).

用途: 定位 MLA 基准调用触发 aicore 异常 (507015) 的参数根源。
背景: 官方 paramset 的 CSA 场景只用 cmp_topk(K)=512 且 cmp_ratio=4;
      我们的基准用 K=T(2048~8192) + cmp_ratio=1, 官方从未覆盖, 需实测确认。

探测矩阵 (TND, 小 shape Sq=16 / Skv=2048 / ori 占位 128, 镜像官方 CSA 结构):
    K (cmp_topk)      ∈ {512, 2048, 8192}
    cmp_ratio         ∈ {1, 4}
    cmp_mask_mode     ∈ {0, 3}
    (cmp_topk_length  在 mask=0 时必传全 K; mask=3 时不传)
    (cmp_residual_kv  在 ratio!=1 时传 [0], ratio=1 时不传)
每个组合在独立子进程运行 (aicore 异常会损坏设备状态, 隔离后不影响后续组合)。

用法:
    python mla/ops_probe.py                # 全矩阵 (18 组合)
    python mla/ops_probe.py --quick        # 只测 K=512/2048 x ratio=1/4 (4 组合)
输出: 每组合 PASS / FAIL(错误摘要) 汇总表, 以及结论建议。
"""

import argparse
import os
import subprocess
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

KS = (512, 2048, 8192)
RATIOS = (1, 4)
MASKS = (0, 3)

QUICK_SET = ((512, 1), (512, 4), (2048, 1), (2048, 4))


def _run_one(k, ratio, mask_mode):
    """在子进程中运行单个组合, 返回 (ok, 摘要)."""
    cmd = [sys.executable, os.path.abspath(__file__),
           "--worker", "--k", str(k), "--ratio", str(ratio), "--mask", str(mask_mode)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                          cwd=_THIS_DIR)
    out = (proc.stdout + proc.stderr).strip()
    if proc.returncode == 0 and "[probe] PASS" in out:
        return True, "PASS"
    lines = [ln for ln in out.splitlines() if ln.strip()]
    tail = lines[-3:] if lines else ["(no output)"]
    return False, " | ".join(ln[:160] for ln in tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="只测 4 个关键组合")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--k", type=int, default=512)
    parser.add_argument("--ratio", type=int, default=1)
    parser.add_argument("--mask", type=int, default=0)
    args = parser.parse_args()

    if args.worker:
        _worker(args.k, args.ratio, args.mask)
        return

    combos = QUICK_SET if args.quick else [(k, r, m) for k in KS for r in RATIOS for m in MASKS]
    print(f"[probe] 组合总数: {len(combos)} (子进程隔离, 单组合超时 300s)")
    results = []
    for k, ratio, mask in combos:
        ok, summary = _run_one(k, ratio, mask)
        results.append((k, ratio, mask, ok, summary))
        status = "PASS" if ok else "FAIL"
        print(f"[probe] K={k:<5} ratio={ratio}  cmp_mask={mask}  -> {status}"
              + ("" if ok else f"  {summary}"))
        sys.stdout.flush()

    print("\n[probe] ==== 汇总 ====")
    passed = [(k, r, m) for k, r, m, ok, _ in results if ok]
    print(f"PASS 组合: {passed if passed else '无'}")
    k_ok = sorted({k for k, _, _, ok, _ in results if ok})
    ratio_ok = sorted({r for _, r, _, ok, _ in results if ok})
    mask_ok = sorted({m for _, _, m, ok, _ in results if ok})
    print(f"可用 K: {k_ok} | 可用 ratio: {ratio_ok} | 可用 cmp_mask: {mask_ok}")
    if passed:
        print("[probe] 建议: baseline 选用 PASS 组合中最贴近对接口径的参数 (优先"
              " K=T 且 ratio=1 且 mask=0; 不可用时降级 K=512 / 官方 ratio=4+mask=3)")
    else:
        print("[probe] 全部失败: 请把上方 FAIL 摘要 (含错误码) 反馈")


def _worker(k, ratio, mask_mode):
    """单组合 worker: 独立进程内构造输入 + metadata + 主算子."""
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    device = torch.device("npu", 0)

    from example_prefill import NUM_HEADS, HEAD_DIM, SM_SCALE, make_prefill_inputs, make_sink
    import importlib
    ops = importlib.import_module("cann_ops_transformer.ops")

    seq_len, kv_len, ori_len = 16, 2048, 128
    index_width = k  # indices 末维 = cmp_topk = K

    q, kv, indices, _ = make_prefill_inputs(seq_len, kv_len, index_width)
    q, kv, indices = (t.to(device) for t in (q, kv, indices))
    g = torch.Generator().manual_seed(20260808)
    ori_kv = (torch.randn(ori_len, 1, HEAD_DIM, generator=g, dtype=torch.bfloat16) * 0.1).to(device)
    sink = make_sink(enabled=True).to(device)

    cu_q = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    cu_ori = torch.tensor([0, ori_len], dtype=torch.int32, device=device)
    cu_cmp = torch.tensor([0, kv_len], dtype=torch.int32, device=device)
    cmp_topk_length = (
        torch.full((seq_len, 1), index_width, dtype=torch.int32, device=device)
        if mask_mode == 0 else None
    )
    cmp_residual = (
        torch.zeros(1, dtype=torch.int32, device=device) if ratio != 1 else None
    )

    metadata = ops.sparse_flash_mla_metadata(
        NUM_HEADS, 1, HEAD_DIM,
        cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_ori, cu_seqlens_cmp_kv=cu_cmp,
        cmp_topk_length=cmp_topk_length, cmp_residual_kv=cmp_residual,
        max_seqlen_q=seq_len, max_seqlen_ori_kv=ori_len, max_seqlen_cmp_kv=kv_len,
        ori_topk=0, cmp_topk=index_width, cmp_ratio=ratio,
        ori_mask_mode=4, cmp_mask_mode=mask_mode,
        ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="TND",
        has_ori_kv=True, has_cmp_kv=True,
    )
    out, _ = ops.sparse_flash_mla(
        q, ori_kv=ori_kv, cmp_kv=kv, cmp_sparse_indices=indices,
        cmp_topk_length=cmp_topk_length, cmp_residual_kv=cmp_residual,
        cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_ori, cu_seqlens_cmp_kv=cu_cmp,
        sinks=sink, metadata=metadata,
        softmax_scale=SM_SCALE, cmp_ratio=ratio,
        ori_mask_mode=4, cmp_mask_mode=mask_mode,
        ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="TND",
        return_softmax_lse=False,
    )
    torch.npu.synchronize()
    assert out.shape == q.shape and out.dtype == q.dtype
    print(f"[probe] PASS K={k} ratio={ratio} mask={mask_mode} out={tuple(out.shape)}")


if __name__ == "__main__":
    main()
