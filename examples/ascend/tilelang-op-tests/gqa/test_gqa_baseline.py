# -*- coding: utf-8 -*-
"""GQA 性能基准: tilelang GQA kernel vs ops-transformer FIA.

对标算子 (ops-transformer, 源码构建安装):
    - attention/fused_infer_attention_score 构建的 FIA V5
      (aclnnFusedInferAttentionScoreV5, 50 参数 ABI, BSND, B=1, KV head=1);
    - 调用方式参照上游 gqa_demo 仓库:
      https://gitcode.com/HelloWorld07-7/gqa_demo 的 tests/compare_gqa_fia.py
      与其 fia_online_build 运行时绑定 (fia_op / ascendc_op / fia_support / opst_support),
      已逐字拷贝到本目录 gqa/fia_online_build/。

依赖
    - 已构建并安装的 FIA vendor: 需 libcust_opapi.so (源码构建, 非 SDK 兜底),
      默认从 OPST_VENDOR_ROOT 读取, 其次 <gqa>/vendors/custom_transformer;
      未安装时用例优雅 skip (提示构建方式), 不影响 gqa/test_gqa.py 主套件。
    - CANN 环境 (ASCEND_HOME_PATH 或 ASCEND_TOOLKIT_HOME), torch/torch_npu,
      tilelang (与主套件相同)。FIA 绑定要求 Ascend950 (dav-3510)。

对标口径 (与上游 compare_gqa_fia.py 一致)
    - 每个基准点跑在独立子进程 (FIA 必须在进程内首次 NPU 操作前进入):
        python gqa/fia_compare_worker.py --s1 .. --g .. --s2 .. --num-blocks ..
    - 双侧相同输入 (同 seed): Q [S1*G,128] / K,V [S2,128], BF16;
      tilelang 侧展平布局, FIA 侧 BSND (1,S1,G,D) / (1,S2,1,D), scale=1/sqrt(D);
    - 精度: 逐元素 |tilelang - fia| <= atol + rtol*|fia|, 默认 1.6e-2 (与主套件一致);
    - 性能: 两侧均用 do_bench msprof (tilelang 30w/20r, FIA 10w/20r),
      多轮 A/B 交替后取中位数; ratio = FIA / TileLang, > 1 表示 tilelang 更快;
    - worker 输出的 [correctness] / [perf] 行由包装层原样转发, 供汇总工具解析。

用法
    pytest gqa/test_gqa_baseline.py -v -s                      # 全部基准点
    pytest gqa/test_gqa_baseline.py -v -k "s1-8192"            # 按 shape 过滤
    PERF_ROUNDS=3 pytest gqa/test_gqa_baseline.py -v -s        # 全局多轮 (优先于 GQA_FIA_ROUNDS)
    PERF_ASSERT_FASTER=1 PERF_ROUNDS=3 pytest ...              # 全局验收 (优先于 GQA_FIA_ASSERT_FASTER)
    GQA_FIA_ROUNDS=3 pytest gqa/test_gqa_baseline.py -v -s     # 多轮 (中位数+范围)
    GQA_FIA_ASSERT_FASTER=1 GQA_FIA_ROUNDS=3 pytest ...        # 验收模式: 断言 tilelang 更快
    GQA_FIA_BASELINE=0 pytest gqa/test_gqa_baseline.py -v      # 强制跳过

环境变量
    PERF_ROUNDS           全局测量轮数, 优先于 GQA_FIA_ROUNDS
    PERF_ASSERT_FASTER    全局验收断言, 优先于 GQA_FIA_ASSERT_FASTER
    GQA_FIA_BASELINE      "0" 时跳过全部基准用例, 默认开启
    GQA_FIA_ROUNDS        测量轮数, 默认 1 (子进程 worker 内执行, A/B 交替)
    GQA_FIA_ASSERT_FASTER "1" 时断言 ratio > 1 (tilelang 必须优于 FIA), 用于验收
    OPST_VENDOR_ROOT      FIA vendor 根目录 (含 op_api/lib/libcust_opapi.so)
"""

import os
import subprocess
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import pytest

try:
    import torch  # noqa: F401  # 仅在收集时 import; 对标实际运行在子进程
    from test_gqa import validate_case
except Exception:  # pragma: no cover - test_gqa 自身 skip 时透传
    raise

WORKER = os.path.join(_THIS_DIR, "fia_compare_worker.py")
DEFAULT_VENDOR = os.path.join(_THIS_DIR, "vendors", "custom_transformer")
DEFAULT_RTOL = 1.6e-2
DEFAULT_ATOL = 1.6e-2
TIMEOUT_S = 2400  # kernel 编译 + FIA 初始化 + 计时, 单点最长预算


def _resolve_vendor():
    value = os.environ.get("OPST_VENDOR_ROOT")
    if value and os.path.isfile(os.path.join(value, "op_api", "lib", "libcust_opapi.so")):
        return value
    if os.path.isfile(os.path.join(DEFAULT_VENDOR, "op_api", "lib", "libcust_opapi.so")):
        return DEFAULT_VENDOR
    return None


def _case_id(cfg: dict) -> str:
    parts = [f"s1-{cfg['S1']}", f"g-{cfg['G']}", f"s2-{cfg['S2']}"]
    if cfg.get("num_blocks"):
        parts.append(f"nb{cfg['num_blocks']}")
    return "gqa_fia_" + "_".join(parts)


GQA_FIA_CASES = [
    # -- 上游 compare_gqa_fia.py 默认规格 (S1=S2=7168, G=32, nb=28) --
    dict(S1=7168, G=32, S2=7168, num_blocks=28),
    # -- 主套件 perf shape: 28 核满载 --
    dict(S1=8192, G=28, S2=8192, num_blocks=28),   # 方形, 28 核
    dict(S1=7168, G=32, S2=8192, num_blocks=28),   # 非方阵 (S1=7168 < S2=8192)
    dict(S1=8192, G=32, S2=8192, num_blocks=32),   # 仓库原始基准 num_blocks=32
    # -- 中 / 小 shape --
    dict(S1=896, G=32, S2=2048, num_blocks=28),
    dict(S1=1024, G=8, S2=1024, num_blocks=None),  # 自动求核数
]
BASELINE_IDS = [_case_id(c) for c in GQA_FIA_CASES]


def test_case_configs_satisfy_kernel_constraints():
    """静态校验 GQA_FIA_CASES 满足 GQA kernel 硬性约束 (无需 NPU)."""
    assert GQA_FIA_CASES, "GQA_FIA_CASES 不能为空"
    for cfg in GQA_FIA_CASES:
        validate_case(cfg)


@pytest.mark.parametrize("cfg", GQA_FIA_CASES, ids=BASELINE_IDS)
def test_gqa_perf_vs_fia(cfg):
    """GQA 性能基准: tilelang kernel vs op-transformer FIA (完整调用链, 子进程).

    ratio = FIA / TileLang, > 1 表示 tilelang 更快; 精度容差 atol=rtol=1.6e-2。
    """
    tag = _case_id(cfg)
    if os.environ.get("GQA_FIA_BASELINE", "1") == "0":
        pytest.skip("GQA_FIA_BASELINE=0, 跳过 FIA 性能基准")

    vendor = _resolve_vendor()
    if vendor is None:
        pytest.skip(
            "未安装 FIA vendor (缺 libcust_opapi.so)。请参照 gqa_demo 仓库 "
            "(https://gitcode.com/HelloWorld07-7/gqa_demo) 从 ops-transformer "
            "源码构建 fused_infer_attention_score 并安装, 再用 OPST_VENDOR_ROOT 指定; "
            "详情见 README GQA 章节"
        )

    cmd = [
        sys.executable, WORKER,
        "--s1", str(cfg["S1"]), "--g", str(cfg["G"]), "--s2", str(cfg["S2"]),
        "--num-blocks", str(cfg["num_blocks"]) if cfg.get("num_blocks") else "0",
        "--rounds", os.environ.get("PERF_ROUNDS") or os.environ.get("GQA_FIA_ROUNDS") or "1",
        "--case-id", tag,
    ]
    env = dict(os.environ, OPST_VENDOR_ROOT=vendor)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=TIMEOUT_S)
    stdout = proc.stdout + proc.stderr
    for line in stdout.splitlines():
        if line.startswith(("[correctness]", "[perf]")):
            print(line, flush=True)
    if proc.returncode != 0:
        tail = "\n".join(stdout.splitlines()[-25:])
        raise AssertionError(
            f"GQA vs FIA 对标失败 (exit={proc.returncode}):\n{tail}"
        )

    if (os.environ.get("PERF_ASSERT_FASTER") or os.environ.get("GQA_FIA_ASSERT_FASTER", "0")) == "1":
        compare_lines = [l for l in stdout.splitlines() if l.startswith("[perf][compare]")]
        assert compare_lines, f"worker 未输出 [perf][compare] 行:\n{stdout}"
        line = compare_lines[-1]
        marker = "[perf][compare]"
        payload = line[len(marker):].split("[case_id=", 1)[0].strip()
        try:
            ratio = float(payload.split("=", 1)[1].split("x")[0])
        except (IndexError, ValueError) as exc:
            raise AssertionError(f"无法解析 ratio: {line}") from exc
        assert ratio > 1.0, (
            f"tilelang GQA 未优于 FIA: FIA/TileLang = {ratio:.2f}x (<= 1.0), cfg={tag}"
        )