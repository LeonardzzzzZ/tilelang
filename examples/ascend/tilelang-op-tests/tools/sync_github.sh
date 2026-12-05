#!/usr/bin/env bash
# ============================================================================
# GitHub 同步脚本: 把本套件 (当前 HEAD) 同步到 github fork 大仓的
#   tilelang-op-tests 分支的 examples/ascend/tilelang-op-tests/ 子目录。
#
# 背景: 2026-12-03 一次同步曾把大仓根 33 个条目 (src/ tilelang/ ... 共 62 万行)
#   误删 —— 工作树位于 AppData/Local/Temp, 系统清理工具删掉了工作树文件仅留
#   空目录壳, 而 `git add -A` 把"全删除"提交了上去。本脚本内置哨兵防止复发:
#   1) 同步前检查大仓关键目录非空 (空 = 工作树被清理, 先 reset --hard 恢复);
#   2) git add 后检查暂存变更只允许位于 examples/ 下 (出现根路径删除即中止)。
#
# 用法 (在套件仓库根目录):
#   bash tools/sync_github.sh               # 同步 HEAD 到远端分支
#   bash tools/sync_github.sh --force       # 强推 (修复坏提交时使用)
#
# 环境变量:
#   GH_WORKTREE   同步工作树路径
#                 (默认 /c/Users/<user>/AppData/Local/Temp/opencode/gh_submit/tilelang)
#   GH_BRANCH     远端分支名 (默认 tilelang-op-tests)
#   COMMIT_MSG    提交说明 (默认自动生成: "sync: <本仓库 HEAD 主题行>")
# ============================================================================
set -euo pipefail

SUITE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GH_WORKTREE="${GH_WORKTREE:-/c/Users/${USER:-wangfeng}/AppData/Local/Temp/opencode/gh_submit/tilelang}"
GH_BRANCH="${GH_BRANCH:-tilelang-op-tests}"
FORCE_FLAG=""
if [ "${1:-}" = "--force" ]; then FORCE_FLAG="--force"; fi

log() { echo "[sync_github $(date '+%H:%M:%S')] $*"; }

[ -d "${GH_WORKTREE}/.git" ] || { log "[error] 同步工作树不存在: ${GH_WORKTREE}"; exit 1; }

cd "${GH_WORKTREE}"
git checkout "${GH_BRANCH}" 2>/dev/null || { log "[error] 分支 ${GH_BRANCH} 不存在"; exit 1; }

# ---- 哨兵 1: 大仓关键目录必须非空 (Temp 清理会留下空目录壳) ----
for key_dir in src tilelang testing; do
    if [ -d "${key_dir}" ] && [ -z "$(ls -A "${key_dir}" 2>/dev/null)" ]; then
        log "[error] ${key_dir}/ 是空目录 —— 工作树文件疑似被系统清理。"
        log "        正在从上次提交恢复工作树..."
        git reset --hard
        git clean -fdq
        # 恢复后复查
        if [ -d "${key_dir}" ] && [ -z "$(ls -A "${key_dir}" 2>/dev/null)" ]; then
            log "[error] 恢复后 ${key_dir}/ 仍为空, 请人工检查工作树 ${GH_WORKTREE}"
            exit 1
        fi
        log "工作树已恢复"
    fi
done

# ---- 替换套件子目录为本仓库 HEAD 内容 ----
rm -rf examples/ascend/tilelang-op-tests
mkdir -p examples/ascend/tilelang-op-tests
( cd "${SUITE_ROOT}" && git archive --format=tar HEAD ) | tar -x -C examples/ascend/tilelang-op-tests

# ---- 哨兵 2: 暂存变更只允许出现在 examples/ 下 ----
git add -A
BAD_CHANGES="$(git status --porcelain | grep -v ' examples/' || true)"
if [ -n "${BAD_CHANGES}" ]; then
    log "[error] 暂存了 examples/ 之外的变更 (疑似大仓文件被误删/误改):"
    echo "${BAD_CHANGES}" | head -20
    log "        已中止。工作树已按上述内容暂存, 请人工检查后 git reset 或修复。"
    exit 1
fi

if git diff --cached --quiet; then
    log "套件内容与远端分支一致, 无需提交"
    exit 0
fi

COMMIT_MSG="${COMMIT_MSG:-sync: $(git -C "${SUITE_ROOT}" log -1 --pretty=%s)}"
git commit -m "${COMMIT_MSG}"

# ---- 哨兵 3: 提交后根结构完整性 (根条目数不应骤减) ----
ROOT_COUNT="$(git ls-tree HEAD --name-only | wc -l)"
if [ "${ROOT_COUNT}" -lt 10 ]; then
    log "[error] 提交后根条目仅 ${ROOT_COUNT} 个, 大仓结构疑似被破坏, 拒绝推送"
    exit 1
fi

git push ${FORCE_FLAG} origin "${GH_BRANCH}"
log "推送完成: ${GH_BRANCH} = $(git rev-parse --short HEAD) (根 ${ROOT_COUNT} 条目)"
