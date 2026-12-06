#!/bin/bash
# 夜班五队：N3R24 定档确认 + ADJ 热扫 + JDIAG 解剖 + GASK=4 破 N 封顶（花钱档）
cd ~/lrn/memfield
LOG=~/Desktop/logs/夜班车队XCTX全矩阵-20261121.log
BASE="LME_PROFILE=qwen030 LOCOMO_DATA=data/qq_locomo_q2.json LME_RERANK_CACHE=cache/c_qqall.jsonl LOCOMO_JUDGE_CACHE=cache/jc_qq2y.tsv LOCOMO_JUDGE_XCTX=1 LOCOMO_JUDGE_XCTX_W=4 LOCOMO_JUDGE_XCTX_N=2"
WN="3:4,3,1,24"

run() {  # run <标签> <额外env...>（WN 可被 LOCOMO_JUDGE_XCTX_WN_OVERRIDE 覆盖）
  echo "--- $1 $(date +%T) ---" >> "$LOG"
  shift
  eval env $BASE LOCOMO_JUDGE_XCTX_WN="\"$WN\"" "$@" timeout 3000 python3 locomo_eval.py 1 2>/dev/null | grep -E "R@5|multi-hop|open-domain|single-hop|temporal" >> "$LOG"
}

echo "" >> "$LOG"
echo "====== 五队：N3R24 定档 + ADJ 热扫 + GASK4 探针 $(date '+%F %T') ======" >> "$LOG"

# A. ADJ 热扫（不进缓存键，秒出）
run "N3R24 ADJ.3" LOCOMO_JUDGE_XCTX_ADJ=0.3
run "N3R24 ADJ.8" LOCOMO_JUDGE_XCTX_ADJ=0.8
# B. GASK=4 破 N 封顶：xctx 点名池 3→4，open N4 真吃到第 4 点（GASK 改全部判官键，153 题真跑）
run "N3R24 G4N3" LOCOMO_JUDGE_GASK=4
WN="3:4,4,1,24" run "N4R24 G4N4" LOCOMO_JUDGE_GASK=4

echo "====== 五队收官 $(date '+%F %T') ======" >> "$LOG"
echo done
