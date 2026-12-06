#!/bin/bash
# 夜班六队：GASK 进键修复后基线复跑（temperature=0 无抖动应复现 .895）+ GASK=4 真测破 N 封顶
cd ~/lrn/memfield
LOG=~/Desktop/logs/夜班车队XCTX全矩阵-20261121.log
BASE="LME_PROFILE=qwen030 LOCOMO_DATA=data/qq_locomo_q2.json LME_RERANK_CACHE=cache/c_qqall.jsonl LOCOMO_JUDGE_CACHE=cache/jc_qq2y.tsv LOCOMO_JUDGE_XCTX=1 LOCOMO_JUDGE_XCTX_W=4 LOCOMO_JUDGE_XCTX_N=2"

run() {
  echo "--- $1 $(date +%T) ---" >> "$LOG"
  shift
  eval env $BASE "$@" timeout 3000 python3 locomo_eval.py 1 2>/dev/null | grep -E "R@5|multi-hop|open-domain|single-hop|temporal" >> "$LOG"
}

echo "" >> "$LOG"
echo "====== 六队：GASK 进键修复后复跑+G4 真测 $(date '+%F %T') ======" >> "$LOG"

# A. 键改后基线复跑（WN 默认已定档 3:4,3,1,24；全量缓存 miss 真跑 ~20-40min）
run "键修复基线复跑" LOCOMO_JUDGE_XCTX_WN=3:4,3,1,24
# B. GASK=4 真测（xctx 点名池 4，open N3 吃到第 4 点）
run "G4 真测" LOCOMO_JUDGE_XCTX_WN=3:4,3,1,24 LOCOMO_JUDGE_GASK=4
# C. GASK=4 + open N4（若 B 有增益再看第 4 点边际）
run "G4 N4" LOCOMO_JUDGE_XCTX_WN=3:4,4,1,24 LOCOMO_JUDGE_GASK=4

echo "====== 六队收官 $(date '+%F %T') ======" >> "$LOG"
echo done
