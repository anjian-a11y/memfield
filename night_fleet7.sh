#!/bin/bash
# 夜班七队：JUMP 两跳通道（multi R@5 .750 三档全同=3 题墙，JUMP 治视野外 miss）
cd ~/lrn/memfield
LOG=~/Desktop/logs/夜班车队XCTX全矩阵-20261121.log
BASE="LME_PROFILE=qwen030 LOCOMO_DATA=data/qq_locomo_q2.json LME_RERANK_CACHE=cache/c_qqall.jsonl LOCOMO_JUDGE_CACHE=cache/jc_qq2y.tsv LOCOMO_JUDGE_XCTX=1 LOCOMO_JUDGE_XCTX_W=4 LOCOMO_JUDGE_XCTX_N=2"

run() {
  echo "--- $1 $(date +%T) ---" >> "$LOG"
  shift
  eval env $BASE "$@" timeout 3000 python3 locomo_eval.py 1 2>/dev/null | grep -E "R@5|multi-hop|open-domain|single-hop|temporal" >> "$LOG"
}

echo "" >> "$LOG"
echo "====== 七队：JUMP 两跳通道 $(date '+%F %T') ======" >> "$LOG"

run "JUMP on" LOCOMO_JUMP=1 LOCOMO_JUMP_CACHE=cache/jump_q2.tsv
run "JUMP b40t50" LOCOMO_JUMP=1 LOCOMO_JUMP_CACHE=cache/jump_q2.tsv LOCOMO_JUMP_BAND=40 LOCOMO_JUMP_TOPM=50

echo "====== 七队收官 $(date '+%F %T') ======" >> "$LOG"
echo done
