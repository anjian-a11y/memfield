#!/bin/bash
# 夜班三队：P1 定档后分型 W/N 热缓存扫 + R 扩窗花钱档（续 night_fleet/2 惯例）
cd ~/lrn/memfield
LOG=~/Desktop/logs/夜班车队XCTX全矩阵-20261121.log
BASE="LME_PROFILE=qwen030 LOCOMO_DATA=data/qq_locomo_q2.json LME_RERANK_CACHE=cache/c_qqall.jsonl LOCOMO_JUDGE_CACHE=cache/jc_qq2y.tsv LOCOMO_JUDGE_XCTX=1 LOCOMO_JUDGE_XCTX_W=4 LOCOMO_JUDGE_XCTX_N=2"

run() {  # run <标签> <WN表>
  echo "--- $1 $(date +%T) ---" >> "$LOG"
  eval env $BASE LOCOMO_JUDGE_XCTX_WN="\"$2\"" timeout 3000 python3 locomo_eval.py 1 2>/dev/null | grep -E "R@5|multi-hop|open-domain|single-hop|temporal" >> "$LOG"
}

echo "" >> "$LOG"
echo "====== 三队：P1 定档后分型 W/N 热扫 + R 花钱档 $(date '+%F %T') ======" >> "$LOG"

# A. open W 扫（P1 基 W4，热缓存）
run "open W3"  "3:3,2"
run "open W5"  "3:5,2"
run "open W6"  "3:6,2"
run "open W8"  "3:8,2"
# B. open N 扫（基 N2，热缓存）
run "open N1"  "3:4,1"
run "open N3"  "3:4,3"
run "open N4"  "3:4,4"
# C. open W×N 交叉（热缓存）
run "open W6N1" "3:6,1"
run "open W6N3" "3:6,3"
# D. multi/temporal W 微扫（热缓存）
run "multi W6"  "1:6,2"
run "tempo W6"  "2:6,2"
run "tempo W3"  "2:3,2"

# E. 花钱档：R 扩窗（新缓存键真跑判官）
run "open R20"  "3:4,2,1,20"
run "open R24"  "3:4,2,1,24"
run "multi R24" "1:4,2,3,24"
run "tempo R12" "2:4,2,3,12"
run "tempo R20" "2:4,2,3,20"

echo "====== 三队收官 $(date '+%F %T') ======" >> "$LOG"
echo done
