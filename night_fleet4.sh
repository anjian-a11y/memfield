#!/bin/bash
# 夜班四队：open N3 新王确认 + N×R 叠加 + R 上探（三队实证 N 是杠杆 W 钝感 R24+1）
cd ~/lrn/memfield
LOG=~/Desktop/logs/夜班车队XCTX全矩阵-20261121.log
BASE="LME_PROFILE=qwen030 LOCOMO_DATA=data/qq_locomo_q2.json LME_RERANK_CACHE=cache/c_qqall.jsonl LOCOMO_JUDGE_CACHE=cache/jc_qq2y.tsv LOCOMO_JUDGE_XCTX=1 LOCOMO_JUDGE_XCTX_W=4 LOCOMO_JUDGE_XCTX_N=2"

run() {
  echo "--- $1 $(date +%T) ---" >> "$LOG"
  eval env $BASE LOCOMO_JUDGE_XCTX_WN="\"$2\"" timeout 3000 python3 locomo_eval.py 1 2>/dev/null | grep -E "R@5|multi-hop|open-domain|single-hop|temporal" >> "$LOG"
}

echo "" >> "$LOG"
echo "====== 四队：open N3 确认 + N×R 叠加 + R 上探 $(date '+%F %T') ======" >> "$LOG"

# 热缓存：N3×R24 叠加验证（N 不进键，R24 键二队已付）
run "open N3R24" "3:4,3,1,24"
run "open N4R24" "3:4,4,1,24"
run "open N3R20" "3:4,3,1,20"
# 花钱：R 上探（P1 键新，22 题/档真跑判官）
run "open N3R28" "3:4,3,1,28"
run "open N3R32" "3:4,3,1,32"

echo "====== 四队收官 $(date '+%F %T') ======" >> "$LOG"
echo done
