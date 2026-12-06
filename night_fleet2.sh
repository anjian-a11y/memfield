#!/bin/bash
# 夜班二队：P1 甜点深挖（一队实证 R16 P1 = R@5 .882 / R@10 .928 / R@20 .928 新帕累托）
cd ~/lrn/memfield
OUT=~/Desktop/logs/夜班车队XCTX全矩阵-20261121.log
BASE="LME_PROFILE=qwen030 LOCOMO_DATA=data/qq_locomo_q2.json LME_RERANK_CACHE=cache/c_qqall.jsonl LOCOMO_JUDGE_CACHE=cache/jc_qq2y.tsv LOCOMO_JUDGE_XCTX=1 LOCOMO_JUDGE_XCTX_N=2"

stamp () { date '+%H:%M:%S'; }
run () {
  local tag=$1; shift
  echo "--- $tag $(stamp) ---" >> "$OUT"
  env $BASE "$@" timeout 3000 python3 locomo_eval.py 1 2>/dev/null \
    | grep -E '轮次级|multi-hop|open-domain|single-hop|temporal' >> "$OUT"
}

echo "" >> "$OUT"; echo "====== 二队：P1 甜点深挖 [$(stamp)] ======" >> "$OUT"
# P1 × R 变体
run "R=12 P=1" LOCOMO_JUDGE_XCTX_R=12 LOCOMO_JUDGE_XCTX_P=1 LOCOMO_JUDGE_XCTX_W=4
run "R=20 P=1" LOCOMO_JUDGE_XCTX_R=20 LOCOMO_JUDGE_XCTX_P=1 LOCOMO_JUDGE_XCTX_W=4
run "R=24 P=1" LOCOMO_JUDGE_XCTX_R=24 LOCOMO_JUDGE_XCTX_P=1 LOCOMO_JUDGE_XCTX_W=4
# P1 × W 细档
run "R=16 P=1 W=3" LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=1 LOCOMO_JUDGE_XCTX_W=3
run "R=16 P=1 W=6" LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=1 LOCOMO_JUDGE_XCTX_W=6
# P1 × ADJ 交叉
run "R=16 P=1 ADJ=0.3" LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=1 LOCOMO_JUDGE_XCTX_W=4 LOCOMO_JUDGE_XCTX_ADJ=0.3
run "R=16 P=1 ADJ=0.8" LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=1 LOCOMO_JUDGE_XCTX_W=4 LOCOMO_JUDGE_XCTX_ADJ=0.8
# JV 深档（视野外 12 题上限探针，零 LLM 成本）
for js in 40 80; do
  echo "--- JV_SESS=$js $(stamp) ---" >> "$OUT"
  env $BASE LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=1 LOCOMO_JUDGE_XCTX_W=4 \
    LOCOMO_JVIEW=80 LOCOMO_JV_SESS=$js timeout 1200 python3 locomo_eval.py 1 2>/tmp/jv2_$js.log | grep '轮次级' >> "$OUT"
  echo "  mpos=1 / vpos=0 总数: $(grep -c '"mpos": 1' /tmp/jv2_$js.log) / $(grep -c '"vpos": 0' /tmp/jv2_$js.log)" >> "$OUT"
done
echo "" >> "$OUT"; echo "=== 二队收官 $(date) ===" >> "$OUT"
