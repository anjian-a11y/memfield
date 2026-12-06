#!/bin/bash
# 夜班扫参：XCTX 窗口半径 R × 锚数 P 矩阵（W=4 N=2 锚定，QQ 153 题）
# 断点安全：判官缓存 TSV 追加，重跑命中已调 key 零成本
cd ~/lrn/memfield
OUT=~/Desktop/logs/夜班XCTX矩阵RP-20261121.log
BASE="LME_PROFILE=qwen030 LOCOMO_DATA=data/qq_locomo_q2.json LME_RERANK_CACHE=cache/c_qqall.jsonl LOCOMO_JUDGE_CACHE=cache/jc_qq2y.tsv LOCOMO_JUDGE_XCTX=1 LOCOMO_JUDGE_XCTX_W=4 LOCOMO_JUDGE_XCTX_N=2"

echo "=== 夜班 XCTX R×P 矩阵开跑 $(date) ===" >> "$OUT"
run () {  # $1=R $2=P
  echo "--- R=$1 P=$2 $(date +%H:%M) ---" >> "$OUT"
  env $BASE LOCOMO_JUDGE_XCTX_R=$1 LOCOMO_JUDGE_XCTX_P=$2 timeout 3000 python3 locomo_eval.py 1 2>/dev/null \
    | grep -E '轮次级|multi-hop|open-domain|single-hop|temporal' >> "$OUT"
  echo "    done $(date +%H:%M)" >> "$OUT"
}

# 锚定 P=3 扫 R（现行 16 已有基线）
run 8 3;  run 12 3;  run 24 3;  run 32 3
# 锚定 R=16 扫 P（现行 3 已有基线）
run 16 1; run 16 2;  run 16 4

echo "=== 全矩阵收官 $(date) ===" >> "$OUT"
