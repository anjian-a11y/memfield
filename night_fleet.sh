#!/bin/bash
# 夜班车队 11h：miss 解剖 → JV 模拟 → R×P 矩阵 → SCH 真跑 → ADJ 机动
# 断点安全：判官缓存 TSV 追加，重跑命中已调 key 零成本；单档 timeout 3000 护
cd ~/lrn/memfield
OUT=~/Desktop/logs/夜班车队XCTX全矩阵-20261121.log
BASE="LME_PROFILE=qwen030 LOCOMO_DATA=data/qq_locomo_q2.json LME_RERANK_CACHE=cache/c_qqall.jsonl LOCOMO_JUDGE_CACHE=cache/jc_qq2y.tsv LOCOMO_JUDGE_XCTX=1 LOCOMO_JUDGE_XCTX_W=4 LOCOMO_JUDGE_XCTX_N=2"

stamp () { date '+%H:%M:%S'; }
sect () { echo "" >> "$OUT"; echo "====== $1 [$(stamp)] ======" >> "$OUT"; }
run () {  # $1=标签 其余=额外 env（KEY=VAL 串）
  local tag=$1; shift
  echo "--- $tag $(stamp) ---" >> "$OUT"
  env $BASE "$@" timeout 3000 python3 locomo_eval.py 1 2>/dev/null \
    | grep -E '轮次级|multi-hop|open-domain|single-hop|temporal' >> "$OUT"
}

echo "=== 夜班车队开跑 $(date) ===" >> "$OUT"

# ── 1. miss 解剖（JVIEW 视野代理，零 LLM 成本，双塔保送供料）──
sect "1. miss解剖 JVIEW=80"
env $BASE LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=3 LOCOMO_JVIEW=80 \
  timeout 1200 python3 locomo_eval.py 1 2>~/Desktop/logs/夜班miss解剖-20261121.log | grep '轮次级' >> "$OUT"
echo "视野外(vpos=0)题数: $(grep -c '"vpos": 0' ~/Desktop/logs/夜班miss解剖-20261121.log)" >> "$OUT"
echo "视野内深位(vpos>40)题数: $(grep -cE '"vpos": (4[1-9]|[5-7][0-9]|80)' ~/Desktop/logs/夜班miss解剖-20261121.log)" >> "$OUT"

# ── 2. JV_SESS 会话通道视野模拟（零 LLM 成本，SCH 覆盖上限探针）──
sect "2. JV_SESS 模拟（会话通道覆盖上限）"
for js in 5 10 20; do
  echo "--- JV_SESS=$js $(stamp) ---" >> "$OUT"
  env $BASE LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=3 LOCOMO_JVIEW=80 LOCOMO_JV_SESS=$js \
    timeout 1200 python3 locomo_eval.py 1 2>/tmp/jv_$js.log | grep '轮次级' >> "$OUT"
  echo "  mpos=1(会话通道捞回) / vpos=0 总数: $(grep -c '"mpos": 1' /tmp/jv_$js.log) / $(grep -c '"vpos": 0' /tmp/jv_$js.log)" >> "$OUT"
done

# ── 3. XCTX R×P 矩阵（现行 R16 P3 = 基线 .928）──
sect "3. R×P 矩阵（锚 W=4 N=2）"
run "R=8  P=3"  LOCOMO_JUDGE_XCTX_R=8  LOCOMO_JUDGE_XCTX_P=3
run "R=12 P=3"  LOCOMO_JUDGE_XCTX_R=12 LOCOMO_JUDGE_XCTX_P=3
run "R=24 P=3"  LOCOMO_JUDGE_XCTX_R=24 LOCOMO_JUDGE_XCTX_P=3
run "R=32 P=3"  LOCOMO_JUDGE_XCTX_R=32 LOCOMO_JUDGE_XCTX_P=3
run "R=16 P=1"  LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=1
run "R=16 P=2"  LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=2
run "R=16 P=4"  LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=4

# ── 4. SCH 会话通道真跑（判官尾部表补会话内高分轮，全量重调）──
sect "4. SCH 会话通道（R16 P3 锚定）"
run "SCH=5"  LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=3 LOCOMO_JUDGE_SCH=5
run "SCH=10" LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=3 LOCOMO_JUDGE_SCH=10
run "SCH=20" LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=3 LOCOMO_JUDGE_SCH=20

# ── 5. 机动：XCTX_ADJ 邻轮权重（R16 P3 锚定）──
sect "5. XCTX_ADJ 邻轮权重"
run "ADJ=0.3" LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=3 LOCOMO_JUDGE_XCTX_ADJ=0.3
run "ADJ=0.8" LOCOMO_JUDGE_XCTX_R=16 LOCOMO_JUDGE_XCTX_P=3 LOCOMO_JUDGE_XCTX_ADJ=0.8

echo "" >> "$OUT"; echo "=== 夜班车队收官 $(date) ===" >> "$OUT"
