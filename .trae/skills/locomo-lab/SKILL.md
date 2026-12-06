---
name: locomo-lab
description: Run and tune LoCoMo eval (locomo_eval.py) in memfield repo — command templates, judge-cache discipline, falsified experiments, long-run launch/poll/resume, battle log format. Use when asked to run locomo eval, sweep knobs, rerank or judge cache questions, or report retrieval scores. Do not use for eval_lme or attack.py tasks.
---

# LoCoMo Lab 作业手册

仓库 `~/lrn/memfield`，主文件 `locomo_eval.py`。两种口径并行报告：会话级（已封档 .939/.975/.993，勿动）；轮次级 gold=证据 dia_id（主战场，现行 **R@5 .914 / R@10 .941 / R@20 .958**，n=1536）。

## 1. 命令模板

全量复现（判官/精排全命中缓存，~1 分钟，零 LLM 调用）：

```bash
cd ~/lrn/memfield && LME_PROFILE=qwen030 \
  LME_RERANK_CACHE=$PWD/cache/c_full.jsonl \
  LOCOMO_JUDGE_CACHE=$PWD/cache/jc10.tsv,$PWD/cache/jc11.tsv \
  python3 locomo_eval.py
```

零调用扫终分旋钮（judge 前 ranking 不变的开关才零调用）：

```bash
for t in 0.8 1.0 1.2; do
  out=$(LME_PROFILE=qwen030 LME_RERANK_CACHE=$PWD/cache/c_full.jsonl \
    LOCOMO_JUDGE_CACHE=$PWD/cache/jc10.tsv,$PWD/cache/jc11.tsv \
    LOCOMO_JUDGE_TAIL=$t python3 locomo_eval.py 2>/dev/null | grep "轮次级(证据")
  echo "TAIL=$t ->$out"
done
```

miss 解剖（零调用，stderr 出 JSONL）：加 `LOCOMO_JDIAG=1`，2> cache/diag.err。

## 2. 缓存矩阵（配错=静默错结果或废 2.5h）

| 文件 | 内容 | 何时失效 |
|---|---|---|
| cache/c_full.jsonl | 精排分缓存 26 万条 | 改检索侧参数（RERANK_TOPK/DOC_*/W_*/LEX 等） |
| cache/jc10.tsv | 判官整表点名（K=80 序列键） | 改判官前排序即失效（见下） |
| cache/jc11.tsv | 分组点名（2×40 段键） | 同上；现行 JUDGE_TAIL 用其后半段键 |

判官缓存键 = sha1(问题 + 候选 dia 序列)。**任何改变候选序列的开关都废判官缓存**：ATOM_RR / PRIOR_W / ATOM_ADJ / ATOM_TOPK / WHO_BOOST / TYPE_BOOST / WIN_TURN / NEIGH_* / JUDGE_K / JUDGE_GROUPS 切换 / ATOM_DOC。多张缓存逗号拼接可叠加复用（先写的优先命中）。

零调用安全区（只动终分）：JUDGE_W / N / ASK / DECAY / ADJ / PEN / TAIL / GORDER。
**另有一层精排坑（1120 实证）**：PRIOR_W / ATOM_TOPK / ATOM_RR / ATOM_DOC / DOC_* 会改变送精排的文档集 → 精排缓存 miss → 若精排服务（18099，与 bonsai 显存互斥）不在则**静默降级原序跑**（stderr 出 `[warn] 精排服务…不可用`），结果不可比。扫这批参数前先起精排服务，或认准 stderr 无 warn。
真正零调用（精排后才加分）：WHO_BOOST / TYPE_BOOST / WIN_TURN / NEIGH_EXPAND / ATOM_ADJ / JUDGE_* 终分侧。
注意 jc10 是 DOC=240 跑出来的（键不含 DOC，点名结果反映 240 字符文档）；DOC=160 整表缓存 jc8 已丢。

## 3. 证伪清单（勿重试）

- JUDGE_CTX 判官文档带上一轮：.898→.878
- JUDGE_REASON 先写依据再点名：零变化
- JUDGE_K=120：.906/.938/.954，劣于 K=80，权重救不回
- JUDGE_DOC=240：.913/.939/.954，劣于 160 的 .956
- JUDGE_GROUPS=2 分组裁决（inter/cat 序都试过）：R@5 掉 1.3pt
- 二段精排短名单重排、ATOM_ADJ 更深/更宽：均回落
- open-domain R@20 .685 = 语义推断壁（题面与金标轮字面零重合），参数调不动
- 终分旋钮已饱和（±.001 内噪声）：W 2~3 / N 4~5 / PEN .05~.2 全平
- 判官前权重类（WHO/TYPE/WIN_TURN/NEIGH/ATOM_ADJ）扫视野外 42-45 纹丝不动——视野是结构性的，权重洗牌无解（1120 JVIEW 实证）
- 10 题 gold dia 在数据集中不存在（标注噪声，JVIEW ir=0 实锤 10/10）——有效 miss 上限 61，R@20 理论顶 = 1526/1536 = .9935

## 4. 长跑发车 / 盯守 / 断点

发车前必查（漏查=空跑数小时，1120 实证）：

```bash
curl -s -m 3 http://127.0.0.1:18087/health   # 判官 bonsai 必须在线；没起则 llm start bonsai
```

发车（日志必须落持久目录，勿落 /tmp——重启即丢）：

```bash
cd ~/lrn/memfield && LME_PROFILE=qwen030 \
  LME_RERANK_CACHE=$PWD/cache/c_full.jsonl \
  LOCOMO_JUDGE_CACHE=$PWD/cache/jcNEW.tsv \
  setsid nohup python3 locomo_eval.py > $PWD/cache/full_X.log 2>&1 < /dev/null & disown
```

- 速率参考：整表 ~13 键/分，分组/尾部双调用 ~24 键/分；全量 1536 题键数按此估 ETA
- 断点：`kill` 后重跑同一命令即续（判官缓存按键命中，已判零重复）
- 轮询：独立终端 `sleep 90; wc -l cache/jcNEW.tsv; tail cache/full_X.log`（夜班放宽到 ~600s）；`[n] conv-XX … T@20=` 行可中途读每样本轮次级分
- 每样本输出 `R@20 miss` 题面列表， miss 解剖用 JDIAG

## 5. 战报与 commit 纪律

- 战报：`~/Desktop/logs/memfield-LoCoMo夜班迭代-20261111-1100.log`，段格式 `### 实验名 → 采纳/证伪（日期）`，收尾附总账表（起点/各定档/证伪档三指标）
- 每改一次代码：py_compile → 全量验证 → 立即 commit（消息含指标变化）；缓存目录已在 .gitignore，不提交
- 现行定档 commit 0ff9c21：JUDGE_K=80 / W=2.5 / N=5 / ASK=5 / ADJ=.2 / DECAY=.8 / PEN=.1 / DOC=160 / TAIL=1.0
- 剩余空间：71 miss 中 43 题金标进不了判官视野（前 80），瓶颈在原子池召回，需动判官前排序（每轮 2.5h 重判，先想清楚再动）
