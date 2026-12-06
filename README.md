# memfield

模拟神经元的记忆插件：**外部权重场存记忆，小模型只当操作算子**。记忆永不在模型权重里。

数据结构与算子签名见 [`spec.md`](spec.md)（v0.1 冻结版）：field（突触权重场）/ put（海马编码）/ out（线索重构）/ mind（睡眠重放）/ link（默认模式网络）。实现可换芯：规则版 → 小模型版。

## 代码

| 文件 | 作用 |
|---|---|
| `core.py` | 主场：原子 / 边存储、衰减律、扩散激活 |
| `ops.py` | 五个算子（put / out / mind / link + 融合） |
| `fieldd.py` | 常驻记忆服务（HTTP 端） |
| `gui_memory.py` | 记忆场可视化 GUI |
| `heads.py` / `train_*.py` | 各类打分头（put/out/mind/link）构建与训练 |
| `eval_lme.py` / `locomo_eval.py` / `eval_ssp.py` / `replay_*.py` | 评测与回放 |
| `mkpairs_*.py` | 训练对生成（LME / LoCoMo / linkmind / out） |
| `embed_pairs.py` / `embed_pair_texts.py` / `train_lora_emb.py` / `probe_lora_zeroshot.py` | 嵌入侧微调与对照 |
| `distill_link.py` / `export_bonsai.py` / `export_zcode.py` | 蒸馏与数据导出 |
| `tools/` | trae 数据库解锁与导出、json→sqlite |
| `dsh-plugin/` | 宿主插件（Cordis patch + JS 入口） |
| `heads/` | 已训练打分头（json 权重） |
| `box3/` | 实验分支快照（另一套 core/ops + 专门脚本） |
| `results_lme_*.jsonl` / `*.log` | 评测结果与运行日志 |

## 可验证性

规则版（不接嵌入模型）在 LME 500 题上的实测，逐题 `hit_rank` 见 `results_lme_rule_500.json`：

| 指标 | R@1 | R@3 | R@5 | R@10 | R@20 |
|---|---|---|---|---|---|
| 命中率 | 28.4% | 45.8% | 52.8% | 62.6% | 70.0% |

对照组结果在 `results_lme_m_rule100_qwen030.jsonl`（接嵌入的规则版），可直接按同口径算 R@k 对比。

复跑方式：

```sh
python3 test_core.py     # 核心单测：11 项全绿（ALL PASS）
python3 test_ops.py      # 算子单测；已知 1 条 link 类比反超用例在后续参数迭代后失效（待修）
python3 eval_lme.py      # 重跑 LME，结果写 results_lme_*.json（需自备 data/ 与语料）
```

## 未入库内容

以下体积大或属素材，需自行生成：

- `data/`（实时记忆库与嵌入缓存 sqlite，运行后自动生成）；
- `cache/qemb_lora.gguf`、`lora_emb_merged/`（合并后的嵌入微调权重）；
- `corpus/`（Trae / ZCode 会话导出语料）；
- 合并包 `*.zip`、`*.npz`、`*.safetensors`、`*.gguf`。

`lora_emb_adapter/` 只保留 PEFT 配置与说明，权重文件未收录。

## 配置

- 所有路径已改为 `~` 相对家目录写法，Python 侧使用 `os.path.expanduser`，按需改各脚本顶部常量（`DB`、`BASE`、`QMODEL`、`MISS` 等）。
- 嵌入基座默认 `Qwen3-Embedding-0.6B`（HF 版或 GGUF 版），需自行准备。
- 依赖：Python 3.10+、`numpy`、`requests`，训练脚本需 `torch` + `transformers` + `peft`。

## 跑法

```sh
python3 test_core.py     # 核心单测
python3 test_ops.py      # 算子单测（ALL PASS 即全绿）
python3 fieldd.py        # 起常驻记忆服务
python3 eval_lme.py      # LME 评测
```
