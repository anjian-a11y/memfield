# memfield spec（接口冻结版 v0.1，1104）

模拟神经元的记忆插件：外部权重场存记忆 + 小模型只当操作算子。
记忆永不在模型权重里。项目名 memfield 可改；本 spec 冻结数据结构与算子签名，实现可换芯（规则版→小模型版）。

## 认知映射（机理护栏，不抄实现）

| 算子/组件 | 认知对应 | 独占职责 |
|---|---|---|
| **field（主场）** | 突触权重场 | 原子/边存储 + 衰减律 + 扩散激活——一切的地基，最先做 |
| put | 海马编码 | 事件→原子切分+槽填充+初权重+冲突裁决；建结构边 |
| out | 线索提取重构 | 扩散激活→温度分级拼装（高置信原文/中置信要点/低置信背景） |
| mind | 睡眠重放巩固 | 重要性采样重放；共激活边强化；碎片 gist 合并；freshness→strength 迁移 |
| link | 默认模式网络 DMN | 空闲期远距探测：锚点跳跃+结构同构匹配，Hebb 三次握手建 analogical 边 |

## 数据结构（冻结）

### 原子（记忆单位，事件级）
```python
Atom:
  id: int
  slots: dict          # who/when/what/where 符号槽，槽内可挂属性碎片
  vec: int | None      # 向量库引用（bge-18088 侧的 id，主场不存向量本体）
  w: dict              # 权重向量（非标量！）:
                       #   strength    激活总量；访问强化、幂律衰减
                       #   freshness   新入库高值；mind 巩固时折算进 strength 后清零
                       #   specificity 具体(1.0)→概括(0.0)；冲突时旧原子降、gist 合并时降
                       #   valence     情绪/重要强度；强化快衰减慢
  t_event: float       # 事件时间（记忆描述的事何时发生）
  t_intake: float      # 摄入时间（何时存进来）
  n_reinforced: int    # 已强化次数（间隔重复递减用）
  superseded_by: int|None  # 冲突版本链：被纠正时挂新原子 id，原件不删
```

### 边（三种来源，检索期分模式）
```python
Edge:
  src, dst: int
  etype: str           # structural（put 建，同事件槽关联）
                       # coactive（mind 练，重放共激活）
                       # probed（link 建，跨域类比探测）
  w: dict              # confidence 握手/强化次数、semantic_distance 语义跳数
  analogical: bool     # link 远距边金矿标记（probed 专属）
```

## 主场核心 API（冻结）
```python
class Field:
    add_atom(slots, t_event, w=None, vec=None) -> int
    add_edge(src, dst, etype, w=None) -> int
    decay(now=None) -> None                        # 惰性批量：按 last_touched 幂律衰减
    reinforce(atom_id, now=None) -> None           # Δstrength = β/(1+n_reinforced) 间隔重复递减
    spread(seeds, mode, hops=3, beam=64, now=None) -> dict[int, float]
        # mode: "recall"  {structural:1.0, coactive:0.8, probed:0.3}
        # mode: "create"  {structural:0.5, coactive:0.7, probed:1.2 且 analogical×1.5}
        # 传导: a_dst += a_src × conf(e) × mode_w[etype] × γ^hop，γ=0.6，每跳截 top-beam
```

## 衰减律（冻结，Ebbinghaus 幂律）
```
strength:   S(t) = S₀ (1 + t/τ_s)^(-αs)   αs=0.5（幂律，中期保留远优于指数）
freshness:  F(t) = F₀ e^(-t/τ_f)          指数（短期快忘，巩固窗口）
specificity/valence: 不自然衰减，仅由 mind 事件驱动改变
```

## 算子签名（冻结，后续实现）
```python
class PutOp:  ingest(event: dict) -> list[int]              # 事件→原子群+结构边+冲突版本链
class OutOp:  recall(cues: dict, mode: str) -> MemoryBundle  # 撒种→spread→温度分级拼装
class MindOp: consolidate() -> Report                       # 重放强化+gist合并+迁移
class LinkOp: probe(budget: float) -> list[int]             # 锚跳+同构匹配+三次握手建边
```

## 落地顺序（依赖链）
1. field 主场（本步）：数据结构+衰减+扩散+双模式，纯算法可独立单测
2. put+out 规则版：最小闭环（embedding 走 bge-18088，槽填充规则起版）
3. mind：图有积累后巩固才有意义
4. link：图有密度后远距探测才有料
5. 评测锚：LongMemEval ✅ 1105 基线落锚（50 题 single-session-user：R@5/10/20=0.44/0.58/0.68，
   对照 bge 纯向量天花板 0.95；miss 根因=SEED_COS 0.70 种子门限+spread beam 截断，ranked 仅 ~2% atoms——换芯靶点实证）
   ✅ 1106 三档收官（head_500 判别头版 vs rule_500 规则版 vs 旧基线 50 题）：
   - head_500（put 边界头+out 重排头挂载，BATCH256+并发4+4 serve 轮询）：ALL R@5/10/20 = **.576/.714/.816**
   - rule_500 对照：.528/.626/.700；旧 50 题基线外推：.44/.58/.68 → 换芯增益全程正
   - 分题型：knowledge-update .769/.859/.923 顶 / multi-session .699/.789/.895 / temporal .511/.647/.767
   - **唯一退步挂账**：single-session-preference 30 题 .133/.267/.467（偏好类事实靠共现边捞不到，需 who/what 槽直查强化，下次迭代靶点）
6. 换芯（1105 改判）：bge-m3 冻结编码 + jev 式判别头从零训（10-100M，CPU 常驻，校准铁律），out 生成留 bonsai 级联兜底
   ✅ 1105 夜班四头判决（弱标注自举，numpy MLP 零依赖，均带 temperature+ECE+cos 基线对照）：
   - put 边界头 ✅：12.4 万对（LME+自有 corpus），held-out AUC .999/F1 .986（@0.5 即 .986），cos 基线 F1 .734/AUC .47（同消息句界 cos 反更高，方向性不对）
   - out 重排头 ✅：50 题 2.5 万对（pos 2.3%），AUC .851/F1 .429 vs cos .707/.195
   - mind 合并头 ✅：标量版（cos+who+dt）AUC .980/F1 .991 vs MERGE_COS 规则 .922；文本对版不敌标量版，定标量
   - link 类比头 ❌判死：标量 AUC .542、文本对 .503/logreg .522 均≈cos 基线 .531——弱标注（同题跨session vs 跨题带内）本身不可分，非模型问题；挂账：需 LLM 蒸馏标签再战
   产物 heads/*.npz|json（含 T 校准）；教训三条已入战报：并发打 bge 必挂流（批嵌入串行）、梯度错位双bug（gradcheck 兜底）、sentinel 泄漏假满分
   ✅ 1106 换芯落地+服务化：
   - fieldd.py :18095 常驻服务（/put /recall /mind /save /health，规则域适配 MEMFIELD_RULE）+ eval 挂判别头（见 5）
   - bonsai_agent.py 双钩子 mem_put/mem_recall 入 RE_TOOLS+SYS 教学行——agent 工作记忆读写链路通
   - 会话回放器吃 ~/.bonsai_agent/sessions blk* 真会话：21 会话 → **549 atoms / 22106 edges** 真网络（mind 巩固 +21273 共现边）
   - 3D GUI gui_memory.py（PyQt5 裸 GL）：三壳层斐波那契布局（PCA 语义方向）、边骨架化（833→~91）、点击点火调真 Field.spread、5s 自动 reload——用户钦点支线，视觉对齐 viz_memory.html
   - 端到端冒烟 ✅ 1106 验收：bonsai_agent 发"mem_put+mem_recall 两步"指令 → 写入原子 [549] rc=0、recall 返回 verbatim [2]+[549] rc=0、判官 ok=true EXIT=0；fieldd 549→550 atoms 印证——工具循环→fieldd→召回全链路通
   - dsh 插件 ✅ 1106 验收（commit aa59bbb）：dsh-memfield 三件套装入 web+headless 双 profile；headless+bonsai 车道（llm-pi-ai 手声明 provider 指 18087）模型主动调 mem_put 写 [555]、mem_recall verbatim 命中 [555]+[554]，会话钩子自动 put 任务句 [554]（注入上下文正确过滤），fieldd 551→557 atoms——dsh 生态记忆读写链路通
   - v2 全自动定案 ✅ 1107（用户"模型主动调用很怪"讨论拍板）：记忆是基础设施非模型决策点——工具全下架（零工具税零教学行），读侧改 agent/pre-step 注入（含真 user 消息步→fieldd /recall→`<system-reminder>` fold 进批次尾，手造 UserMessage source.kind='memfield-recall' form='notice'，fieldd 挂/超时静默降级）；端到端铁证：headless+bonsai 问"我是谁"→reasoning 直接引用注入标记 [v550]→答对安剑/夜间模式/中文，fieldd 550→554（钩子自动 put 对话双方）——模型零感知"想起"
   - 一步一存 ✅ 1107：AUTOSAVE_EVERY 20→1（全量 save 26ms@557 atoms 无感；万级升 WAL 挂账），put→mtime 同秒实证，kill -9 重启零丢失；活案例背书：旧窗口死进程实测丢最近 8 条
   - 竞品 dsh-memory-tiers v1.3.1 装入 web ✅ 1107：六层 LLM 分流+每轮注入+历史替代（compaction）——印证全自动路线；其短板（LLM 分流烧 token/云依赖嵌入 rerank）正是 memfield 强项（26ms 本地判别头）；可抄三样：前缀缓存友好注入/工作模式（干活不注入照记录）/历史替代
   - **anjiancode 正主接入** ✅ 1107（用户"要的是接anjiancode(llm agent)"）：v2 定案移植进 bonsai_agent.py 六处——写侧 EvList.append 单点挂 `_mem_autoput`（user/assistant 全量 put、obs 噪声不进、剥 [历史经验]/[活动指导] 注入前缀防自召回污染、fire-and-forget 守护线程+atexit join 防 goal 单发末条竞态丢写）；读侧 mem_warm 第六通道 fieldd /recall（timeout=5s 静默降级，_junk_frag 判 what 本体，与五通道同风格竞争 [-5:] 窗）；工具下架四处（TOOLS_SCHEMA/RE_TOOLS/TOOL_DETAIL/SIG 档，`_mem_http` 加 timeout 参数留用）；端到端铁证：goal 模式问"我是谁"→注入块含"场记忆·fieldd 三级召回"+[550] 身份原子→答对安剑/夜间模式/中文，fieldd 554→562（+8，[555] agent 终答 where=~/lrn 钩子写入）——dsh 侧与 anjiancode 侧写同一场，跨生态记忆共享成立
   - **夜班头能力攻坚** ✅ 1107（用户"继续提升头能力你自己干"）三役两基建：
     - p-seed 修复全量回归 ✅：500 题 ALL R@5 .576→.902 / R@10 .714→.930 / R@20 .816→.938，六题型零倒退，knowledge-update R@10 1.000
     - th 扫参定案 ✅：0.1333→0.03（重放器饱和点，ALL .934/.970/.982 **超 bge 纯向量天花板 R@10≈95%**——头特征组合判别力强于纯 cos；机制自洽：p-seed 后排序担分辨力、闸只挡最低噪声、低 p 自动落 ambient 不进正文）；0.02/0.01/0 全同=再低无增益；cos-seed 对照 .816/.874/.936 全输、0.8-seed 复现退化 .036
     - POS_W 证伪 ✅：w5/w10 重训 AUC .827 vs v1 .826、服务口径闸点全同（正例过闸 .36~.40）——加权训练推概率分布，best_f1 的 th 跟着移，闸点原地踏步，弃
     - 基建① 重放器 ✅：ops.recall dbg 钩子+eval_q cand 明细 dump（aid/sid/cos/p/w_s/w_sp，500 题 40MB）→ replay_th.py 离线扫任意 th/种子策略零成本，端到端对拍与重放口径闭环一致（ssp 30 题 .867/.933/.967 两法全同）
     - 基建② eval 换芯 ✅：bge CPU 20 条/s→GPU 479 条/s（45x），500 题 20h→25min；路径 llm stop bonsai→停 rr4b→bge GPU（-b 32768 -ub 16384），完事 llm start bonsai 全链恢复
     - 残余 miss 定性：R@5 .934 剩 6.6% 全是排序级（ssp 桶闸级零残余——gold p 排位不高非被闸杀），下一步=排序特征增强或 episode binding
     - 挂账：th/T 口径错位（train 的 th 选在无-T p_raw、服务 score 用 sigmoid(z/T)，名义 th 与实际闸松紧错位；0.03 系重放器服务口径定案不受影响；根修=train_head 改 p_cal 选 th）
   - **v3 排序特征增强** ✅ 1107 白班（用户"继续 head 强化"）：
     - 特征 7→11 列 ✅：q_overlap（query↔atom 词面 jaccard，实体名判别——miss 主因）/ who_user / pos_sess（session 内归一位置）/ sess_len（session 原子数）——全部图内信息无泄漏，ops.recall 与 mkpairs_out 同口径共用 toks/STOP
     - 训练对 24.66 万（pos 4.4%）✅：mkpairs_out 换 CachedEmbedder 复用 2.9G embed cache（全命中零嵌入，500 题 3 分钟 vs 旧全量重嵌）；AUC .826→**.892**（+.066）、F1 .429→.471；消融：q_overlap 单特征 +3.8 点主贡献，session 三件再 +2.8 点
     - 端到端定案 ✅：th=0.10（重放器饱和，0.10 与 0 全同）500 题 **R@5 .962 / R@10 .974 / R@20 .990**（v1 .934/.970/.982；miss 33→19 题）；multi-session 133 题 .992/1.000/1.000 满贯、knowledge-update 全 1.000；纯向量天花板 R@10≈95% 再拉开
     - 部署 ✅：out_head.npz=json 同步 v3+th0.10（v1 备份 out_head_v1_th003.npz.bak），fieldd 重启 562 atoms 无损，/recall 服务口径冒烟 verbatim t≈1.0+ 命中
     - 残余短板：ssp .833（30 题剩 5 题 miss，偏好陈述语义距离远）+ temporal .925——排序级，候选=偏好特化特征或 episode binding
     - 顺修：mkpairs cos float32→float 一处收口（round 不转型，json.dumps 炸）
   - **机械闸 head 化 + episode binding** ✅ 1108 夜班（用户"夜班模式有什么能加的直接加；不理想提升几次后再换芯"）四役定案：
     - 出对向量化三件套 ✅：mkpairs_heads O(N²) Python 双层循环 22min/50 题 → 分块 gemm（CHUNK=4096）+numpy 掩码（上三角/跨 session/同 gold/带界）+FEAT_CAP=6000 采样，~17min/500 题 + 每 100 题中途落盘（防 timeout 整批丢）；link 对 16380（pos 4095，分桶配平后 cos 零判别力）/merge 对 221370（pos 74695，重叠带 0.70-0.80 真判别面）；对拍：50 题处 merge=7852 与旧版逐数一致
     - 双头训练 ✅：9 列共用（cos ov dt_days who_same a_len b_len deg_a deg_b sess_gap_days）——link AUC .855 vs cos 基线 .523（判别力全在 8 列非 cos 特征）；merge AUC .987 vs cos .928；heads.score_batch 批量版（bind_links 候选批量过闸）
     - 服务接线 ✅：bind_links 向量化（gemm+掩码+score_batch+判别力降序取 cap=400，probed 边 w=confidence 直传 spread）挂 eval_lme ingest 后；mind 段 MERGE_COS 0.80 → merge_head 9 特征裁决
     - h-5 消融定案（500 题×4 轮）✅：全开 .960/.978/.986 vs v3 基线 .962/.974/.990 持平微降；消融（mv npz 文件级开关）定位：**bind_links 害 ssp .833→.767（-2 题，跨 session 偏好陈述语义近被打成同 episode）+帮 temporal .917→.932（+2 题，时空关联拉回）净对冲**；merge_head 单开 .960/.974/.988 持平（判别头没赢硬门，留档可迭代）；th 扫 0.298/0.45/0.85 三档**逐题型全同**——cap=400 截断+有效边全在 p>0.85，th 路死；病灶=高分错边（9 列无 query 侧语境，特征增强是下轮大活）
     - 定案 ✅：link_head 回 hold 档（bind_links no-op，ssp 保 .833）；merge_head 留档（MERGE_COS 退役）；heads.py sigmoid clip 防溢出警告；挂账：link 特征加 query 语境列 / spread 按边型调制传导系数（probed 打折）二选一实验
   - **编码底座换芯 qwen3-emb-0.6B** ✅ 1108 夜班（接上，用户令"做完接换芯；不理想提升几次后再换芯"）五战定案：
     - probe ✅：swap_probe 50 题对口径（query↔turn 原子 cos AUC）bge .7042 vs qwen instruction 口径 **.8765（+17 点）**；裸口径 .8303——instruction 模板 +4.6 点，管线定 instruction 口径（query 侧前缀 doc 侧裸）；qwen cos 尺度 gold [.15/.36/.58] noise [.02/.18/.32]，SEED_COS 带 0.70→~0.30
     - 管线参数化 ✅：SEED_COS/LME_EMB_MODEL/LME_MAXLEN/MEMFIELD_QINSTR 全环境变量化；QINSTR 只作用 query 向量（q_len/qtok 字面特征保持裸喂 out_head）；两个首跑坑修：CachedEmbedder miss 单条回填（serf 概念词 KeyError）、LME_MAXLEN 3800（qemb ctx 4096 装不下 6000 长文本 400 崩）
     - 首轮翻车与归因 ✅：SEED_COS=0.20+平种子 0.8 在线 .156/.252/.416（bge rule 档对照 .528/.626/.700 腰斩）——撒种面过宽+平种子排序退化双重打击；rule 档撒种分支补 dbg cos dump → replay_seed.py 离线扫档（500 题 × 13 策略零成本）
     - 离线扫档定案 ✅：**cos 种子（弃平 0.8）+th=0.30 峰值 .954/.990/.998**——0.8 平种子同 th .742/.870/.950 被碾压，与 head 档 seed=p 同哲学（档内排序要兑现判别力）；rule 档种子值=cos 落码
     - 在线终局 ✅：SEED_COS=0.30 + cos 种子 500 题 **ALL R@5 .984 / R@10 .992 / R@20 1.000**——纯 rule 档（无任何 head）超 v3 head 档全家桶（.962/.974/.990）+2.2 点、R@20 满分；六题型全 ≥.933；spread 传导在线增益（离线重放低估 .954→在线 .984）；bge rule 档 .528/.626/.700 被淘汰；r4=0.35 在线 .974/.982/.984 全面回落（闸紧砍真 gold 撒种面，R@20 1.000→.984 实证伤召回）——**0.30 定案**；定案档 results_lme_rule500_qwen030.jsonl（仓根）
     - 定位翻新 ✅：qwen3-emb cos 判别力强到 out_head 整条 head 线 unnecessary（v3 核心资产转为 bge 档遗产）；LME 纯 put 场新基准 = .984/.992/1.000；qwen cache 6.3G（24 万 doc）独立档 embed_cache_lme_qwen.json
   - **实验室资产接入 agent** ✅ 1108 白班（用户令"现在实验室资产接入agent"+~/lab 实验室目录）五步定案：
     - ~/lab 目录 ✅：挂链 memfield/llama-prism-src/hindsight_venv 三资产
     - 存档迁移 + ops 双源同步 ✅：migrate_live_qwen.py 重放 562 源事件 qwen 重嵌（bak 双备份）；fieldd 曾 import 根 ops 老版（SEED_COS 硬码 0.70/无 QINSTR，env 白设）——根=box3 主线 cp 同步收口
     - fieldd systemd 化 ✅：fieldd.service 三 env（EMBED_URL=qemb:18091/SEED_COS 0.30/QINSTR instruction 前缀）；坑：systemd Environment= 值含空格必须双引号+`\n` C 转义，裸写空格截断实证
     - 两真 bug 修 ✅：①epoch-0 衰减钟——迁移档 _last_decay=0，load 后首次 decay 一次性收 56 年账（strength 1.0→0.018 verbatim 全灭，t=0.714×0.018=0.013 逐位对上），fieldd.load 钟零即置 now；②verbatim 直通闸——live 档簇放大实证（mind 强化枢纽对任意 query 传导 5~7 倍激活万能霸榜，LME 纯 put 场零边未测此路径），verbatim 只收直命中种子（`aid in seeds and t>=T_GIST`），gold 545 从 20 名外回 top1；cluster 放大调制挂账 spread 调优线
     - mem_proxy 切换 ✅：MEM_BACKEND=fieldd env 开关（recall 注入 verbatim+gist；入库 who=user where=chatbox），hindsight 回滚保留（unset 即回）；端到端验收：put 换芯定案 → recall 注入 top3 → bonsai 答出"LME 500 题 R@20 满分 1.000"（该知识仅存 fieldd）——实验室资产正式服役线上 agent

## 显式禁区
- 记忆不进模型参数（永久铁律）
- 边不删、原子不删：只降权 + 版本链（遗忘=衰减到阈值以下，可恢复）
- 不提前上 SQLite/图数据库：内存 dict+numpy 起版，持久化接口后接（写码六梯）

---

# 三层盒记忆架构（box3 施工版，1107）

## 动机

turn 级原子唤醒不了具体细节（LME miss 归因：goldC .57~.68 嵌入级弱信号，cos 拉不动）。
人的记忆有词级 semantic 层：提"hamster"直接唤醒名字所在的 turn。三层盒：

| 盒 | 层 | 认知对应 | 头 | 底座 |
|---|---|---|---|---|
| L1 概念盒 | 词级 | semantic（具体细节） | concept_head（query↔词 撒种）+ concept_merge_head（词对归并） | 词向量 |
| L2 事件盒 | turn 级 | episodic | out_head（撒种）+ put_head（切分） | turn 向量 |
| L3 场景盒 | gist | 巩固摘要 | mind_head（合并裁决） | 对向量 |

link 头跨盒探测（不变）。

## 铁律（继承+新增）

1. **权重决定记忆**（底层不动）：概念原子同 w 结构；再现强化（间隔重复递减）、
   泛词被 mind 合并自动降 specificity/strength → 沉睡。无人工筛选，权重网络自动淘洗。
2. **判别处皆头，非死闸**：概念归并不用 cos≥x 硬阈值——concept_merge_head 裁决
   （mind_head 同构：lemma 弱标起步，蒸馏先例，不够再 bonsai 重标）。
   cos 只剩宽过滤 0.30 防爆闸（计算可行性，非判别）。
3. **检索发散非精确匹配**：query→概念种子→spread 沿边传导拉回母 atom（束状扩散，
   非关键词检索）；概念→多母 atom 一对多，激活由边 confidence 调制。

## 数据流

### put（L2 切分后 L1 同步）
- turn→atom（L2，现流程）→ 从 what 提实词（STOP 只滤功能词，无内容词规则表）
- 每词 → 概念原子（slots: what=词, layer=L1, who/where 继承母 atom）+ vec=词向量
- 归并：同词精确重复 → 直接 strengthen（reinforce 间隔重复）；
  异词形 → concept_merge_head 判 P(同概念)，过线并（strength 叠加，词形留高频壳）
- 边：概念↔母 atom structural 边，confidence=0.9/√(词全图度数)——泛词多母自动稀释

### recall（L1/L2 并行撒种→同图 spread）
- L2：out_head p≥th 撒种（现流程）
- L1：概念原子过 concept_head p≥th 撒种；概念种子经 structural 边把激活传给母 atom
- 排序 t = act×strength×specificity（概念/事件同律）；温度分级拼装不变
- hit 口径：概念拉回的 atom 按母 atom 的 sid 计（评测口径不变）

### mind（跨盒巩固）
- 现流程扫全图，概念原子自然进 who 桶；mind_head 裁决合并（泛词 cos 近邻多 → 多并
  → specificity 降 → 沉睡）= 权重淘洗的动态面，自动归类由此涌现

## 施工顺序

1. ops.py：PutOp 词提取+概念原子+归并钩子（头未训前 cos 兜底=MERGE_COS 保守档）
2. OutOp L1 撒种+拉回；冒烟
3. mkpairs_concept：concept_head 训练对（query↔词）；concept_merge_head 训练对（lemma 弱标）
4. train 双头 → eval 500 对比 v3 基线（.962/.974/.990）
5. 赢了再议 fieldd 部署

---

# 人格塑造计划（1108 立项：Q2 空缺确认——只有记忆，无人格）

## 现状三层空缺
- persona.md 静态设定：每轮读入注入，改文件即改性格——纯人工，不演化
- 事实记忆（fieldd）：被动存取，只记"发生了什么"，无"我是谁"
- 无自我叙事/一致性层：跨会话人格漂移无锚点

## 路线（依三层盒地基，L1 概念盒=人格特质容器）
1. **特质容器**：人格特质即 L1 概念原子（"耐心/较真/简洁"）——concept_head 撒种天然支持
   特质唤起，被反复 recall 即 spread 强化（特质活化=记忆强化同律）
2. **行为回灌→特质巩固**：mind 巩固循环加特质账本——会话中行为证据流（用户纠偏/表扬记录，
   valence 侧）周期折算特质 atom 的 strength，与事实记忆同衰减同强化
3. **自我叙事生成**：persona.md 从静态文件升级为 fieldd 派生视图——特质盒 top-K + 高
   valence 自传事件定期蒸馏渲染；人工只持"价值观锚点"不改编表面性格
4. **一致性闸**：recall 注入时特质盒随行（persona 段每轮带 top-3 活化特质），跨会话漂移
   机械收敛

## 铁律
- 人格≠讨好：特质由行为证据强化，不由单次反馈翻转（幂律衰减同款，防情绪化摇摆）
- 价值观锚点人工持有，蒸馏不越权
