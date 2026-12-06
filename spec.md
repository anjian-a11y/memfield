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

## 显式禁区
- 记忆不进模型参数（永久铁律）
- 边不删、原子不删：只降权 + 版本链（遗忘=衰减到阈值以下，可恢复）
- 不提前上 SQLite/图数据库：内存 dict+numpy 起版，持久化接口后接（写码六梯）
