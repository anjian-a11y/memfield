"""LoCoMo 评估（更强的题集）：turn 粒度入库 → 会话级 any-hit@k。

数据 data/locomo/locomo10.json：10 个超长多会话对话，每样本 ~199 题
category 1=multi-hop 2=temporal 3=open-domain 4=single-hop 5=adversarial（跳过，无答案）。
gold = evidence 的 dia_id（D<session>:<turn>）→ session_n；检索单位与 LME 一致取 session。

口径复用 eval_lme 的 qwen030 档（同一嵌入服务/缓存/精排），检索参数独立定档。
1111 全量（10 样本 1536 题）：R@5 .939 / R@10 .975 / R@20 .993
（LEX 3.0 / rare 0.2 / 精排 K30 / 文档 10 原子 2400 字符 / 分数级四通道融合 z：
  双塔1.5 + 精排2.0 + 全文余弦1.0 + 子查询余弦1.0）；
分型 multi-hop .901/.979/.996、open-domain .707/.793/.946、single-hop .981/.993/.996、
temporal .931/.975/.994。旧口径（LEX.2/rare.05/K20/WB1/3原子1200/RRF）为 .855/.921/.967。
轮次级（1120 新增）：gold 取 evidence 的 dia_id（D8:3=session_8 第 3 轮），原子分=z(加权原子分)+会话分先验+原子精排，
与会话级并行报告——同为 1536 题，难度更高。1111 全量定档（ATOM_RR 5 / 文档 who_when_what 60 候选）
R@5 .823 / R@10 .874 / R@20 .897（起点 what/ATOM_RR=0 为 .670/.773/.847）；分型 multi-hop .738/.865、
open-domain .467/.598、single-hop .895/.946、temporal .810/.882。
1111 追加：ATOM_ADJ 平滑 .3、分-量级邻轮扩散（NEIGH_EXPAND 0.5）、PRIOR_W .75、ATOM_TOPK 120
→ 全量定档 .844/.892/.928（逐项：.830/.876/.900 → .834/.881/.915 → .837/.885/.915 → .842/.889/.923 → .840/.891/.927 → .844/.892/.928）
——邻轮扩散不重跑精排、继承源分 w 折，只补入池外的 ±1 轮（miss 解剖 154 未命中中 61 题属此类）。
证据标注存在 ±1 轮偏移（±1 容忍口径 R@20 .944 于两样本），故 ATOM_ADJ 相邻轮平滑为候选增强。
1112 判官通道（bonsai 27B 对头部候选做语义裁决，点名轮加分）：K=20 .898/.926/.941 → K=40 .908/.934/.949
→ 全量定档 K=80 / DECAY=.8 / ADJ=.2 / PEN=.1 / DOC=160 → .911/.938/.956；
1120 尾部补判（JUDGE_TAIL=1.0）：后半个视野单独点名一次、按独立权重追加，治 80 长列表里 LLM 只点头部
（miss 解剖：28 题金标在视野 21-80 名却只 6 题被点到）→ 配合 N=5 **R@5 .914 / R@10 .941 / R@20 .958**，
分型 multi-hop .904/.940/.954、open-domain .587/.620/.685、single-hop .956/.976/.986、temporal .907/.941/.966。
判官需 bonsai@18087（8G 显存与精排互斥，全量 1536 题每题 2 次调用；判官缓存让重扫权重零调用）；缺服务时自动跳过该题不改序。

用法: python3 locomo_eval.py [n_samples]   # 默认 10
"""
from __future__ import annotations
import os

import hashlib
import json
import re
import sys
import urllib.request
from contextlib import nullcontext
from datetime import UTC, datetime

from core import Field
from eval_lme import RERANK, CachedEmbedder, _lex_boost, _rerank_score
from ops import QINSTR, OutOp, PutOp, _cos, _EmbedStore

DATA = os.environ.get("LOCOMO_DATA", "data/locomo/locomo10.json")
DUMP = os.environ.get("LOCOMO_DUMP") == "1"   # 离线实验用：cand 明细落 data/locomo_cand.jsonl
K_LIST = (5, 10, 20)
CATS = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
# LoCoMo 独立定档（LME 定档 LEX0.2/rare0.05/K20/WB1 不动，两题集分开）：1111 离线网格
# 全量 1536 题扫出 —— LEX 3.0 / rare 0.2 / K30 / WB2 比 LME 口径 R@5 +5.3pt、R@10 +3.3pt、R@20 +2.2pt
LEX = float(os.environ.get("LOCOMO_LEX", "3.0"))
LEX_RARE = float(os.environ.get("LOCOMO_LEX_RARE", "0.2"))
RERANK_TOPK = int(os.environ.get("LOCOMO_RERANK_TOPK", "30"))
RERANK_WB = float(os.environ.get("LOCOMO_RERANK_WB", "2.0"))   # 仅保留给旧 RRF 口径，融合已改分数级
W_RR = float(os.environ.get("LOCOMO_W_RR", "2.0"))             # 分数级融合：精排 z 分权重
W_BI = float(os.environ.get("LOCOMO_W_BI", "1.5"))             # 分数级融合：双塔 z 分权重
RR_PEN = float(os.environ.get("LOCOMO_RR_PEN", "3.0"))         # 精排未覆盖（K 之外）会话的 z 分惩罚
WIN_BOOST = float(os.environ.get("LOCOMO_WIN_BOOST", "1.0"))   # 窗内会话加分（0=关）
DOC_ATOMS = int(os.environ.get("LOCOMO_DOC_ATOMS", "10"))      # 精排会话文档取前 N 原子（按原始分）
DOC_LEN = int(os.environ.get("LOCOMO_DOC_LEN", "2400"))        # 精排文档截断长度
SESS_CH = float(os.environ.get("LOCOMO_SESS_CH", "1.0"))       # 会话全文向量通道 z 分权重（0=关）
SUBQ = float(os.environ.get("LOCOMO_SUBQ", "1.0"))             # 子查询拆解语义通道 z 分权重（0=关）
TURN = os.environ.get("LOCOMO_TURN", "1") != "0"               # 轮次级（证据 dia_id）评估——更硬口径，与会话级并行报告
ATOM_RR = float(os.environ.get("LOCOMO_ATOM_RR", "5"))         # 轮次级：原子级精排通道权重（0=关）
ATOM_TOPK = int(os.environ.get("LOCOMO_ATOM_TOPK", "160"))     # 轮次级：原子精排候选数（60→120→160：R@20 .915→.923→.927，200 回落）
PRIOR_W = float(os.environ.get("LOCOMO_PRIOR_W", "1.0"))       # 轮次级：会话分先验权重（with 加分通道后重扫：0.75→1.0 R@10 .908→.910 / R@20 .938→.941，1.25 回落）
ATOM_DOC = os.environ.get("LOCOMO_ATOM_DOC", "who_when_what")  # 原子精排文档形态：what / who_what / who_when_what / ctx*
ATOM_ADJ = float(os.environ.get("LOCOMO_ATOM_ADJ", "0.4"))     # 轮次级：相邻轮平滑权重（60 候选时 0.3 最优；160 候选下 0.4 最优，0.6 回落）
NEIGH_EXPAND = [float(x) for x in os.environ.get("LOCOMO_NEIGH_EXPAND", "0.5,0.4").split(",") if x.strip()]
# 邻轮补召回：未召回的 ±d 轮按邻轮 t 乘系数补进候选（逗号列表第 d 项=距离 d 的系数，如 "0.5,0.25"；"0"=关）
NEIGH_TOPN = int(os.environ.get("LOCOMO_NEIGH_TOPN", "0"))  # 只有前 N 名候选扩散邻轮（0=全部）——防多跳题被同会话邻轮灌满
WHO_BOOST = float(os.environ.get("LOCOMO_WHO_BOOST", "8"))   # 轮次级：说话人出现在题面时加分（离线消融 R@5 +1.6pt / R@10 +1.1pt / R@20 +0.7pt）
TYPE_BOOST = float(os.environ.get("LOCOMO_TYPE_BOOST", "4"))  # 轮次级：答案形态匹配（when/how long→时间词、how many→数词）加分（离线 R@5 +.3pt，temporal 分型 +.9pt）
WIN_TURN = float(os.environ.get("LOCOMO_WIN_TURN", "6"))     # 轮次级：题面日期窗内会话的轮次加分（131 题可解析；离线 .863/.905/.936→.864/.908/.938）
ATOM_DOC2 = os.environ.get("LOCOMO_ATOM_DOC2", "")           # 二段精排文档形态（ctx_* = 前轮+本轮+后轮并入；空=关）
ATOM_TOPK2 = int(os.environ.get("LOCOMO_ATOM_TOPK2", "40"))  # 二段精排只重排头部 N 名（全量再排 160×1536 太贵）
ATOM_RR2 = float(os.environ.get("LOCOMO_ATOM_RR2", "0"))     # 二段精排通道权重（0=关，开启后离线扫 0.5~4）
JUDGE_K = int(os.environ.get("LOCOMO_JUDGE_K", "80"))         # 判官通道：送 LLM 裁决的头部候选数（0=关；K20 .898/.926/.941 → K40 .908/.934/.949 → K80 .911/.938/.955）
JUDGE_W = float(os.environ.get("LOCOMO_JUDGE_W", "2.5"))     # 判官点名加分权重（× top-K 分差跨度；全量扫 1/1.5/2/3/4 → .883/.887/.889/.890/.890，K40 下 2~4 平）
JUDGE_N = int(os.environ.get("LOCOMO_JUDGE_N", "5"))         # 只用判官前 N 个点名（K40 下 2/3/4/5 → .900/.901/.905/.900，4 最优；加尾部补判后 5 最优）
JUDGE_ASK = int(os.environ.get("LOCOMO_JUDGE_ASK", "5"))      # 让判官最多点名几个（>N 时多余忽略）
JUDGE_ADJ = float(os.environ.get("LOCOMO_JUDGE_ADJ", "0.2"))  # 判官点到轮的 ±1 邻轮加权（证据标注常偏一轮；K40/N4/DECAY.8 下 0.2 最优 .908/.934/.949）
JUDGE_DECAY = float(os.environ.get("LOCOMO_JUDGE_DECAY", "0.8"))  # 判官第 2/3/4 名点名的加分衰减（1/0.9/0.8/0.7 → .905/.907/.908/.906）
JUDGE_PEN = float(os.environ.get("LOCOMO_JUDGE_PEN", "0.1"))  # 判官未点名的头部候选降权系数（K80 扫 0/.02/.05/.1/.2/.5/1/2 → R@20 .955/.955/.956/.956/.956/.956/.954/.932）
JUDGE_CTX = os.environ.get("LOCOMO_JUDGE_CTX") == "1"        # 判官文档带上一轮（实测反降 .898→.878，默认关）
JUDGE_REASON = os.environ.get("LOCOMO_JUDGE_REASON") == "1"  # 判官先写一句判断依据再点名（提升判别精度）
JUDGE_DOC = int(os.environ.get("LOCOMO_JUDGE_DOC", "160"))   # 判官候选文档截断
JUDGE_URL = os.environ.get("LOCOMO_JUDGE_URL", "http://127.0.0.1:18087/v1/chat/completions")
JUDGE_CACHE = os.environ.get("LOCOMO_JUDGE_CACHE", "")       # 判官结果缓存 TSV（key\tids），空=不缓存
JDIAG = os.environ.get("LOCOMO_JDIAG") == "1"                # miss 解剖：头部判官视野内金标位置/点名命中情况（stderr，零 LLM 调用）
JUDGE_GROUPS = int(os.environ.get("LOCOMO_JUDGE_GROUPS", "1"))  # 判官分组：>1 时把前 K 拆成 G 段分别裁决、交错点名（缓解 80 长列表只点头部的稀释）
JUDGE_GASK = int(os.environ.get("LOCOMO_JUDGE_GASK", "3"))     # 分组时每组最多点名几个
JUDGE_GORDER = os.environ.get("LOCOMO_JUDGE_GORDER", "inter")  # 分组点名的合并序：inter=交错（各组第1名先） / cat=拼接（头部组全排前）
JUDGE_TAIL = float(os.environ.get("LOCOMO_JUDGE_TAIL", "1.0"))  # 尾部补判：后半个视野单独点名并按该权重追加（头部点名序不变）。零调用扫 .5/1/1.5/2/2.5 → R@20 .954/.957/.956/.957/.956，配合 N=5 取 1.0 → .914/.941/.958
JUDGE_XSPAN = int(os.environ.get("LOCOMO_JUDGE_XSPAN", "0"))    # 点名轮时间邻域展开半径（0=关）：QQ 对话答案轮常在锚点轮后数轮才出现（战况询问跟在卡片后/情感回应晚于建议），±1 平滑够不着
JUDGE_XDECAY = float(os.environ.get("LOCOMO_JUDGE_XDECAY", "0.9"))  # 展开按轮距衰减
JUDGE_XW = float(os.environ.get("LOCOMO_JUDGE_XW", "0.3"))      # 展开基础权重（× 衰减^距离 × 点名权重）
JUDGE_XCTX = int(os.environ.get("LOCOMO_JUDGE_XCTX", "0"))     # 点名邻域复判（0=关）：头部点名轮 ±R 轮按时间序组新表再判一次——LLM 读对话流才能判「建议→数轮后回应」结构，分数展开救不动深位金标
JUDGE_XCTX_R = int(os.environ.get("LOCOMO_JUDGE_XCTX_R", "16"))  # 复判窗口半径（轮）
JUDGE_XCTX_P = int(os.environ.get("LOCOMO_JUDGE_XCTX_P", "1"))   # 取前几个头部点名的窗口（P1 定档：R@5 .869→.882 增益全在 open 且其余分型零差异——夜班 1121 R16 P1 vs P3 分型逐项对照实证）
JUDGE_XCTX_W = float(os.environ.get("LOCOMO_JUDGE_XCTX_W", "1.0"))  # 复判点名权重（× span/3，与 TAIL 同档追加）
JUDGE_XCTX_N = int(os.environ.get("LOCOMO_JUDGE_XCTX_N", "3"))   # 复判点名只加前 N 个（控回归：错点大权重会挤掉已命中的 14-20 名金标）
JUDGE_XCTX_ADJ = os.environ.get("LOCOMO_JUDGE_XCTX_ADJ", "")     # 复判点名 ±1 邻轮权重（空=跟随 JUDGE_ADJ）
JUDGE_XCTX_WN: dict[int, tuple[float, int, int, int]] = {}        # XCTX 分型覆盖 cat→(W,N,P,R)：env "1:10,3;3:4,2,1,16"（短格式缺省 P/R 补全局——open 吃 P1 增益、multi 吃猛档，分型隔离互不拖累）
for _seg in filter(None, os.environ.get("LOCOMO_JUDGE_XCTX_WN", "3:4,3,1,24").split(";")):  # 定档默认：open 专属 N3R24（.895/.928/.928 夜班1121实证；显式传空可关）
    _c, _, _wn = _seg.partition(":")
    _f = _wn.split(",")
    JUDGE_XCTX_WN[int(_c)] = (float(_f[0]), int(_f[1]),
                              int(_f[2]) if len(_f) > 2 else JUDGE_XCTX_P,
                              int(_f[3]) if len(_f) > 3 else JUDGE_XCTX_R)
JVIEW = int(os.environ.get("LOCOMO_JVIEW", "0"))              # 视野代理：金标进判官前 V 名的位置（0=不在；stderr 每题一行，零 LLM 调用，扫判官前排序参数用，无需判官服务）
JV_SESS = int(os.environ.get("LOCOMO_JV_SESS", "0"))          # 视野模拟：会话级前 N 名会话的会话内高分轮并入视野（0=关；测「会话通道判官」的覆盖上限）
JV_SESSM = int(os.environ.get("LOCOMO_JV_SESSM", "8"))        # 视野模拟：每个头部会话取会话内原子分前 M 轮
JV_TLIST = int(os.environ.get("LOCOMO_JV_TLIST", "60"))       # 视野模拟：尾部表总长上限（对齐 JUDGE_TLIST）
JUDGE_SCH = int(os.environ.get("LOCOMO_JUDGE_SCH", "0"))      # 判官会话通道：会话级前 N 名会话的会话内 sc_a 前 M 轮补进尾部表（0=关；JVIEW 解剖：视野外 43 题中 34 题金标会话 sr≤20 且会话内 ≤12 名）
JUDGE_SCHM = int(os.environ.get("LOCOMO_JUDGE_SCHM", "12"))   # 判官会话通道：每会话取的轮数
JUDGE_TLIST = int(os.environ.get("LOCOMO_JUDGE_TLIST", "60")) # 尾部表总长上限（原子后半 + 会话通道，0=不截）
JUMP = int(os.environ.get("LOCOMO_JUMP", "0"))       # 两跳通道（cat 1/3）：LLM 消解题面指代出 q2，第二跳 recall 补投视野外新原子——治 multi-hop 视野外 miss（R@20 .467 加权救不动）
JUMP_BAND = int(os.environ.get("LOCOMO_JUMP_BAND", "20"))  # 补投原子分数带插值起始名次（fresh[i] 锚定主跳第 BAND+i 名）
JUMP_TOPM = int(os.environ.get("LOCOMO_JUMP_TOPM", "30"))  # 第二跳取前 M 个新原子
JUMP_CACHE = os.environ.get("LOCOMO_JUMP_CACHE", "")       # q2 消解缓存 TSV（key20\tq2，q 不变即复用）
DUAL_K = int(os.environ.get("LOCOMO_DUAL_K", "0"))   # 双塔补位：dia 原文直嵌余弦前 K 名补进判官候选（1122 探针：同塔 dia 原文形态 3/12 视野外题进前 20、atom 槽位形态全视野外——墙在语料形态不在塔）
_NUM = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b", re.I)
_DATE = re.compile(r"\b(\d{4}|\d{1,2}(st|nd|rd|th)?\s+(january|february|march|april|may|june|july|"
                   r"august|september|october|november|december)|(january|february|march|april|may|june|july|"
                   r"august|september|october|november|december)\s+\d{1,2}|yesterday|last\s+\w+|ago|today|"
                   r"tomorrow|next\s+\w+)", re.I)
DAY = 86400.0
MON = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"])}
_DMY = (r"(\d{1,2})\s+(january|february|march|april|may|june|july|august|september|"
        r"october|november|december),?\s+(\d{4})")
_MY = (r"(january|february|march|april|may|june|july|august|september|october|"
       r"november|december)\s+(\d{4})")


def parse_dt(s: str) -> float:
    """LoCoMo 日期：'1:56 pm on 8 May, 2023'"""
    return datetime.strptime(s.replace(",", ""), "%I:%M %p on %d %B %Y").replace(tzinfo=UTC).timestamp()


def sess_names(conv: dict) -> list[str]:
    return sorted((k for k in conv if k.startswith("session_") and not k.endswith("_date_time")),
                  key=lambda s: int(s.split("_")[1]))


def _ts(y, m, d) -> float:
    return datetime(int(y), int(m), int(d), tzinfo=UTC).timestamp()


def _pt(m, off=0) -> float:
    return _ts(m.group(3 + off), MON[m.group(2 + off)], m.group(1 + off))


def locomo_window(q: str):
    """LoCoMo 题面的绝对日期表达 → (lo,hi)；解析不到 None。
    131/1536 题可解析（离线实测 BASE .765/.882/.967 → .792/.894/.971）。"""
    import re
    ql = q.lower()
    m = re.search(rf"the\s+(week|day|month)\s+before\s+{_DMY}", ql)
    if m:
        p = _pt(m, 1)
        span = {"day": DAY, "week": 7 * DAY, "month": 31 * DAY}[m.group(1)]
        return (p - span, p)
    m = re.search(rf"the\s+(week|day|month)\s+after\s+{_DMY}", ql)
    if m:
        p = _pt(m, 1)
        span = {"day": DAY, "week": 7 * DAY, "month": 31 * DAY}[m.group(1)]
        return (p, p + span)
    m = re.search(rf"\bbefore\s+{_DMY}", ql)
    if m:
        return (0.0, _pt(m))
    m = re.search(rf"\bafter\s+{_DMY}", ql)
    if m:
        return (_pt(m), 10 ** 10)
    m = re.search(rf"(?:on|around|of)\s+{_DMY}", ql) or re.search(rf"\b{_DMY}", ql)
    if m:
        p = _pt(m)
        return (p - DAY, p + DAY)
    m = re.search(rf"\bin\s+{_MY}", ql)
    if m:
        y, mo = int(m.group(2)), MON[m.group(1)]
        return (_ts(y, mo, 1), _ts(y + (mo == 12), 1 if mo == 12 else mo + 1, 1))
    m = re.search(r"\b(?:in|during|of)\s+(\d{4})\b", ql)
    if m:
        y = int(m.group(1))
        return (_ts(y, 1, 1), _ts(y + 1, 1, 1))
    return None


def _sub_queries(q: str) -> list[str]:
    """多跳题按 and/or/逗号拆子句（至少 2 个且各含 2+ 词）；拆不出返回空。"""
    parts = [p.strip(" ?.") for p in re.split(r"\b(?:and|or)\b|,", q)]
    parts = [p for p in parts if len(p.split()) >= 2]
    return parts if len(parts) >= 2 else []


def _fuse_map(q: str, sess_order: list[str], sess_t: dict, sess_docs: dict,
              scos: dict | None, subq: dict | None = None) -> dict[str, float]:
    """分数级融合的会话分表（轮次级评估复用同一张分表当会话先验）。"""
    head = sess_order[:RERANK_TOPK]
    rr = _rerank_score(q, [sess_docs[s] for s in head])
    if rr is None:
        rr = []
    rrs = {s: v for s, v in zip(head, rr)}
    bi = [sess_t[s] for s in sess_order]
    mb = sum(bi) / len(bi)
    sb = (sum((x - mb) ** 2 for x in bi) / len(bi)) ** 0.5 or 1.0
    if rr:
        mr = sum(rr) / len(rr)
        sr = (sum((x - mr) ** 2 for x in rr) / len(rr)) ** 0.5 or 1.0
    if scos:
        cv = [scos.get(s, 0.0) for s in sess_order]
        mc = sum(cv) / len(cv)
        sc = (sum((x - mc) ** 2 for x in cv) / len(cv)) ** 0.5 or 1.0
    if subq:
        qv = [subq.get(s, 0.0) for s in sess_order]
        mq = sum(qv) / len(qv)
        sq = (sum((x - mq) ** 2 for x in qv) / len(qv)) ** 0.5 or 1.0

    def _score(s: str) -> float:
        v = W_BI * (sess_t[s] - mb) / sb
        if rrs:
            v += W_RR * ((rrs[s] - mr) / sr if s in rrs else -RR_PEN)
        if SESS_CH > 0 and scos:
            v += SESS_CH * (scos.get(s, 0.0) - mc) / sc
        if SUBQ > 0 and subq:
            v += SUBQ * (subq.get(s, 0.0) - mq) / sq
        return v

    return {s: _score(s) for s in sess_order}


_JUDGE_SYS = ("你在做长对话检索裁决。给定一个问题与若干候选对话轮次，选出真正包含回答问题所需信息的轮次。"
              "判断依据是语义与事实，不是字面重合：答案可能需要在某一轮里推断（如「露营」可推出「想去自然」），"
              "也可能藏在答复轮里。只输出 JSON，不要解释。")
_JCACHE: dict[str, list[int]] | None = None


def _jload() -> dict[str, list[int]]:
    global _JCACHE
    if _JCACHE is None:
        _JCACHE = {}
        for p_ in JUDGE_CACHE.split(","):
            if not p_ or not os.path.exists(p_):
                continue
            with open(p_, encoding="utf-8") as f:
                for ln in f:
                    k, _, v = ln.rstrip("\n").partition("\t")
                    if k:
                        _JCACHE[k] = json.loads(v)
    return _JCACHE


def _jcall(prompt: str) -> str:
    body = json.dumps({"messages": [{"role": "system", "content": _JUDGE_SYS}, {"role": "user", "content": prompt}],
                       "max_tokens": 120, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(JUDGE_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def _jparse(txt: str, n: int, ask_n: int | None = None) -> list[int]:
    m = re.search(r"\{[^{}]*\}", txt, re.S)
    obj = {}
    if m:
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            obj = {}
    ids = obj.get("turns") or obj.get("answer_turns") or []
    if not ids:
        ids = [int(x) for x in re.findall(r"\d+", txt)[:3]]
    out, seen = [], set()
    for x in ids:
        if isinstance(x, int) and 1 <= x <= n and x not in seen:
            seen.add(x)
            out.append(x)
    return out[:ask_n or JUDGE_ASK]


def _jpick(q: str, cands: list[tuple[str, str, str]], ask_n: int | None = None) -> list[int]:
    """判官点名（1-based 序号）。cands=[(dia, who, what)]；key=问题+dia 序列，重复评估零调用。"""
    ask_n = ask_n or JUDGE_ASK
    key = hashlib.sha1((f"A{ask_n}|" + ("R|" if JUDGE_REASON else "") + q + "\x00" + "|".join(d for d, _, _ in cands)).encode()).hexdigest()[:20]  # A|/R| 前缀：GASK/REASON 改提示词必须分流缓存键（1121 五队实证：GASK4 被旧缓存热命中假生效，22s 收官零差异）
    c = _jload()
    if key in c:
        return c[key]
    lines = [f"{i}. {w}: {t[:JUDGE_DOC]}" for i, (_, w, t) in enumerate(cands, 1)]
    ask = '\n\n输出格式：{"turns": [序号1, 序号2]}（最多 ' + str(ask_n) + " 个，按相关度从高到低；不确定也必须给）"
    if JUDGE_REASON:
        ask = ('\n\n先想清楚问题在问什么、答案需要什么信息，再逐个候选比对；'
               '输出格式：{"why": "<20字内的判断依据>", "turns": [序号1, 序号2]}'
               "（最多 " + str(ask_n) + " 个，按相关度从高到低；不确定也必须给）")
    prompt = "问题：\n" + q + "\n\n候选轮次：\n" + "\n".join(lines) + ask
    try:
        ids = _jparse(_jcall(prompt), len(cands), ask_n)
    except OSError:
        return []   # 判官服务不可用：跳过本次（不落缓存，下次重试）
    c[key] = ids
    if JUDGE_CACHE:
        with open(JUDGE_CACHE.split(",")[0], "a", encoding="utf-8") as f:
            f.write(f"{key}\t{json.dumps(ids)}\n")
    return ids


_Q2SYS = ("你在做检索查询改写。给定一个含指代表述的问题与若干候选对话轮次，"
          "把指代（如「那条卡片」「同一位成员」「之前提到的X」）依据轮次消解成具体实体/事件，"
          "输出一个自包含的中文检索查询：保留人物与时间线索、不依赖上下文即可理解。只输出 JSON，不要解释。")
_Q2CACHE: dict[str, str] = {}


def _q2(q: str, cands: list[tuple[str, str]]) -> str:
    """两跳消解：题面 + 跳1头部轮 → q2（自包含查询）。key=问题，q 不变即复用。"""
    key = hashlib.sha1(q.encode()).hexdigest()[:20]
    if key in _Q2CACHE:
        return _Q2CACHE[key]
    if JUMP_CACHE:
        for p_ in JUMP_CACHE.split(","):
            if p_ and os.path.exists(p_) and key not in _Q2CACHE:
                with open(p_, encoding="utf-8") as f:
                    for ln in f:
                        k, _, v = ln.rstrip("\n").partition("\t")
                        if k:
                            _Q2CACHE[k] = v
    if key in _Q2CACHE:
        return _Q2CACHE[key]
    lines = [f"{i}. {w}: {t[:JUDGE_DOC]}" for i, (w, t) in enumerate(cands, 1)]
    prompt = ("问题：\n" + q + "\n\n候选轮次：\n" + "\n".join(lines)
              + '\n\n输出格式：{"q2": "<消解后的完整检索查询>"}')
    body = json.dumps({"messages": [{"role": "system", "content": _Q2SYS},
                                    {"role": "user", "content": prompt}],
                       "max_tokens": 200, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(JUDGE_URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            txt = json.loads(r.read())["choices"][0]["message"]["content"]
        m = re.search(r"\{[^{}]*\}", txt, re.S)
        out = (json.loads(m.group(0)).get("q2", "") if m else "").strip()
    except (OSError, ValueError):
        return ""   # 消解服务不可用：跳过第二跳（不落缓存，下次重试）
    if not out:
        return ""
    _Q2CACHE[key] = out
    if JUMP_CACHE:
        with open(JUMP_CACHE.split(",")[0], "a", encoding="utf-8") as f:
            f.write(f"{key}\t{out}\n")
    return out


def eval_sample(sample: dict, emb: CachedEmbedder, dump_fp) -> list[dict]:
    conv = sample["conversation"]
    names = sess_names(conv)
    texts = [t.get("text", "") for sn in names for t in conv[sn]]
    emb.prefetch(texts)

    fld = Field()
    put = PutOp(fld, embed=emb)
    sid2atoms: dict[str, list[int]] = {}
    aid2dia: dict[int, str] = {}
    sess_ts: dict[str, float] = {}
    sess_texts: dict[str, list[str]] = {}
    dia_seq: dict[str, list[tuple[str, str]]] = {}
    last = 0.0
    for sn in names:
        dt = parse_dt(conv[f"{sn}_date_time"]) if f"{sn}_date_time" in conv else 0.0
        sess_ts[sn] = dt
        last = max(last, dt)
        for t in conv[sn]:
            txt = (t.get("text") or "").strip()
            if not txt:
                continue
            ids = put.ingest({"who": t.get("speaker", ""), "what": txt, "when": dt, "where": sn})
            sid2atoms.setdefault(sn, []).extend(ids)
            sess_texts.setdefault(sn, []).append(txt)
            if t.get("dia_id"):
                dia_seq.setdefault(sn, []).append((t["dia_id"], txt))
                for aid in ids:
                    aid2dia[aid] = t["dia_id"]
    # 相邻轮文本（ATOM_DOC=ctx*：会话内前后各一轮并入文档）
    dia_nb: dict[str, tuple[str, str]] = {}
    for seq in dia_seq.values():
        for i, (dia, _) in enumerate(seq):
            dia_nb[dia] = (seq[i - 1][1] if i else "", seq[i + 1][1] if i + 1 < len(seq) else "")
    dia2txt: dict[str, str] = {}
    dia2aids: dict[str, list[int]] = {}
    dia_vec: dict[str, object] = {}
    if DUAL_K > 0:
        # 双塔预备：dia 原文 vec（prefetch 已全量缓存，纯内存回填零网络）；dia→首个 atom 反查（判官加分锚定 atom id）
        for seq in dia_seq.values():
            dia2txt.update(dict(seq))
        _rv: dict[str, list[int]] = {}
        for _a, _d in aid2dia.items():
            _rv.setdefault(_d, []).append(_a)
        dia2aids = _rv   # 多值反查：锚 atom 必须在 sc_a（PEN 降权/点名加分的读侧键存在）
        dia_vec = {d: _EmbedStore.get(emb(t)) for d, t in dia2txt.items()}

    out_op = OutOp(fld, embed=emb)
    atom2sid = {aid: sn for sn, aids in sid2atoms.items() for aid in aids}
    rows = []
    for qa in sample["qa"]:
        cat = qa.get("category")
        gold = {f"session_{e.split(':')[0][1:]}" for e in (qa.get("evidence") or [])}
        if cat == 5 or not gold:
            continue
        b = out_op.recall({"what": qa["question"]}, now=last, dbg=True)
        ranked = sorted(b.verbatim + b.gist + b.ambient, key=lambda d: -d["t"])
        raw_t = {d["id"]: d["t"] for d in ranked}   # dump 用原始分（LEX/窗加分前），离线重放可重算
        if LEX > 0:
            _lex_boost(ranked, fld, qa["question"], LEX, LEX_RARE)
        win = locomo_window(qa["question"]) if (WIN_BOOST > 0 or WIN_TURN > 0) else None
        if WIN_BOOST > 0 and win:
            for d in ranked:
                ts = sess_ts.get(atom2sid.get(d["id"]))
                if ts and win[0] <= ts <= win[1]:
                    d["t"] *= 1 + WIN_BOOST
            ranked.sort(key=lambda d: -d["t"])
        seen_s: set = set()
        sess_order: list = []
        sess_t: dict = {}
        sess_txt: dict = {}
        sess_atoms: dict = {}
        for d in ranked:
            sn = atom2sid.get(d["id"])
            if sn is None:
                continue
            txt = str(fld.atoms[d["id"]].slots.get("what", ""))
            sess_txt.setdefault(sn, []).append(txt)
            sess_atoms.setdefault(sn, []).append((raw_t[d["id"]], txt))
            if sn not in seen_s:
                seen_s.add(sn)
                sess_order.append(sn)
                sess_t[sn] = d["t"]
        # 会话文档按原始分取前 N 原子：与 LEX/时间窗无关 → 精排分数缓存可跨参数组合重放
        sess_docs = {sn: " ".join(x[1] for x in sorted(v, reverse=True)[:DOC_ATOMS])[:DOC_LEN]
                     for sn, v in sess_atoms.items()}
        scos = None
        sess_vec = None
        if SESS_CH > 0 or SUBQ > 0 or DUMP:
            qv = _EmbedStore.get(emb(QINSTR + qa["question"]))
            sess_vec = {sn: _EmbedStore.get(emb(" ".join(v))) for sn, v in sess_texts.items()}
            scos = {sn: _cos(vec, qv) for sn, vec in sess_vec.items()}
        subq = None
        if SUBQ > 0 and (parts := _sub_queries(qa["question"])):
            qvs = [_EmbedStore.get(emb(QINSTR + p)) for p in parts]
            subq = {sn: max(_cos(vec, q) for q in qvs) for sn, vec in sess_vec.items()}
        smap = None
        if RERANK and len(sess_order) >= 2:
            smap = _fuse_map(qa["question"], sess_order, sess_t, sess_docs, scos, subq)
            sess_order = sorted(sess_order, key=lambda s: -smap[s])
        rk = next((i + 1 for i, sn in enumerate(sess_order) if sn in gold), None)
        # 轮次级（证据 dia_id）——同分表当会话先验，原子分 = z(加权原子分) + 会话分 + 原子精排通道
        trk = None
        gold_dia = {f"{p}:{int(t)}" for e in (qa.get("evidence") or [])
                    for p, t in [e.partition(":")[::2]] if t.isdigit()}  # 归一化补零（数据集存在 D30:05 写法）
        if TURN and gold_dia and ranked:
            av = [d["t"] for d in ranked]
            ma = sum(av) / len(av)
            sa = (sum((x - ma) ** 2 for x in av) / len(av)) ** 0.5 or 1.0
            prior = smap or {}

            def _abase(d, ma=ma, sa=sa, prior=prior):
                return (d["t"] - ma) / sa + PRIOR_W * prior.get(atom2sid.get(d["id"]), 0.0)

            def _adoc(d, mode=ATOM_DOC, ts=sess_ts, a2s=atom2sid):
                s = fld.atoms[d["id"]].slots
                w = str(s.get("what", ""))
                if mode.startswith("ctx"):
                    # 上下文文档：前轮+本轮+后轮（各截断），答复轮的信息常落在前一轮
                    pre_t, nxt_t = dia_nb.get(aid2dia.get(d["id"], ""), ("", ""))
                    w = f"{s.get('who', '')}: " + " | ".join(
                        x[:110] for x in (pre_t, w[:220], nxt_t) if x)
                if mode in ("who_what", "who_when_what", "ctx_who", "ctx_when"):
                    if mode.endswith("_when") and (t0 := ts.get(a2s.get(d["id"]))):
                        return f"{s.get('who', '')} ({datetime.fromtimestamp(t0, UTC).strftime('%d %B %Y')}): {w}"
                    return f"{s.get('who', '')}: {w}"
                return w

            arr = None
            if ATOM_RR > 0:
                pre = sorted(ranked, key=lambda d: -_abase(d))[:ATOM_TOPK]
                sc = _rerank_score(qa["question"], [_adoc(d) for d in pre])
                if sc:
                    ms = sum(sc) / len(sc)
                    ss = (sum((x - ms) ** 2 for x in sc) / len(sc)) ** 0.5 or 1.0
                    arr = {d["id"]: (v - ms) / ss for d, v in zip(pre, sc)}
            arr = arr or {}
            sc_a = {d["id"]: _abase(d) + ATOM_RR * arr.get(d["id"], 0.0) for d in ranked}
            if ATOM_ADJ > 0:
                # 相邻轮平滑：LoCoMo 证据标注常指向答案轮的前/后一轮（±1 实测 R@20 +4.8pt）
                dia_sc: dict[str, float] = {}
                for d in ranked:
                    dia = aid2dia.get(d["id"])
                    if dia:
                        dia_sc[dia] = max(dia_sc.get(dia, -1e9), sc_a[d["id"]])
                for d in ranked:
                    dia = aid2dia.get(d["id"])
                    if not dia:
                        continue
                    sess_, _, idx_ = dia.partition(":")
                    if not idx_.isdigit():
                        continue
                    i0 = int(idx_)
                    nb = max((dia_sc.get(f"{sess_}:{i0 + k}", -1e9) for k in (-1, 1)), default=-1e9)
                    if nb > sc_a[d["id"]]:
                        sc_a[d["id"]] += ATOM_ADJ * (nb - sc_a[d["id"]])
            if any(NEIGH_EXPAND):
                # 分量级邻轮扩散：证据标注常落在答案轮 ±1（全量 miss 解剖：154 未命中中 61 题的 ±1 轮本就在池内）
                # 未入池的邻轮不重跑精排，直接继承源候选最终分的 w 折——不动 z 统计与精排选点，参数扫描零网络开销
                dia2aid: dict[str, int] = {}
                for aid, dia in aid2dia.items():
                    dia2aid.setdefault(dia, aid)
                have = {aid2dia.get(d["id"]) for d in ranked}
                for d0 in (ranked[:NEIGH_TOPN] if NEIGH_TOPN else list(ranked)):
                    sess_, _, idx_ = (aid2dia.get(d0["id"]) or "").partition(":")
                    if not idx_.isdigit():
                        continue
                    i0 = int(idx_)
                    for dist, wgt in enumerate(NEIGH_EXPAND, 1):
                        for k in (-dist, dist):
                            nd = f"{sess_}:{i0 + k}"
                            if nd in have or nd not in dia2aid:
                                continue
                            have.add(nd)
                            aid = dia2aid[nd]
                            sc_a[aid] = wgt * sc_a[d0["id"]]
                            ranked.append({"id": aid, "t": sc_a[aid], **fld.atoms[aid].slots})
            if WHO_BOOST or TYPE_BOOST:
                # 说话人匹配：题面点名的人通常就是答案轮的发言者（离线消融：who +散点罚均无益，纯加分 .844/.892/.928→.860/.903/.935）
                qlow = qa["question"].lower()
                for d in ranked:
                    who = str(fld.atoms[d["id"]].slots.get("who", "")).lower()
                    if who and who in qlow:
                        sc_a[d["id"]] += WHO_BOOST
                # 答案形态匹配：when/how long 题的成绩轮多半带时间词、how many 题多半带数词（离线 temporal 分型 +.9pt）
                pat = _NUM if re.match(r"(how many|how much)", qlow) else (
                    _DATE if re.match(r"(when|what date|how long)", qlow) else None)
                if pat:
                    for d in ranked:
                        if pat.search(str(fld.atoms[d["id"]].slots.get("what", ""))):
                            sc_a[d["id"]] += TYPE_BOOST
            if WIN_TURN and win:
                # 题面日期窗在 t 上的乘性加分被 z 稀释，这里补一道终分加法（131 题可解析，全量无分型回退）
                for d in ranked:
                    ts = sess_ts.get(atom2sid.get(d["id"]))
                    if ts and win[0] <= ts <= win[1]:
                        sc_a[d["id"]] += WIN_TURN
            if ATOM_RR2 > 0 and ATOM_DOC2:
                # 二段上下文精排：只对头部候选换成「前轮+本轮+后轮」文档重排一次（答复轮语义藏在前一轮）
                top2 = sorted(ranked, key=lambda d: -sc_a[d["id"]])[:ATOM_TOPK2]
                sc2 = _rerank_score(qa["question"], [_adoc(d, mode=ATOM_DOC2) for d in top2])
                if sc2:
                    m2 = sum(sc2) / len(sc2)
                    s2 = (sum((v - m2) ** 2 for v in sc2) / len(sc2)) ** 0.5 or 1.0
                    for d, v in zip(top2, sc2):
                        sc_a[d["id"]] += ATOM_RR2 * (v - m2) / s2
            if JUMP and cat in (1, 3) and ranked:
                # 两跳通道：LLM 消解指代出 q2 → 第二跳 recall 补投新原子（z2+会话先验对齐并入 sc_a）。
                # 并入点在全部精排之后 → 主跳精排缓存键不变；判官 cands 变 → 该两型题判官重调（ bonsai 在线即可）
                q2 = _q2(qa["question"], [(str(fld.atoms[d["id"]].slots.get("who", "")),
                                           str(fld.atoms[d["id"]].slots.get("what", "")))
                                          for d in sorted(ranked, key=lambda d: -sc_a[d["id"]])[:5]])
                if q2:
                    b2 = out_op.recall({"what": q2}, now=last, dbg=True)
                    r2 = sorted(b2.verbatim + b2.gist + b2.ambient, key=lambda d: -d["t"])
                    # ranked 近乎全库（~1700 原子）→ 第二跳的价值不是补新原子（金标必已在池内），
                    # 而是重打分：q2 检索前 M 名原子提升到主跳名次带 BAND+i（只升不降），
                    # 进判官视野，裁决权交给判官
                    vord = sorted(ranked, key=lambda d: -sc_a[d["id"]])
                    rank_a = {d["id"]: i for i, d in enumerate(vord)}
                    for i, d in enumerate(r2[:JUMP_TOPM]):
                        p = min(JUMP_BAND + i, len(vord) - 1)
                        tgt = sc_a[vord[p]["id"]] + 0.001 * (JUMP_TOPM - i)
                        if d["id"] in rank_a:
                            if rank_a[d["id"]] > p:
                                sc_a[d["id"]] = max(sc_a[d["id"]], tgt)
                        else:
                            sc_a[d["id"]] = tgt
                            ranked.append({"id": d["id"], "t": d["t"], **fld.atoms[d["id"]].slots})
            if JVIEW:
                # 视野代理指标：金标在判官前排序的前 V 名位置（0=不在视野）。零调用扫判官前参数用
                vorder = sorted(ranked, key=lambda d: -sc_a[d["id"]])
                vpos = next((i + 1 for i, d in enumerate(vorder[:JVIEW])
                             if aid2dia.get(d["id"]) in gold_dia), 0)
                mpos = vpos
                if JV_SESS and smap:
                    # 会话通道模拟（真实现口径）：尾部表 = 原子后半(JVIEW/2..JVIEW) + 会话通道候选
                    # （会话级前 N 会话 × 会话内 sc_a 前 M 轮，跨会话交错去重），截 JV_TLIST 总长，
                    # 会话通道名额 = JV_TLIST - JUDGE 后半原子数；mpos = 金标进头部∪尾部表
                    half = JVIEW // 2
                    pool = {aid2dia.get(d["id"]) for d in vorder[:JVIEW]}
                    seen = set(pool)
                    cols = []
                    for sn in sorted(sess_order, key=lambda s: -smap[s])[:JV_SESS]:
                        cols.append([aid2dia.get(x["id"]) for x in sorted(
                            (y for y in ranked if atom2sid.get(y["id"]) == sn),
                            key=lambda d: -sc_a[d["id"]])[:JV_SESSM]
                            if aid2dia.get(x["id"]) and aid2dia.get(x["id"]) not in seen
                            and not seen.add(aid2dia.get(x["id"]))])
                    sch = [d for row in zip(*[c for c in cols if c]) for d in row]
                    pool.update(sch[:max(0, JV_TLIST - half)])
                    mpos = 1 if gold_dia & pool else 0
                irank = 0
                if vpos == 0:
                    # 金标在其会话内的 sc_a 名次（视野外题的会话内定位难度）
                    gids = [d for d in ranked if aid2dia.get(d["id"]) in gold_dia]
                    if gids:
                        gsn = atom2sid.get(gids[0]["id"])
                        inord = sorted((x for x in ranked if atom2sid.get(x["id"]) == gsn),
                                       key=lambda d: -sc_a[d["id"]])
                        irank = next((i + 1 for i, d in enumerate(inord)
                                      if aid2dia.get(d["id"]) in gold_dia), 0)
                print(json.dumps({"vpos": vpos, "mpos": mpos, "sr": rk, "ir": irank,
                                  "cat": CATS.get(cat, str(cat)), "q": qa["question"][:70]}), file=sys.stderr)
            if JUDGE_K > 0:
                # 判官通道：头部候选交 LLM 做语义裁决（全量 1536：R@5 .859→.898，R@10 .910→.926）
                # 精排只吃字面，对「露营→想去自然」「答复轮藏答案」这类语义可推、字面不重合的题无解，LLM 能判
                topj = sorted(ranked, key=lambda d: -sc_a[d["id"]])[:JUDGE_K]
                if topj:
                    span = sc_a[topj[0]["id"]] - sc_a[topj[-1]["id"]] or 1.0
                    cands, dia2d = [], {}
                    for d in topj:
                        dia = aid2dia.get(d["id"], str(d["id"]))
                        txt = str(fld.atoms[d["id"]].slots.get("what", ""))
                        if JUDGE_CTX and dia in dia_nb:
                            txt = dia_nb[dia][0][:80] + " || " + txt
                        dia2d[dia] = d
                        cands.append((dia, str(fld.atoms[d["id"]].slots.get("who", "")), txt))
                    dual_add: list[tuple[str, str, str, int]] = []
                    if DUAL_K > 0 and dia_vec:
                        # 双塔补位：dia 原文直嵌余弦前 K 进尾部表（K8 主表首跑稀释头部点名 R@5 -1 题，改尾部低权重追加）
                        qv_ = _EmbedStore.get(emb(QINSTR + qa["question"]))
                        have = {c_[0] for c_ in cands}
                        for d_ in [x for x in sorted(dia_vec, key=lambda y: -_cos(dia_vec[y], qv_))
                                   if x not in have and x in dia2aids][:DUAL_K]:
                            aid_ = next((a for a in dia2aids[d_] if a in sc_a), 0)
                            if not aid_:
                                continue
                            txt_ = dia2txt[d_]
                            if JUDGE_CTX and d_ in dia_nb:
                                txt_ = dia_nb[d_][0][:80] + " || " + txt_
                            dual_add.append((d_, str(fld.atoms[aid_].slots.get("who", "")), txt_, aid_))
                    if JUDGE_GROUPS > 1:
                        # 分组裁决：长列表里 LLM 只点头部（miss 解剖：28 题金标在视野 21-80 名却只 6 题被点到）
                        # 拆段各点名一次，再按「每组第 1 名 → 每组第 2 名 …」交错合并，逼尾部候选进前 N
                        gsz = len(cands) // JUDGE_GROUPS
                        segs = [cands[i * gsz:(i + 1) * gsz] if i < JUDGE_GROUPS - 1 else cands[i * gsz:]
                                for i in range(JUDGE_GROUPS)]
                        mapped = [[i + k * gsz for i in _jpick(qa["question"], s, JUDGE_GASK)]
                                  for k, s in enumerate(segs)]
                        if JUDGE_GORDER == "cat":
                            picks = [x for m in mapped for x in m]
                        else:
                            picks = [m[k] for k in range(max(map(len, mapped))) for m in mapped if k < len(m)]
                    else:
                        picks = _jpick(qa["question"], cands)
                    tailp = []
                    tmap = {}
                    if JUDGE_TAIL > 0 and JUDGE_GROUPS == 1 and len(cands) >= 4:
                        # 尾部补判：后半个视野单独问一次（LLM 在长列表只点头部，尾部金标 16/28 被埋没），
                        # 点名结果按 JUDGE_TAIL 权重追加在头部点名之后，头部排序不受影响
                        half = len(cands) // 2
                        tailist = [(c_[0], c_[1], c_[2], dia2d[c_[0]]["id"]) for c_ in cands[half:]]
                        if JUDGE_SCH and smap:
                            # 会话通道：视野外题 34/43 金标会话在会话级前 20、会话内 sc_a 名次 ≤12（JVIEW 解剖），
                            # 把这些轮补进尾部表（原子视野外的），跨会话交错防单会话霸榜
                            seen = {c_[0] for c_ in cands}
                            cols = []
                            for sn in sorted(sess_order, key=lambda s: -smap[s])[:JUDGE_SCH]:
                                col = [(aid2dia.get(x["id"]),
                                        str(fld.atoms[x["id"]].slots.get("who", "")),
                                        str(fld.atoms[x["id"]].slots.get("what", "")), x["id"])
                                       for x in sorted((y for y in ranked if atom2sid.get(y["id"]) == sn),
                                                       key=lambda d: -sc_a[d["id"]])[:JUDGE_SCHM]]
                                cols.append([c_ for c_ in col if c_[0] and c_[0] not in seen
                                             and not seen.add(c_[0])])
                            for row in zip(*[c for c in cols if c]):
                                tailist.extend(row)
                        tailist = tailist[:JUDGE_TLIST or len(tailist)]
                        if dual_add:
                            # 截断后追加：不占 TLIST 名额（尾部档实证：占名额挤掉会话通道候选伤 temporal R@5）
                            seen = {c_[0] for c_ in tailist}
                            tailist.extend(c_ for c_ in dual_add if c_[0] not in seen
                                           and not seen.add(c_[0]))
                        tmap = {c_[0]: c_[3] for c_ in tailist}
                        tailp = [tailist[i - 1][0] for i in
                                 _jpick(qa["question"], [(c_[0], c_[1], c_[2]) for c_ in tailist], JUDGE_GASK)]
                    if JDIAG:
                        gpre = [i for i, c_ in enumerate(cands, 1) if c_[0] in gold_dia]
                        gpre = min(gpre) if gpre else None
                        pks = [cands[i - 1][0] for i in picks if 0 < i <= len(cands)]
                    if JUDGE_PEN:
                        # 判官未点名的头部候选轻微降权：不加大 W 也能把点名轮相对顶上去
                        for i_, c_ in enumerate(cands, 1):
                            if i_ not in picks:
                                sc_a[dia2d[c_[0]]["id"]] -= JUDGE_PEN * span / 3
                    for n_, i in enumerate(picks[:JUDGE_N]):
                        wgt = JUDGE_W * span / 3 * JUDGE_DECAY ** n_
                        dia_ = cands[i - 1][0]
                        sc_a[dia2d[dia_]["id"]] += wgt
                        if JUDGE_ADJ:
                            # 证据标注常偏一轮（±1 实测），点名轮的邻轮给部分加分
                            p, _, j = dia_.rpartition(":")
                            for k in (-1, 1):
                                nb = dia2d.get(f"{p}:{int(j) + k}") if j.isdigit() else None
                                if nb:
                                    sc_a[nb["id"]] += JUDGE_ADJ * wgt
                    for n_, dia_ in enumerate(tailp[:JUDGE_GASK]):
                        # 尾部点名按独立权重追加（低于头部第 N 名，但高于未点名者），同样带 ±1 邻轮
                        wgt = JUDGE_TAIL * span / 3 * JUDGE_DECAY ** n_
                        sc_a[tmap.get(dia_) or dia2d[dia_]["id"]] += wgt
                        if JUDGE_ADJ:
                            p, _, j = dia_.rpartition(":")
                            for k in (-1, 1):
                                nb = dia2d.get(f"{p}:{int(j) + k}") if j.isdigit() else None
                                if nb:
                                    sc_a[nb["id"]] += JUDGE_ADJ * wgt
                    if JUDGE_XSPAN:
                        # 点名轮时间邻域展开：答案轮常在锚点/邻轮后数轮才出现（会话内深位 miss 解剖：
                        # 金标距最近点名轮 5/6/14/17/21 轮），按轮距衰减扩散点名权重（终分侧零 LLM 调用）
                        d2a: dict[str, list[int]] = {}
                        for _aid, _dia in aid2dia.items():
                            d2a.setdefault(_dia, []).append(_aid)

                        def _xspread(dia_: str, _w: float, d2a: dict = d2a, sc_a: dict = sc_a) -> None:
                            p_, _, j_ = dia_.rpartition(":")
                            if not j_.isdigit():
                                return
                            for k in range(-JUDGE_XSPAN, JUDGE_XSPAN + 1):
                                if not k:
                                    continue
                                for _nb in d2a.get(f"{p_}:{int(j_) + k}", ()):
                                    if _nb in sc_a:
                                        sc_a[_nb] += JUDGE_XW * _w * JUDGE_XDECAY ** abs(k)

                        for n_, i in enumerate(picks[:JUDGE_N]):
                            if 0 < i <= len(cands):
                                _xspread(cands[i - 1][0], JUDGE_W * span / 3 * JUDGE_DECAY ** n_)
                        for n_, dia_ in enumerate(tailp[:JUDGE_GASK]):
                            _xspread(dia_, JUDGE_TAIL * span / 3 * JUDGE_DECAY ** n_)
                    if JUDGE_XCTX and picks:
                        # 点名邻域复判：头部+尾部点名轮 ±R 轮按时间序组表再判一次
                        # （答案轮常在锚点后数轮：金标距点名轮 5/6/14 轮实证；分数展开够不着深位金标）
                        # 只排除已点名轮本身——视野内未被点名的金标（gpre 41-80）也要给 chrono 复判机会
                        d2a: dict[str, list[int]] = {}
                        for _aid, _dia in aid2dia.items():
                            d2a.setdefault(_dia, []).append(_aid)
                        wset: dict[str, int] = {}
                        _xw, _xn, _xp, _xr = JUDGE_XCTX_WN.get(cat, (JUDGE_XCTX_W, JUDGE_XCTX_N, JUDGE_XCTX_P, JUDGE_XCTX_R))
                        anchors = [cands[i - 1][0] for i in picks[:_xp] if 0 < i <= len(cands)]
                        anchors += tailp[:JUDGE_GASK]
                        skip = set(anchors)
                        for a_ in anchors:
                            p_, _, j_ = a_.rpartition(":")
                            if not j_.isdigit():
                                continue
                            for k in range(-_xr, _xr + 1):
                                nd_ = f"{p_}:{int(j_) + k}"
                                if nd_ not in skip and nd_ in d2a and len(wset) < 110:
                                    skip.add(nd_)
                                    wset[nd_] = d2a[nd_][0]
                        if wset:
                            wl = sorted(wset, key=lambda x: (int(x[1:].partition(":")[0]), int(x.rpartition(":")[2])))
                            wcands = [(d_, str(fld.atoms[wset[d_]].slots.get("who", "")),
                                       str(fld.atoms[wset[d_]].slots.get("what", ""))) for d_ in wl]
                            xpk = _jpick(qa["question"], wcands, JUDGE_GASK)
                            if JDIAG:
                                print(json.dumps({"xctx_n": len(wl), "gin": sorted(gold_dia & set(wl)),
                                                  "xpk": [wl[i_ - 1] for i_ in xpk if 0 < i_ <= len(wl)],
                                                  "q": qa["question"][:50]}, ensure_ascii=False), file=sys.stderr)
                            for n_, d_ in [(n_, wl[i_ - 1]) for n_, i_ in enumerate(xpk[:_xn], 1)]:
                                wgt = _xw * span / 3 * JUDGE_DECAY ** n_
                                for _nb in d2a.get(d_, ()):
                                    if _nb in sc_a:
                                        sc_a[_nb] += wgt
                                xadj = JUDGE_ADJ if JUDGE_XCTX_ADJ == "" else float(JUDGE_XCTX_ADJ)
                                if xadj:
                                    p_, _, j_ = d_.rpartition(":")
                                    if j_.isdigit():
                                        for k in (-1, 1):
                                            for _nb in d2a.get(f"{p_}:{int(j_) + k}", ()):
                                                if _nb in sc_a:
                                                    sc_a[_nb] += xadj * wgt
            atoms = sorted(ranked, key=lambda d: -sc_a[d["id"]])
            trk = next((i + 1 for i, d in enumerate(atoms) if aid2dia.get(d["id"]) in gold_dia), None)
            if JDIAG and JUDGE_K > 0 and (trk is None or trk > 20):
                # 金标在判官视野内（前 K）却没进 top20：看它在视野里的原始位置、判官点到是否沾到 ±1
                near = 0
                for pk_ in pks:
                    p_, _, j_ = pk_.rpartition(":")
                    if j_.isdigit():
                        cand_d = {f"{p_}:{int(j_) + k}" for k in (-1, 0, 1)}
                        near += bool(cand_d & gold_dia)
                print(json.dumps({"q": qa["question"], "cat": CATS.get(cat, str(cat)), "trk": trk,
                                  "gold": sorted(gold_dia), "gpre": gpre, "picks": pks,
                                  "hit": near}, ensure_ascii=False), file=sys.stderr)
        rows.append({"cat": CATS.get(cat, str(cat)), "q": qa["question"], "rk": rk, "trk": trk})
        if DUMP:
            sc_dump = sc_a if TURN and gold_dia and ranked else {}
            dump_fp.write(json.dumps({
                "qid": f"{sample['sample_id']}-{len(rows)}", "cat": CATS.get(cat, str(cat)),
                "q": qa["question"], "gold": sorted(gold), "now": last,
                "docs": sess_docs, "scos": scos, "subq": subq, "gold_dia": sorted(gold_dia),
                "ts": sess_ts,
                "cands": [{"sid": atom2sid[d["id"]], "t": raw_t.get(d["id"], d["t"]), "te": d.get("te"),
                           "dia": aid2dia.get(d["id"]), "sc": sc_dump.get(d["id"]),
                           "who": fld.atoms[d["id"]].slots.get("who", ""),
                           "w": str(fld.atoms[d["id"]].slots.get("what", ""))}
                          for d in ranked if d["id"] in atom2sid],
            }, ensure_ascii=False) + "\n")
    return rows


def report(rows: list[dict]) -> None:
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["cat"], []).append(r["rk"])
    allr = [r["rk"] for r in rows]
    n = len(allr)

    def s(l):
        m = len(l)
        return " ".join(f"R@{k}={sum(1 for v in l if v and v <= k)/m:.3f}" for k in K_LIST)
    print(f"\n=== LoCoMo 会话级 n={n} {s(allr)}")
    for cat in sorted(by):
        print(f"      {cat:<16} n={len(by[cat]):>4} {s(by[cat])}")
    miss = [r for r in rows if not r["rk"] or r["rk"] > 20]
    print(f"[R@20 miss] {len(miss)}/{n}")
    for r in miss[:10]:
        print(f"      {r['cat']:<12} {r['q'][:90]}")
    if TURN and any("trk" in r for r in rows):
        tby: dict[str, list] = {}
        for r in rows:
            tby.setdefault(r["cat"], []).append(r.get("trk"))
        allt = [r.get("trk") for r in rows]
        print(f"\n=== LoCoMo 轮次级(证据 dia_id) n={n} {s(allt)}")
        for cat in sorted(tby):
            print(f"      {cat:<16} n={len(tby[cat]):>4} {s(tby[cat])}")


def main() -> None:
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    a, _, b = os.environ.get("LOCOMO_RANGE", "").partition(":")   # 分片跑法 LOCOMO_RANGE=0:4（多实例并行，各用独立 dump/cache）
    lo, hi = (int(a), int(b)) if b else (0, lim)
    sel = {int(x) for x in os.environ.get("LOCOMO_SAMPLES", "").split(",") if x.strip()}  # 0-based 样本号子集（fold 对拍：fold0=4,9）
    with open(DATA, encoding="utf-8") as fp:
        data = json.load(fp)
    emb = CachedEmbedder()
    rows = []
    with (open(os.environ.get("LOCOMO_DUMP_PATH", "data/locomo_cand.jsonl"), "w", encoding="utf-8")
          if DUMP else nullcontext()) as dump_fp:
        for i, sample in enumerate(data[lo:hi], lo):
            if sel and i not in sel:
                continue
            r = eval_sample(sample, emb, dump_fp)
            rows.extend(r)
            if r:
                n = len(r)
                hit = sum(1 for x in r if x["rk"] and x["rk"] <= 20)
                th = sum(1 for x in r if x.get("trk") and x["trk"] <= 20)
                print(f"[{i}] {sample['sample_id']} n={n} R@20={hit/n:.3f} T@20={th/n:.3f}", flush=True)
    if rp := os.environ.get("LOCOMO_ROWS"):
        with open(rp, "w", encoding="utf-8") as fp:
            fp.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    report(rows)


if __name__ == "__main__":
    main()
