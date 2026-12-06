"""memfield 算子规则版 v0.1：put（海马编码）+ out（线索提取重构）
+ mind（睡眠巩固）+ link（远距类比探测）

规则版定位：先跑通最小闭环验证主场，接口按 spec.md 冻结签名；
后续小模型换芯（0.5-1.5B 底座 + LoRA）时本文件逐算子替换，签名不动。

embed 注入约定（入口收口）：embed(text) -> int（向量库引用 id）。
默认实现连 bge-18088（llm 编排保活链），测试注入假 embed 或 None（纯符号槽撒种）。
"""
from __future__ import annotations
import os

import json
import random
import re
import time
import urllib.request
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import ClassVar

import numpy as np

from core import ALPHA_S, TAU_S, GAMMA, STRENGTH_FLOOR, Field

# 1107 v3 排序特征：query↔atom 词面 jaccard（实体名判别，LME miss 主因）——mkpairs_out 同口径共用
STOP = {"a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "of", "to", "in", "on", "at", "for", "with", "and", "or", "but", "if", "then", "than", "that", "this", "these", "those", "it", "its", "as", "from", "by", "about", "into", "over", "after", "before", "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "do", "does", "did", "done", "doing", "have", "has", "had", "i", "you", "he", "she", "we", "they", "me", "him", "her", "them", "my", "your", "his", "their", "our", "not", "no", "so", "very", "can", "will", "just", "don", "should", "now"}


def toks(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower())) - STOP


# 换芯加载（1105）：out/mind 判别头在即接管，不在/旧档回落规则版
# MEMFIELD_RULE=1 强制规则档（LME A/B 用）
from heads import load as _head_load

# 1107 box3：L1 概念盒双头——有档接管，无档 cos 兜底保守档（spec 三层盒）
CONCEPT_HEAD = _head_load("concept_head")            # (query,词)→P(相关)：L1 撒种（净负 hold 档）
CONCEPT_MERGE_HEAD = _head_load("concept_merge_head")  # (词对)→P(同概念)：归并裁决
# 1107 head 化：机械闸替换——link_head 建语义边（episode binding），merge_head 替
# MERGE_COS 0.80 硬门/MIND_HEAD 三特征版（mind 巩固裁决）
LINK_HEAD = _head_load("link_head")
MERGE_HEAD = _head_load("merge_head")

if os.environ.get("MEMFIELD_RULE") == "1":
    OUT_HEAD = MIND_HEAD = None
    CONCEPT_HEAD = CONCEPT_MERGE_HEAD = None
    LINK_HEAD = MERGE_HEAD = None
else:
    OUT_HEAD = _head_load("out_head")    # (query,atom)→P(相关)：替换 SEED_COS 硬门
    MIND_HEAD = _head_load("mind_head")  # (atom对)→P(该并)：三特征旧版（merge_head 接管后退役）

# valence 规则分类器（规则版）：关键词表 → 情绪/重要强度
_VALENCE_RULES = [
    (0.9, ("危险", "紧急", "崩溃", "失败", "铁律", "永不", "必须")),
    (0.8, ("定稿", "拍板", "上线", "完成", "成功", "赢了")),
    (0.7, ("喜欢", "想要", "想法", "灵感", "顿悟")),
]
_VALENCE_DEFAULT = 0.5

# 温度分级阈值（spec：高置信原文 / 中置信要点 / 低置信背景）
T_VERBATIM = 0.7
T_GIST = 0.3

# 向量撒种阈值：bge-m3 短中文实测（1104 六 cue×四原子）——噪声地板 0.51-0.66，
# 真同义对 0.72+，空档中线定 0.70（查准优先；弱对齐对 0.61-0.70 等小模型换芯接手）
SEED_COS = float(os.environ.get("MEMFIELD_SEED_COS", "0.70"))
# 1110 时间窗强化线：窗外原子排序降权系数（只降不升；t_window=None 时零作用）
TIME_MISS = float(os.environ.get("MEMFIELD_TIME_MISS", "0.6"))
# 换芯参数化（1108 换芯线）：qwen3-emb cos 尺度不同（gold 中位 .33/noise .11 → qwen 档 ~0.20）
QINSTR = os.environ.get("MEMFIELD_QINSTR", "")
# query 侧 instruction 前缀，只作用向量（q_len/qtok 字面特征保持裸 query 喂 out_head）；
# qwen3-emb probe 实证 +4.6 AUC 点（.8303→.8765），bge 档默认空

# mind 巩固参数（一轮 = 一晚睡眠重放：迁移 → 合并 → 重放）
KAPPA = 0.5           # freshness→strength 折算系数（巩固窗口收账）
COACTIVE_INIT = 0.4   # 共激活边初始 confidence（重放共激一次即建）
COACTIVE_DELTA = 0.2  # 每次再共激活增量，截 1.0
MERGE_COS = 0.80      # gist 合并阈值（严于撒种 0.70：近义才并）
MERGE_SPEC = 0.6      # 弱者（细节）specificity 乘子
MERGE_SLEEP = 1e-5    # 弱者 strength 乘子：压入沉睡（interference 遗忘，强化可唤醒）
MERGE_EDGE_CONF = 0.7 # 合并聚合边初始 confidence（语义证据强，高于共激活初建）

# link 远距类比探测参数（DMN 空闲期：锚跳 + 中距带 + Hebb 三次握手）
PROBE_INIT = 0.2      # probed 边初建 confidence（一次偶遇）
PROBE_DELTA = 0.25    # 每次再探到 +0.25：三次后 0.7 点亮 analogical（金矿）
PROBE_ANALOGICAL = 0.7   # 握手成线阈值：conf ≥ 此值 → analogical=True
PROBE_COS_LO = 0.45   # 类比中距带下界：太远=无关
PROBE_COS_HI = 0.80   # 类比中距带上界：太近=近义（merge 地盘），中带才是类比
PROBE_ACT_MIN = 0.04  # 远端候选最低激活：create 模式两跳结构路径地板
                      # （0.9²×0.5²×γ³≈0.044，只看两跳内的远端）
SIB_SEED = 0.7        # 锚跳：同 who 记忆同伴的撒种权重（想起此事→联想同主体他事）

# 1107 box3 L1 概念盒参数（spec 三层盒）
CONCEPT_MERGE_COS = 0.86  # 概念归并 cos 兜底（词↔词空间区分度好；concept_merge_head 未训档）
CONCEPT_HUB_CONF = 0.9    # 概念↔母 atom 边基值：conf = 0.9/√(1+度数) 泛词自动稀释

# 1108 人格线：特质账本（mind 式调整非追加原子，1108 用户修正——追加式有种子偏置+污染检索图）
TRAIT_BETA = 0.3  # 特质折算增益基值（同 BETA：β/(1+n) 递减，单次反馈翻不动人格）
TRAIT_SEEDS = ["直接", "简短", "口语化", "冷幽默", "不端着", "观点分明", "诚实", "共情先行"]
# 种子只定初值不锁演化（persona.md 提取）；特质由行为证据流塑形
TRAIT_SIGNALS = [  # (维度, 矫正方向, 信号词)：用户消息命中即折算——机械表一张并掉散点判断
    ("简短", +1, ("简洁点", "太啰嗦", "啰嗦", "别废话", "短一点", "太长了", "精简")),
    ("简短", -1, ("详细点", "多讲讲", "展开说", "展开讲", "太简略")),
    ("直接", +1, ("直接说", "别绕", "开门见山", "别铺垫", "直说")),
    ("直接", -1, ("先解释", "铺垫一下")),
    ("口语化", +1, ("说人话", "口语点", "别书面", "大白话")),
    ("观点分明", +1, ("你怎么看", "你的看法", "别和稀泥", "给个态度")),
    ("诚实", +1, ("不懂就说", "别猜", "别编", "别瞎编", "不知道就说")),
]


def _cjk_bits(s: str) -> set[str]:
    """CJK 2-gram 切窗（分词手段非判别：无内容词规则表，噪声词靠权重淘洗压底）"""
    import unicodedata
    runs, cur = [], []
    for ch in s:
        if (unicodedata.east_asian_width(ch) in ("W", "F")
                and unicodedata.category(ch).startswith("Lo")):   # 字母类：标点/数字不入窗
            cur.append(ch)
        else:
            if cur:
                runs.append("".join(cur))
            cur = []
    if cur:
        runs.append("".join(cur))
    out = set()
    for r in runs:
        out.update(r[i:i + 2] for i in range(len(r) - 1))
        if len(r) == 1:
            out.add(r)
    return out


def _valence(what: str) -> float:
    for v, kws in _VALENCE_RULES:
        if any(k in what for k in kws):
            return v
    return _VALENCE_DEFAULT


def bge_embed(text: str) -> int:
    """bge 嵌入服务：返回自增引用 id（向量本体在嵌入侧，主场只存引用。
    shortcut: 无持久向量库，进程内 dict 生命周期；何时升级：跨进程/重启需检索时接 rag_vec
    MEMFIELD_EMBED_URL 可指其他 OpenAI 兼容嵌入端点（如 ollama :11434/v1）"""
    url = os.environ.get("MEMFIELD_EMBED_URL", "http://127.0.0.1:18088/v1") + "/embeddings"
    req = urllib.request.Request(
        url,
        json.dumps({"input": text, "model": "bge-m3"}).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        d = json.loads(r.read())
    return _EmbedStore.put(d["data"][0]["embedding"])


class _EmbedStore:
    """向量引用的进程内仓（入口收口：主场只见 int 引用）。
    ndarray 存储：撒种/合并 _cos 是高频热区，1024 维纯 Python 循环 2-4s/题（1106 实证），np 化后 μs 级"""
    _vecs: ClassVar[list] = []

    @classmethod
    def put(cls, vec) -> int:
        cls._vecs.append(np.asarray(vec, dtype=np.float32))
        return len(cls._vecs) - 1

    @classmethod
    def get(cls, vid: int):
        return cls._vecs[vid] if 0 <= vid < len(cls._vecs) else None


@dataclass
class MemoryBundle:
    verbatim: list[dict] = dc_field(default_factory=list)   # 高置信：slots 原文全量
    gist: list[dict] = dc_field(default_factory=list)       # 中置信：要点（who+what）
    ambient: list[dict] = dc_field(default_factory=list)    # 低置信：背景线索（what 截断）
    seeds_used: dict = dc_field(default_factory=dict)       # 撒种审计


class PutOp:
    def __init__(self, fld: Field, embed=None):
        self.fld = fld
        self.embed = embed   # fn(text)->vec_ref | None
        # L1 概念索引：词 → 概念原子 id（精确重复走 reinforce；load 后 rebuild）
        self.concept_idx: dict[str, int] = {}
        self._l1_reset()
        # 新词暂存（批归并缓冲）：词 → (母aids, base, 首现 now)——turn 粒度太小 BLAS 打不满
        self._pend: dict[str, tuple[list[int], dict, float]] = {}
        self._pend_turns = 0

    PEND_WORDS = 128   # 批归并触发阈值：攒够词数（大 gemm 摊销 BLAS 开销）
    PEND_TURNS = 32    # 或 turn 数（延迟上限，防稀疏流长期滞批）

    def ingest(self, event: dict) -> list[int]:
        """事件 → 原子群 + 组内结构边 + 冲突版本链。返回本批原子 id。
        event: {"who","what","when","where", 可选 "facts":[子事实...]}
        1107 box3：L2 原子落图后同步提词建 L1 概念盒（spec 三层盒）"""
        now = event.get("when", time.time())
        what = event["what"]
        base = {"who": event.get("who", ""), "where": event.get("where", "")}
        facts = [what] + list(event.get("facts", []))

        ids = []
        for i, f in enumerate(facts):
            slots = dict(base)
            slots["what"] = f
            w = {"valence": _valence(f)}
            if i == 0:
                w["specificity"] = 1.0   # 主事件最具体；子事实默认 1.0 同级，mind 合并时降
            vec = self.embed(f) if self.embed else None
            ids.append(self.fld.add_atom(slots, t_event=now, w=w, vec=vec))

        # 组内结构边：主事件为枢纽，confidence=0.9（同事件槽天然关联）
        for sub in ids[1:]:
            self.fld.add_edge(ids[0], sub, "structural", {"confidence": 0.9})

        # 冲突裁决：同 who+what（主事实层面）的旧原子 → specificity 降 + 版本链挂新
        old = self._find_conflict(base["who"], what, exclude=ids)
        if old is not None:
            self.fld.atoms[old].w["specificity"] *= 0.4
            self.fld.atoms[old].superseded_by = ids[0]

        self._concepts(ids, base, now)
        return ids

    # ── L1 概念盒 ──────────────────────────────────────────────────
    def _l1_reset(self) -> None:
        """L1 增量缓冲清零（PutOp 生命周期一个，与 field 一一对应）"""
        self._l1_n = 0
        self._l1_cap = 0
        self._l1_buf: np.ndarray | None = None     # (cap, dim) 行=概念向量
        self._l1_norms: np.ndarray | None = None   # (cap,) 行范数
        self._l1_ids: list[int] = []

    def _l1_add(self, aid: int, vec_ref: int) -> None:
        """概念原子入缓冲：容量倍增摊还 O(1)（1107 bench 实证 dirty 全量重建 40s/题，此结构治本）"""
        v = _EmbedStore.get(vec_ref)
        if self._l1_buf is None:
            self._l1_cap = 1024
            self._l1_buf = np.zeros((self._l1_cap, len(v)), dtype=np.float32)
            self._l1_norms = np.zeros(self._l1_cap, dtype=np.float32)
        if self._l1_n == self._l1_cap:
            self._l1_cap *= 2
            nb = np.zeros((self._l1_cap, len(v)), dtype=np.float32)
            nb[:self._l1_n] = self._l1_buf[:self._l1_n]
            self._l1_buf = nb
            nn = np.zeros(self._l1_cap, dtype=np.float32)
            nn[:self._l1_n] = self._l1_norms[:self._l1_n]
            self._l1_norms = nn
        self._l1_buf[self._l1_n] = v
        self._l1_norms[self._l1_n] = np.linalg.norm(v)
        self._l1_ids.append(aid)
        self._l1_n += 1

    def _concepts(self, atom_ids: list[int], base: dict, now: float) -> None:
        """从 L2 原子 what 提实词 → 概念原子 + 归并 + 概念↔母 atom 边。
        铁律：无内容词规则表（STOP 只滤功能词，CJK 2-gram 切窗）；判别走头非死闸；
        权重决定记忆——再现 reinforce 间隔重复、泛词多母 confidence 稀释。
        新词入 _pend 暂存，攒批归并（小 gemm 摊销，1107 微基准 5.2s/题治本）"""
        for aid in atom_ids:
            what = str(self.fld.atoms[aid].slots.get("what", ""))
            for w in toks(what) | _cjk_bits(what):
                cid = self.concept_idx.get(w)
                if cid is not None:
                    self.fld.reinforce(cid, now)   # 精确重复：间隔重复强化
                    self._concept_edge(cid, [aid])
                elif w in self._pend:
                    self._pend[w][0].append(aid)
                else:
                    self._pend[w] = ([aid], base, now)
        self._pend_turns += 1
        if len(self._pend) >= self.PEND_WORDS or self._pend_turns >= self.PEND_TURNS:
            self.flush_concepts()

    def flush_concepts(self) -> None:
        """批归并：暂存词一次 (N,1024)@(1024,V) gemm → 每词近邻裁（merge 头/cos 兜底）
        → 归并词 reinforce+边；剩余全新建原子+入缓冲+边。题尾/存盘前必调"""
        if not self._pend:
            self._pend_turns = 0
            return
        items = list(self._pend.items())
        self._pend.clear()
        self._pend_turns = 0
        vecs = [self.embed(w) if self.embed else None for w, _ in items]
        # 批 cos（有向量且图非空才有归并可做）
        cs = None
        have = [(w, aids, base, now, i) for i, ((w, (aids, base, now)), v)
                in enumerate(zip(items, vecs)) if v is not None]
        if have and self._l1_n:
            W = np.stack([_EmbedStore.get(vecs[i]) for *_, i in have])
            wn = np.linalg.norm(W, axis=1, keepdims=True) + 1e-9
            cs = W @ self._l1_buf[:self._l1_n].T / (wn * self._l1_norms[:self._l1_n] + 1e-9)
        fresh = []
        for j, (w, aids, base, now, i) in enumerate(have):
            oid = self._merge_scan(w, cs[j], base, now) if cs is not None else None
            if oid is not None:
                self._concept_edge(oid, aids)
            else:
                fresh.append((w, aids, base, now, vecs[i]))
        fresh += [(w, aids, base, now, None)
                  for (w, (aids, base, now)), v in zip(items, vecs) if v is None]
        # 全新概念原子：建原子 + 入缓冲 + 边
        for w, aids, base, now, vec in fresh:
            slots = {"what": w, "layer": "L1",
                     "who": base.get("who", ""), "where": base.get("where", "")}
            cid = self.fld.add_atom(slots, t_event=now, vec=vec,
                                    w={"specificity": 1.0, "valence": _valence(w)})
            self.concept_idx[w] = cid
            if vec is not None:
                self._l1_add(cid, vec)
            self._concept_edge(cid, aids)

    def _concept_edge(self, cid: int, aids: list[int]) -> None:
        """概念↔母原子边：泛词多母 confidence 稀释（√(1+强化度) 分母）"""
        deg = self.fld.atoms[cid].n_reinforced
        for aid in aids:
            self.fld.add_edge(cid, aid, "structural",
                              {"confidence": CONCEPT_HUB_CONF / (deg + 1) ** 0.5})

    def bind_links(self, cap: int = 400) -> int:
        """跨原子语义建边（episode binding）：中带近邻对 → link_head 批量过闸 → probed 边。
        边 confidence=p（头判别概率，spread 直传）——概念桥串票教训（1107 box3 净负
        实证）：边权不拍平值，判别力进权重。特征面与 mkpairs_heads.pair_feats 严格同源；
        带 0.30-0.88 与 mkpairs LINK_LO/LINK_HI 同步。向量化（1108）：分块 gemm + 掩码
        取对 + score_batch，Python 只算 ov，题级秒级。"""
        if LINK_HEAD is None or not self.fld.atoms:
            return 0
        l2 = [(aid, a) for aid, a in self.fld.atoms.items()
              if a.slots.get("layer") != "L1" and a.vec is not None]
        n = len(l2)
        if n < 2:
            return 0
        A = np.stack([_EmbedStore.get(a.vec) for _, a in l2])
        A = (A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
        aids = [aid for aid, _ in l2]
        sids = [a.slots.get("where", "") for _, a in l2]
        uniq = {s: k for k, s in enumerate(set(sids))}
        sv = np.array([uniq[s] for s in sids], dtype=np.int32)
        deg = np.array([len(self.fld._adj.get(aid, ())) for aid in aids], dtype=np.float32)
        tks = [toks(str(a.slots["what"])) for _, a in l2]
        lens = np.array([len(str(a.slots["what"])) for _, a in l2], dtype=np.float32)
        who = [a.slots.get("who") for _, a in l2]
        tev = np.array([a.t_event for _, a in l2])
        ia_l, ib_l, c_l = [], [], []
        jcol = np.arange(n)
        for i0 in range(0, n, 4096):
            i1 = min(i0 + 4096, n)
            C = A[i0:i1] @ A.T
            m = ((C >= 0.30) & (C <= 0.88) & (sv[i0:i1, None] != sv[None, :])
                 & (jcol[None, :] > np.arange(i0, i1)[:, None]))
            r_, j_ = np.nonzero(m)
            if len(r_):
                ia_l.append(r_ + i0)
                ib_l.append(j_)
                c_l.append(C[r_, j_])
        if not ia_l:
            return 0
        ia = np.concatenate(ia_l)
        ib = np.concatenate(ib_l)
        cs_ = np.concatenate(c_l)
        if len(ia) > 200_000:   # 大题防爆：随机采样再批量打分（与 mkpairs 采样分布同型）
            sel = np.random.default_rng(42).choice(len(ia), 200_000, replace=False)
            ia, ib, cs_ = ia[sel], ib[sel], cs_[sel]
        dt = np.abs(tev[ia] - tev[ib]) / 86400.0
        feats = [{"cos": float(cs_[k]),
                  "ov": len(tks[ia[k]] & tks[ib[k]]) / max(len(tks[ia[k]] | tks[ib[k]]), 1),
                  "dt_days": round(float(dt[k]), 1),
                  "who_same": int(who[ia[k]] == who[ib[k]]),
                  "a_len": int(lens[ia[k]]), "b_len": int(lens[ib[k]]),
                  "deg_a": int(deg[ia[k]]), "deg_b": int(deg[ib[k]]),
                  "sess_gap_days": round(float(dt[k]), 1)} for k in range(len(ia))]
        p = LINK_HEAD.score_batch(feats)
        keep = np.nonzero(p >= LINK_HEAD.th)[0]
        keep = keep[np.argsort(-p[keep])][:cap]   # 判别力降序取 cap
        for k in keep:
            self.fld.add_edge(aids[ia[k]], aids[ib[k]], "probed",
                              w={"confidence": float(p[k])})
        return len(keep)

    def _merge_scan(self, word: str, cs: np.ndarray, base: dict, now: float) -> int | None:
        """近邻降序裁：cos 宽带 0.60 候选逐个过 concept_merge_head（无档 cos 兜底）。
        命中 reinforce + 索引回填返回 oid；argpartition top-16 取代全排序（同概念候选极少）"""
        top = min(16, self._l1_n)
        cand = np.argpartition(-cs, top - 1)[:top]
        for k in cand[np.argsort(-cs[cand])]:
            if cs[k] < 0.60:
                continue   # 宽过滤地板（计算闸非判别闸）：top-16 内越过地板的还有机会
            oid = self._l1_ids[k]
            oa = self.fld.atoms[oid]
            c = float(cs[k])
            same = (CONCEPT_MERGE_HEAD.score({
                        "cos": c,
                        "len_diff": abs(len(word) - len(str(oa.slots["what"]))),
                        "who_same": int(oa.slots.get("who") == base.get("who")),
                        "dt_days": abs(oa.t_event - now) / 86400})
                    >= CONCEPT_MERGE_HEAD.th) if CONCEPT_MERGE_HEAD \
                else (c >= CONCEPT_MERGE_COS)
            if same:
                self.fld.reinforce(oid, now)
                self.concept_idx[word] = oid
                return oid
        return None

    def rebuild_concept_idx(self) -> None:
        """fieldd load 后重建词→cid 索引 + L1 增量缓冲回填（精确重复/归并通道恢复）"""
        self.concept_idx = {}
        self._l1_reset()
        self._pend.clear()
        self._pend_turns = 0
        for aid, a in self.fld.atoms.items():
            if a.slots.get("layer") == "L1":
                self.concept_idx[str(a.slots.get("what"))] = aid
                if a.vec is not None:
                    self._l1_add(aid, a.vec)

    def _find_conflict(self, who: str, what: str, exclude: list[int]) -> int | None:
        for aid, a in self.fld.atoms.items():
            if aid in exclude or a.superseded_by is not None:
                continue
            if a.slots.get("who") == who and a.slots.get("what") == what:
                return aid
        return None


class OutOp:
    def __init__(self, fld: Field, embed=None):
        self.fld = fld
        self.embed = embed

    def recall(self, cues: dict, mode: str = "recall",
               hops: int = 3, beam: int = 64, now: float | None = None,
               dbg: bool = False, qvec=None, t_window=None,
               sess_div: int = 0) -> MemoryBundle:
        """线索 → 撒种 → spread → 温度分级拼装。
        cues: {"who": 精确匹配, "what": 文本（embed 近邻，可选）}
        dbg: eval 专用——宽过滤后候选 (aid→cos,p) 存 self.dbg_cand 供离线重放
        1110 强化线（全可关，默认零变化）：
          qvec     外部查询向量（用户兴趣融合；给定时替 embed(QINSTR+what)）
          t_window (t0,t1) 时间窗，窗外原子 scored×TIME_MISS（默认 0.6）
          sess_div session 多样性：每 session 最多 N 条进前段（0=关）"""
        if now is None:
            now = time.time()
        if dbg:
            self.dbg_cand: dict[int, list[float]] = {}
            self.dbg_concept: list[dict] = []   # L1 撒种审计（词/p/cos/拉回数）
            self.dbg_scored: dict[int, float] = {}   # 1110 离线重放：全候选 scored（含概念扩散到达）
        seeds: dict[int, float] = {}
        who = cues.get("who")
        if who:
            for aid, a in self.fld.atoms.items():
                if (a.slots.get("who") == who and a.superseded_by is None
                        and a.slots.get("layer") != "L1"):
                    seeds[aid] = 1.0
        if cues.get("what") and (self.embed or qvec is not None):
            vid = (_EmbedStore.put(qvec) if qvec is not None
                   else self.embed(QINSTR + cues["what"]))
            q_len = len(cues["what"])
            qtok = toks(cues["what"])
            # 1107 v3：session 分组特征（图内信息，无泄漏）——组内位置+组大小，ingest 序=aid 序
            # box3：聚合只算 L2（概念 where 继承自母 atom，混入会稀释 session 特征）
            grp: dict[str, list[int]] = {}
            for aid, a in self.fld.atoms.items():
                if a.slots.get("layer") != "L1":
                    grp.setdefault(a.slots.get("where", ""), []).append(aid)
            sess_pos, sess_n = {}, {}
            for aids in grp.values():
                for k, aid in enumerate(aids):
                    sess_pos[aid] = k / max(len(aids) - 1, 1)
                    sess_n[aid] = len(aids)
            for aid, a in self.fld.atoms.items():
                if a.vec is None:
                    continue
                c = _cos(_EmbedStore.get(a.vec), _EmbedStore.get(vid))
                if a.slots.get("layer") == "L1":
                    # box3 L1 概念盒撒种：concept_head 判别——词↔句 cos 无区分度
                    # （1107 bge 实测 .53~.72 各向同性，噪声词 cos 反高：new .715>hamster .689），
                    # 无头档静默关（不撒噪声）；种子值=p（p-seed 同哲学）；
                    # 沉睡概念不撒种（mind 淘洗的泛词失去拉回通道——权重决定记忆贯通 L1）
                    if CONCEPT_HEAD is None or c < 0.45 \
                            or a.w.get("strength", 1.0) <= STRENGTH_FLOOR:
                        continue
                    word = str(a.slots.get("what", ""))
                    p = CONCEPT_HEAD.score({
                        "cos": c, "t_days": (now - a.t_event) / 86400,
                        "strength": a.w.get("strength", 1.0),
                        "specificity": a.w.get("specificity", 1.0),
                        "q_len": q_len, "a_len": len(word),
                        "q_overlap": (len(qtok & {word.lower()})
                                      / len(qtok | {word.lower()})) if word else 0.0,
                        "deg": len(self.fld._adj.get(aid, ()),)})
                    if p < CONCEPT_HEAD.th:
                        continue
                    if dbg:
                        self.dbg_concept.append(
                            {"aid": aid, "word": word, "cos": float(c), "p": float(p)})
                    seeds[aid] = max(seeds.get(aid, 0.0), float(p))
                    continue
                if OUT_HEAD is not None:
                    # 头版：宽过滤 0.30（与训练候选口径一致）→ 判别头过闸
                    if c < 0.30:
                        continue
                    if dbg:
                        self.dbg_cand[aid] = [c, -1.0]
                    what = a.slots.get("what", "")
                    atok = toks(what)
                    ov = qtok | atok
                    p = OUT_HEAD.score({
                        "cos": c, "t_days": (now - a.t_event) / 86400,
                        "strength": a.w.get("strength", 1.0),
                        "specificity": a.w.get("specificity", 1.0),
                        "valence": a.w.get("valence", 0.5),
                        "q_len": q_len, "a_len": len(what),
                        "q_overlap": len(qtok & atok) / len(ov) if ov else 0.0,
                        "who_user": int(a.slots.get("who") == "user"),
                        "pos_sess": sess_pos.get(aid, 0.5),
                        "sess_len": sess_n.get(aid, 1)})
                    if dbg:
                        self.dbg_cand[aid][1] = p
                    if p >= OUT_HEAD.th:
                        # 1107：种子值=p（弃平 0.8）——纯 put 场跨原子零边，spread=种子直通，
                        # 平种子分使档内排序退化为任意序（LME ssp gold 排 22~168 实证）；
                        # p 即头的判别概率，进排序才兑现头的分辨力
                        seeds[aid] = max(seeds.get(aid, 0.0), p)
                elif c >= SEED_COS:
                    if dbg:
                        self.dbg_cand[aid] = [c, -1.0]  # rule 档也 dump cos（1108 换芯：离线扫 SEED_COS 免重跑）
                    # 1108 换芯 qwen 实证：种子值=cos（弃平 0.8）——重放 500 题 th=0.30
                    # cos-seed .954/.990/.998 vs 0.8-seed .742/.870/.950，与 head 档 seed=p 同哲学
                    seeds[aid] = max(seeds.get(aid, 0.0), c)

        act = self.fld.spread(seeds, mode, hops=hops, beam=beam, now=now)
        bundle = MemoryBundle(seeds_used=dict(seeds))

        # 打分：直激活 t = act × strength × specificity
        scored = {aid: a_act * a.w["strength"] * a.w["specificity"]
                  for aid, a_act in act.items()}
        # 上下文重建：子事实直命中 → 未激活的枢纽拉回（线索→场景，gist 级）
        # shortcut: 每个命中原子扫全边表 O(E)，图万级时加反向邻接索引
        for aid, a_act in act.items():
            for e in self.fld.edges.values():
                if e.dst != aid or e.etype != "structural" or e.src in act:
                    continue
                hub = self.fld.atoms[e.src]
                if hub.superseded_by is not None:
                    continue
                t = a_act * e.w["confidence"] * GAMMA * hub.w["strength"] * hub.w["specificity"]
                if t > scored.get(e.src, 0.0):
                    scored[e.src] = t

        # 1110 时间窗强化：窗外原子降权（只降不升，防放大噪声；t_window=None 零变化）
        if dbg:
            self.dbg_scored = dict(scored)
        if t_window is not None:
            t0w, t1w = t_window
            for _aid in list(scored):
                _te = self.fld.atoms[_aid].t_event
                if _te < t0w or _te > t1w:
                    scored[_aid] *= TIME_MISS
        order = sorted(scored.items(), key=lambda kv: -kv[1])
        # 1110 session 多样性强化：同 session 超 sess_div 条后置（0=关）
        if sess_div > 0:
            _cnt: dict[str, int] = {}
            _head, _tail = [], []
            for _aid, _t in order:
                _sid = str(self.fld.atoms[_aid].slots.get("where", ""))
                if _cnt.get(_sid, 0) < sess_div:
                    _head.append((_aid, _t))
                    _cnt[_sid] = _cnt.get(_sid, 0) + 1
                else:
                    _tail.append((_aid, _t))
            order = _head + _tail
        # 1108 live 档直通闸：verbatim 只收直命中种子——簇放大实证（mind 强化枢纽对任意
        # query 传导 5~7 倍激活，万能霸榜节点碾压语义相关度；LME 纯 put 场零边未测此路径）
        for aid, t in order:
            a = self.fld.atoms[aid]
            if a.superseded_by is not None:
                continue   # 被纠正过的旧版本不直接出，沿版本链找最新
            if a.slots.get("layer") == "L1":
                continue   # box3：概念不直接出（占位伤 hit 口径）；拉回已由 spread 传导给母 atom
            if aid in seeds and t >= T_GIST:
                bundle.verbatim.append({"id": aid, "t": t, **a.slots})
            elif t >= T_GIST:
                bundle.gist.append({"id": aid, "t": t,
                                    "who": a.slots.get("who"), "what": a.slots.get("what")})
            else:
                bundle.ambient.append({"id": aid, "t": t,
                                       "what": str(a.slots.get("what", ""))[:40]})
        return bundle


class MindOp:
    """睡眠重放巩固（spec 冻结：consolidate() -> Report）
    一轮 = 一晚睡眠：freshness→strength 迁移 → 碎片 gist 合并（interference 遗忘）
    → 重要性采样重放 + 共激活边强化（Hebb 练边）"""

    def __init__(self, fld: Field, embed=None, rng=None):
        self.fld = fld
        self.embed = embed
        self.rng = rng or random.Random()

    def consolidate(self, now: float | None = None,
                    n_replay: int = 8, k_coactive: int = 3) -> dict:
        if now is None:
            now = time.time()
        self.fld.decay(now)
        report = {"now": now, "migrated": 0, "merged": [], "replayed": [],
                  "coactive_new": 0, "coactive_strengthened": 0, "traits": []}

        # 0) 特质账本衰减（1108 人格线）：幂律同律，久无佐证的特质弱化（人格可演化）
        self._traits_decay(now)

        # 1) freshness→strength 迁移：巩固窗口收账，新近量折算长期量后清零
        for a in self.fld.atoms.values():
            if a.w["freshness"] > 0.0:
                a.w["strength"] += KAPPA * a.w["freshness"]
                a.w["freshness"] = 0.0
                report["migrated"] += 1
                # 特质折算：寄生迁移步（同原子只迁一次=天然去重）；用户反馈词→维度+方向
                if str(a.slots.get("who", "")) == "user":
                    what = str(a.slots.get("what", ""))
                    for dim, direction, words in TRAIT_SIGNALS:
                        if any(wd in what for wd in words):
                            tr = self.fld.traits.setdefault(dim, {"s": 1.0, "n": 0})
                            tr["s"] = max(0.0, tr["s"]
                                          + direction * TRAIT_BETA / (1.0 + tr["n"]))
                            tr["n"] += 1
                            report["traits"].append(
                                f"{dim}{'+' if direction > 0 else '-'}={tr['s']:.2f}")

        # 2) 碎片 gist 合并：同 who 桶内 embed 近义对（cos≥MERGE_COS）→ 要点吸收细节。
        #    弱者 specificity×MERGE_SPEC + strength×MERGE_SLEEP 沉睡（interference 遗忘主责，
        #    强化可唤醒）；弱→强 coactive 边聚合。
        #    shortcut: 桶内两两 O(k²) + 扫全边表查重；图万级建 (src,dst,etype) 索引
        buckets: dict[str, list[int]] = {}
        for aid, a in self.fld.atoms.items():
            if a.superseded_by is None and a.vec is not None:
                buckets.setdefault(a.slots.get("who", ""), []).append(aid)
        for aids in buckets.values():
            for i in range(len(aids)):
                for j in range(i + 1, len(aids)):
                    u, v = aids[i], aids[j]
                    c = _cos(_EmbedStore.get(self.fld.atoms[u].vec),
                             _EmbedStore.get(self.fld.atoms[v].vec))
                    if MERGE_HEAD is not None:
                        # merge_head 版（1107 head 化，9 特征替三特征版/MERGE_COS 硬门）：
                        # 地板 0.55（训练负例带 0.55 之下无判别面）→ 头裁决
                        if c < 0.55:
                            continue
                        au, av = self.fld.atoms[u], self.fld.atoms[v]
                        wa, wb = str(au.slots["what"]), str(av.slots["what"])
                        ta, tb = toks(wa), toks(wb)
                        if MERGE_HEAD.score({
                                "cos": c,
                                "ov": len(ta & tb) / max(len(ta | tb), 1),
                                "dt_days": abs(au.t_event - av.t_event) / 86400,
                                "who_same": int(au.slots.get("who") == av.slots.get("who")),
                                "a_len": len(wa), "b_len": len(wb),
                                "deg_a": len(self.fld._adj.get(u, ())),
                                "deg_b": len(self.fld._adj.get(v, ())),
                                "sess_gap_days": abs(au.t_event - av.t_event) / 86400,
                        }) < MERGE_HEAD.th:
                            continue
                    elif MIND_HEAD is not None:
                        # 头版：地板 0.50（训练正例线 0.75 之下留余量）→ 判别头裁决
                        if c < 0.50:
                            continue
                        dt_days = abs(self.fld.atoms[u].t_event
                                      - self.fld.atoms[v].t_event) / 86400
                        if MIND_HEAD.score({"cos": c, "who_same": 1,
                                            "dt_days": dt_days}) < MIND_HEAD.th:
                            continue
                    elif c < MERGE_COS:
                        continue
                    au, av = self.fld.atoms[u], self.fld.atoms[v]
                    weak, strong = (u, v) if (au.w["strength"] * au.w["specificity"]
                                              <= av.w["strength"] * av.w["specificity"]) else (v, u)
                    aw = self.fld.atoms[weak]
                    aw.w["specificity"] *= MERGE_SPEC
                    aw.w["strength"] *= MERGE_SLEEP
                    self._coactive(weak, strong, MERGE_EDGE_CONF, report)
                    report["merged"].append((weak, strong))

        # 3) 重要性采样重放：P ∝ strength×valence（情绪记忆优先巩固）；
        #    锚点 reinforce（间隔重复递减）+ 小跳扩散 top-k 共激邻伴练 coactive 边
        live = [a.id for a in self.fld.atoms.values()
                if a.superseded_by is None and a.w["strength"] > STRENGTH_FLOOR]
        if live:
            weights = [self.fld.atoms[a].w["strength"] * self.fld.atoms[a].w["valence"]
                       for a in live]
            for anc in self.rng.choices(live, weights=weights, k=min(n_replay, len(live))):
                self.fld.reinforce(anc, now)
                report["replayed"].append(anc)
                act = self.fld.spread({anc: 1.0}, "recall", hops=2, beam=8, now=now)
                mates = sorted((aid for aid, v in act.items() if aid != anc),
                               key=lambda m: -act[m])[:k_coactive]
                for mate in mates:
                    self._coactive(anc, mate, COACTIVE_INIT, report)
        return report

    def _traits_decay(self, now: float) -> None:
        """特质账本幂律衰减（与 _decay_atom 同式）；首轮只拨钟（迁移档惯例）"""
        fld = self.fld
        if not fld.traits:
            return
        if fld._last_trait_decay <= 0.0:
            fld._last_trait_decay = now
            return
        dt = now - fld._last_trait_decay
        if dt <= 0:
            return
        f = (1.0 + dt / TAU_S) ** (-ALPHA_S)
        for tr in fld.traits.values():
            tr["s"] *= f
        fld._last_trait_decay = now

    def _coactive(self, src: int, dst: int, init_conf: float, report: dict) -> None:
        """建/强化 coactive 边：已有则 confidence += COACTIVE_DELTA 截 1.0"""
        for e in self.fld.edges.values():
            if e.src == src and e.dst == dst and e.etype == "coactive":
                e.w["confidence"] = min(1.0, e.w["confidence"] + COACTIVE_DELTA)
                report["coactive_strengthened"] += 1
                return
        self.fld.add_edge(src, dst, "coactive", {"confidence": init_conf})
        report["coactive_new"] += 1


class LinkOp:
    """DMN 空闲期远距类比探测（spec 冻结：probe(budget) -> list[int]）
    锚点跳跃（同 who 记忆联想）→ create 模式发散 → 中距带候选（太远=无关，
    太近=merge 地盘）→ Hebb 三次握手：偶遇建 probed 边 0.2，再遇 +0.25，
    0.7 点亮 analogical（金矿）。结构边不跨事件，跨域全靠锚跳带路"""

    def __init__(self, fld: Field, rng=None):
        self.fld = fld
        self.rng = rng or random.Random()

    def probe(self, budget: int = 8, hops: int = 2, beam: int = 8,
              now: float | None = None) -> list[int]:
        """一轮空闲探测：抽 budget 个锚点各跳一次，返回本轮新建/升级的边 id"""
        if now is None:
            now = time.time()
        touched: list[int] = []
        # shortcut: 每锚/每候选扫全边表 O(E)；图万级建 (u,v) 邻接集
        anchors = [a.id for a in self.fld.atoms.values()
                   if a.superseded_by is None and a.vec is not None
                   and a.w["strength"] > STRENGTH_FLOOR]
        for anc in self.rng.sample(anchors, min(budget, len(anchors))):
            aa = self.fld.atoms[anc]
            # 锚跳撒种：锚点 + 同 who 记忆同伴（跨事件的远端只有这条路可达）
            seeds = {anc: 1.0}
            if aa.slots.get("who"):
                for sib, sa in self.fld.atoms.items():
                    if (sib != anc and sa.superseded_by is None
                            and sa.w["strength"] > STRENGTH_FLOOR
                            and sa.slots.get("who") == aa.slots["who"]):
                        seeds[sib] = SIB_SEED
            act = self.fld.spread(seeds, "create", hops=hops, beam=beam, now=now)
            for cand in sorted((c for c, v in act.items()
                                if c != anc and v > PROBE_ACT_MIN
                                and self.fld.atoms[c].vec is not None
                                and self.fld.atoms[c].superseded_by is None
                                and not self._near_linked(anc, c)),
                               key=lambda c: -act[c]):
                cos = _cos(_EmbedStore.get(self.fld.atoms[anc].vec),
                           _EmbedStore.get(self.fld.atoms[cand].vec))
                if not PROBE_COS_LO < cos < PROBE_COS_HI:
                    continue
                touched.append(self._handshake(anc, cand, cos))
                break   # 每锚一次偶遇：金矿要跨夜再遇才成线（三次握手）
        return touched

    def _near_linked(self, u: int, v: int) -> bool:
        """近距已关联（structural/coactive，双向）→ 不是类比；probed 不算（握手正要续）"""
        return any(e.etype != "probed"
                   and ((e.src == u and e.dst == v) or (e.src == v and e.dst == u))
                   for e in self.fld.edges.values())

    def _handshake(self, src: int, dst: int, cos: float) -> int:
        """建/续 probed 边（双向找）：confidence +PROBE_DELTA 截 1.0，
        ≥PROBE_ANALOGICAL 点亮 analogical；semantic_distance 存 1-cos"""
        for eid, e in self.fld.edges.items():
            if e.etype == "probed" and (e.src, e.dst) in ((src, dst), (dst, src)):
                e.w["confidence"] = min(1.0, e.w["confidence"] + PROBE_DELTA)
                e.w["semantic_distance"] = 1.0 - cos
                if e.w["confidence"] >= PROBE_ANALOGICAL:
                    e.analogical = True
                return eid
        return self.fld.add_edge(src, dst, "probed",
                                 {"confidence": PROBE_INIT, "semantic_distance": 1.0 - cos})


def _cos(u, v) -> float:
    if u is None or v is None:
        return 0.0
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    return float(np.dot(u, v) / (nu * nv)) if nu and nv else 0.0
