import os
"""memfield put/out 规则版单测（embed=None 纯符号槽，零网络依赖）
跑法: python3 test_ops.py   全绿输出 ALL PASS"""
import sys

sys.path.insert(0, os.path.expanduser("~/lrn/memfield"))

from core import Field
from ops import LinkOp, MindOp, OutOp, PutOp, _EmbedStore, _valence

DAY = 86400.0
T0 = 1000000.0

# 假向量簇（三维控余弦）：V_SIM↔V_WEAK cos=0.65（阈值下），V_SIM↔V_SIM cos=1.0
V_SIM = [1.0, 0.0, 0.0]
V_HUB = [0.0, 1.0, 0.0]
V_WEAK = [0.65, 0.0, 0.76]


def mkfield():
    f = Field()
    f._last_decay = T0
    return f


def test_valence_rules():
    """valence 规则分类器：关键词表三档 + 默认"""
    assert _valence("服务器崩溃了，必须马上处理") == 0.9
    assert _valence("项目今天定稿上线") == 0.8
    assert _valence("突然的灵感：衰减用幂律") == 0.7
    assert _valence("今天天气不错") == 0.5


def test_ingest_structure():
    """单事件入库：主事件+子事实各一原子，主事件为枢纽建 structural 边"""
    f = mkfield()
    put = PutOp(f)
    ids = put.ingest({"who": "用户", "what": "拍板 memfield 主场方案",
                      "where": "~/lrn", "when": T0,
                      "facts": ["衰减律用幂律", "顿悟：遗忘主责在 mind"]})
    assert len(ids) == 3 and len(f.atoms) == 3
    assert len(f.edges) == 2, "两条枢纽边（主→子×2）"
    for e in f.edges.values():
        assert e.src == ids[0] and e.etype == "structural" and e.w["confidence"] == 0.9
    assert f.atoms[ids[0]].w["valence"] == 0.8, "『拍板』→ 0.8 档"
    assert f.atoms[ids[1]].slots["what"] == "衰减律用幂律"
    assert f.atoms[ids[2]].w["valence"] == 0.7, "『灵感/主责』→ 子事实独立分档"


def test_conflict_version_chain():
    """冲突裁决：同 who+what 重复摄入 → 旧原子降权挂链不删，提取时只出新版"""
    f = mkfield()
    put = PutOp(f)
    old = put.ingest({"who": "用户", "what": "端口定 18087", "when": T0})[0]
    new = put.ingest({"who": "用户", "what": "端口定 18087", "when": T0 + DAY})[0]
    assert old != new
    assert old in f.atoms, "原件不删（遗忘=可恢复）"
    assert f.atoms[old].superseded_by == new
    assert abs(f.atoms[old].w["specificity"] - 0.4) < 1e-9, "旧版特异性 ×0.4"
    out = OutOp(f)
    b = out.recall({"who": "用户"}, now=T0 + DAY + 1)
    got = [e["id"] for e in b.verbatim + b.gist + b.ambient]
    assert old not in got and new in got, "版本链沿新，旧版不出场"


def test_recall_miniloop():
    """能存能取最小闭环：ingest → recall(who) → 主事件 verbatim 命中"""
    f = mkfield()
    PutOp(f).ingest({"who": "用户", "what": "flash 98K needle 3/3 全对", "when": T0})
    b = OutOp(f).recall({"who": "用户"}, now=T0 + 1)
    assert b.seeds_used and all(v == 1.0 for v in b.seeds_used.values())
    assert any("needle" in e["what"] for e in b.verbatim), "主事件应 verbatim 级命中"


def test_temperature_buckets():
    """温度分级：种子 verbatim / 一跳 gist / 二跳 ambient + what 截断"""
    f = mkfield()
    s = f.add_atom({"who": "甲", "what": "枢纽记忆"}, t_event=T0)
    near = f.add_atom({"who": "", "what": "近邻要点"}, t_event=T0)
    far = f.add_atom({"who": "", "what": "背景" * 30}, t_event=T0)
    f.add_edge(s, near, "structural", {"confidence": 0.9})
    f.add_edge(near, far, "structural", {"confidence": 0.9})
    b = OutOp(f).recall({"who": "甲"}, hops=3, now=T0 + 1)
    # s: t≈1.0 verbatim；near: 0.9×γ=0.54 gist；far: 0.54×0.9×γ²=0.175 ambient
    assert [e["id"] for e in b.verbatim] == [s]
    assert [e["id"] for e in b.gist] == [near]
    assert [e["id"] for e in b.ambient] == [far]
    assert len(b.ambient[0]["what"]) <= 40, "低置信背景线索截断 40 字"


def test_dual_mode_end_to_end():
    """双模式端到端：create 模式类比远端反超进 verbatim，recall 模式沉底 ambient"""
    f = mkfield()
    s = f.add_atom({"who": "甲", "what": "A 域问题"}, t_event=T0)
    near = f.add_atom({"who": "", "what": "A 域近邻"}, t_event=T0)
    far = f.add_atom({"who": "", "what": "B 域类比"}, t_event=T0)
    f.add_edge(s, near, "structural", {"confidence": 0.9})
    f.add_edge(s, far, "probed", {"confidence": 0.9}, analogical=True)
    o = OutOp(f)
    b_rec = o.recall({"who": "甲"}, hops=1, now=T0 + 1)
    b_cre = o.recall({"who": "甲"}, mode="create", hops=1, now=T0 + 2)
    ids_rec = [e["id"] for e in b_rec.verbatim + b_rec.gist + b_rec.ambient]
    assert far in ids_rec and far not in [e["id"] for e in b_rec.verbatim]
    assert far in [e["id"] for e in b_cre.verbatim], "create 发散模式：类比金矿反超结构边"


def test_embed_seed_threshold_and_context_pull():
    """向量撒种阈值 + 上下文重建：cos≥0.70 才撒种；子事实直命中拉回枢纽（gist）"""
    f = mkfield()
    sim = lambda text: _EmbedStore.put(V_SIM if "长上下文" in text else V_HUB)
    ids = PutOp(f, embed=sim).ingest(
        {"who": "乙", "what": "主事件乙", "when": T0, "facts": ["flash 长上下文唯一解"]})
    # 强 cue（cos=1.0）：子事实 verbatim，枢纽被拉回 gist（t=0.8×0.9×γ=0.432）
    b = OutOp(f, embed=sim).recall({"what": "长上下文窗口怎么样"}, now=T0 + 1)
    assert [e["id"] for e in b.verbatim] == [ids[1]]
    assert [e["id"] for e in b.gist] == [ids[0]], "上下文重建：子事实命中拉回枢纽事件"
    # 弱 cue（对子事实 cos=0.65、对枢纽 cos=0.0）：不撒种，bundle 全空
    weak = lambda text: _EmbedStore.put(V_WEAK)
    b2 = OutOp(f, embed=weak).recall({"what": "半相关"}, now=T0 + 1)
    assert not (b2.verbatim or b2.gist or b2.ambient), "cos<SEED_COS 全场静默"


def test_mind_freshness_migration():
    """巩固迁移：freshness 折算进 strength 后清零；二轮不再收账"""
    f = mkfield()
    a = f.add_atom({"who": "甲", "what": "新记忆"}, t_event=T0)
    r = MindOp(f).consolidate(now=T0 + 2, n_replay=0)
    assert r["migrated"] == 1
    assert f.atoms[a].w["freshness"] == 0.0
    assert abs(f.atoms[a].w["strength"] - 1.5) < 1e-3, "S0=1 + κ×F=0.5"
    r2 = MindOp(f).consolidate(now=T0 + 3, n_replay=0)
    assert r2["migrated"] == 0 and abs(f.atoms[a].w["strength"] - 1.5) < 1e-3


def test_mind_replay_reinforces():
    """重放巩固：锚点被 reinforce；池小于 n_replay 时按池截（k=min）"""
    f = mkfield()
    a = f.add_atom({"who": "甲", "what": "高情绪"}, t_event=T0, w={"valence": 0.9})
    r = MindOp(f).consolidate(now=T0 + 1, n_replay=2)
    assert r["replayed"] == [a] and f.atoms[a].n_reinforced == 1


def test_mind_coactive_edge():
    """共激活练边：重放锚点扩散到的邻伴建 coactive 边，再放一轮 confidence 递增截 1.0"""
    f = mkfield()
    A = f.add_atom({"who": "甲", "what": "锚"}, t_event=T0, w={"valence": 0.9})
    B = f.add_atom({"who": "乙", "what": "邻伴"}, t_event=T0)
    f.add_edge(A, B, "structural", {"confidence": 0.9})
    mind = MindOp(f, rng=_FixedRng())
    r1 = mind.consolidate(now=T0 + 1, n_replay=1)
    ca = [e for e in f.edges.values() if e.etype == "coactive"]
    assert r1["coactive_new"] == 1 and len(ca) == 1
    assert ca[0].src == A and ca[0].dst == B and ca[0].w["confidence"] == 0.4
    r2 = mind.consolidate(now=T0 + 2, n_replay=1)
    assert r2["coactive_strengthened"] == 1 and abs(ca[0].w["confidence"] - 0.6) < 1e-9


def test_mind_gist_merge_sleep_and_wake():
    """gist 合并（interference 遗忘主责）：同 who 近义对 → 要点吸收细节，
    细节 specificity 降 + 沉睡（可强化唤醒）+ 聚合边；异 who 不并"""
    f = mkfield()
    sim = lambda text: _EmbedStore.put(V_SIM if "主题" in text else V_HUB)
    strong = PutOp(f, embed=sim).ingest(
        {"who": "用户", "what": "主题甲要点拍板", "when": T0})[0]
    weak = f.add_atom({"who": "用户", "what": "主题甲细节片段"}, t_event=T0,
                      w={"strength": 0.2}, vec=sim("主题甲细节片段"))
    other = f.add_atom({"who": "路人", "what": "主题甲同名异主"}, t_event=T0,
                       vec=sim("主题甲同名异主"))
    r = MindOp(f, rng=_FixedRng()).consolidate(now=T0 + 1, n_replay=0)
    assert r["merged"] == [(weak, strong)], "同 who 且 cos≥0.8：要点吸收细节；异 who 不并"
    aw = f.atoms[weak]
    assert abs(aw.w["specificity"] - 0.6) < 1e-9
    assert weak not in f.live(), "细节沉睡（interference）"
    assert other in f.live() and f.atoms[other].w["strength"] > 0.9
    assert f.atoms[other].w["specificity"] == 1.0, "异 who 原子不被合并碰"
    f.reinforce(weak, T0 + 2)
    assert weak in f.live(), "沉睡细节可被强化唤醒（遗忘=可恢复）"
    ce = [e for e in f.edges.values() if e.etype == "coactive"]
    assert ce and ce[0].src == weak and ce[0].dst == strong and ce[0].w["confidence"] == 0.7


def test_link_three_handshake():
    """三次握手：偶遇建 probed 0.2 → 再遇 0.45 → 成线 0.7 点亮 analogical，
    此后 create 模式提取类比金矿进 verbatim"""
    f = mkfield()
    A = f.add_atom({"who": "甲", "what": "A 域锚点"}, t_event=T0, vec=_EmbedStore.put(V_SIM))
    f.add_atom({"who": "", "what": "桥"}, t_event=T0, vec=_EmbedStore.put(V_HUB))
    C = f.add_atom({"who": "乙", "what": "B 域远端"}, t_event=T0, vec=_EmbedStore.put(V_WEAK))
    f.add_edge(A, 1, "structural", {"confidence": 0.9})
    f.add_edge(1, C, "structural", {"confidence": 0.9})
    ln = LinkOp(f, rng=_FixedRng())
    r1 = ln.probe(budget=1, now=T0 + 1)   # C 两跳激活 0.044 过地板，cos=0.65 中距带
    e1 = f.edges[r1[0]]
    assert e1.etype == "probed" and e1.src == A and e1.dst == C
    assert abs(e1.w["confidence"] - 0.2) < 1e-9 and not e1.analogical
    assert abs(e1.w["semantic_distance"] - 0.35) < 1e-3, "semantic_distance = 1-cos"
    r2 = ln.probe(budget=1, now=T0 + 2)   # 弱 probed 边仍导电（create 权 1.2）：再遇 +0.25
    assert r2 == [r1[0]] and abs(e1.w["confidence"] - 0.45) < 1e-9 and not e1.analogical
    r3 = ln.probe(budget=1, now=T0 + 3)   # 第三次握手成线：0.7 点亮金矿
    assert r3 == [r1[0]] and abs(e1.w["confidence"] - 0.7) < 1e-9 and e1.analogical
    b = OutOp(f).recall({"who": "甲"}, mode="create", hops=1, now=T0 + 4)
    assert C in [e["id"] for e in b.verbatim], "analogical×1.5 加成：远端类比进 verbatim"


def test_link_near_synonym_not_probed():
    """中距带过滤：cos≥0.80 近义对（merge 地盘）不建边，中距候选照常"""
    f = mkfield()
    A = f.add_atom({"who": "甲", "what": "锚"}, t_event=T0, vec=_EmbedStore.put(V_SIM))
    f.add_atom({"who": "", "what": "桥"}, t_event=T0, vec=_EmbedStore.put(V_HUB))
    N = f.add_atom({"who": "乙", "what": "近义对"}, t_event=T0, vec=_EmbedStore.put(V_SIM))
    M = f.add_atom({"who": "丙", "what": "中距对"}, t_event=T0, vec=_EmbedStore.put(V_WEAK))
    f.add_edge(A, 1, "structural", {"confidence": 0.9})
    f.add_edge(1, N, "structural", {"confidence": 0.9})
    f.add_edge(1, M, "structural", {"confidence": 0.9})
    r = LinkOp(f, rng=_FixedRng()).probe(budget=1, now=T0 + 1)
    probed = [e for e in f.edges.values() if e.etype == "probed"]
    assert len(r) == 1 and len(probed) == 1
    assert probed[0].src == A and probed[0].dst == M, "cos=1.0 太近跳过，只对中距对握手"
    assert not any((e.src == A and e.dst == N) or (e.src == N and e.dst == A)
                   for e in f.edges.values())


def test_link_near_linked_skipped():
    """已有 structural/coactive 关联的对不探测（近距关联不是类比）"""
    f = mkfield()
    A = f.add_atom({"who": "甲", "what": "锚"}, t_event=T0, vec=_EmbedStore.put(V_SIM))
    B = f.add_atom({"who": "乙", "what": "直连邻"}, t_event=T0, vec=_EmbedStore.put(V_WEAK))
    f.add_edge(A, B, "structural", {"confidence": 0.9})   # cos=0.65 本在带内，但已近距关联
    r = LinkOp(f, rng=_FixedRng()).probe(budget=1, now=T0 + 1)
    assert r == [] and not any(e.etype == "probed" for e in f.edges.values())


def test_link_budget():
    """budget 控锚数：budget=1 只探首锚一条边，放开后两锚各自成边（互不串扰）"""
    f = mkfield()
    A1 = f.add_atom({"who": "甲", "what": "锚一"}, t_event=T0, vec=_EmbedStore.put(V_SIM))
    f.add_atom({"who": "", "what": "桥一"}, t_event=T0, vec=_EmbedStore.put(V_HUB))
    C1 = f.add_atom({"who": "乙", "what": "远一"}, t_event=T0, vec=_EmbedStore.put(V_WEAK))
    f.add_edge(A1, 1, "structural", {"confidence": 0.9})
    f.add_edge(1, C1, "structural", {"confidence": 0.9})
    A2 = f.add_atom({"who": "丙", "what": "锚二"}, t_event=T0, vec=_EmbedStore.put(V_SIM))
    f.add_atom({"who": "", "what": "桥二"}, t_event=T0, vec=_EmbedStore.put(V_HUB))
    C2 = f.add_atom({"who": "丁", "what": "远二"}, t_event=T0, vec=_EmbedStore.put(V_WEAK))
    f.add_edge(A2, 4, "structural", {"confidence": 0.9})
    f.add_edge(4, C2, "structural", {"confidence": 0.9})
    ln = LinkOp(f, rng=_FixedRng())
    assert len(ln.probe(budget=1, now=T0 + 1)) == 1
    assert len(ln.probe(budget=8, now=T0 + 2)) == 2   # 锚一续握手 + 锚二新偶遇
    probed = {e.src: e for e in f.edges.values() if e.etype == "probed"}
    assert set(probed) == {A1, A2}
    assert abs(probed[A1].w["confidence"] - 0.45) < 1e-9
    assert abs(probed[A2].w["confidence"] - 0.2) < 1e-9


def test_link_anchor_jump_cross_event():
    """锚跳跨事件：结构边不跨事件，同 who 联想撒种才能把别的事件带进候选"""
    f = mkfield()
    emb = lambda text: _EmbedStore.put(
        V_WEAK if "B 域" in text else (V_HUB if "细节" in text else V_SIM))
    put = PutOp(f, embed=emb)
    e1 = put.ingest({"who": "用户", "what": "A 域拍板 X", "when": T0, "facts": ["细节甲"]})
    e2 = put.ingest({"who": "用户", "what": "B 域拍板 Y", "when": T0, "facts": ["细节乙"]})
    ln = LinkOp(f, rng=_FixedRng())
    r = ln.probe(budget=1, now=T0 + 1)   # 锚=atom0（A 域枢纽），同 who 联想点亮 B 事件
    assert len(r) == 1
    e = f.edges[r[0]]
    assert e.src == e1[0] and e.dst == e2[0], "跨事件 probed：A 枢纽 ↔ B 枢纽"
    assert e.etype == "probed" and abs(e.w["confidence"] - 0.2) < 1e-9


class _FixedRng:
    """注入 MindOp/LinkOp 的定针 rng：choices 恒返 pop[0]、sample 取前 k（按插入序）"""

    def choices(self, pop, weights=None, k=0):
        return [pop[0]] * k

    def sample(self, pop, k=0):
        return list(pop[:k])


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items()
                            if k.startswith("test_") and callable(v)}.items()):
        fn(); print(f"PASS {name}")
    print("ALL PASS")
