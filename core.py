"""memfield 主场核心（从零实现，零第三方依赖）

权重场 = 记忆算法本体：原子/边存储 + Ebbinghaus 幂律衰减 + 间隔重复强化 + 束状扩散激活。
put/out/mind/link 四算子只是本场的消费者（接口见 spec.md）。

铁律：记忆永不进模型参数；原子/边只降权不删（遗忘=衰减到阈值以下，可恢复）。

shortcut: decay() 批量落袋折算，多次分步 decay 与一步到位存在幂律连乘偏差（原型期接受，
图过万原子时改为读取时惰性计算），何时升级：单场原子 > 5 万或 decay 调用频率 > 1/min
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field as dc_field
from typing import Optional

# ── 衰减律参数（Ebbinghaus 幂律，spec 冻结值）─────────────────────────
ALPHA_S = 0.5      # strength 幂律指数：S(t) = S0 (1+t/τ)^(-α)
TAU_S = 86400.0 * 7   # strength 时间常数：7 天（中期保留远优于指数）
TAU_F = 86400.0     # freshness 时间常数：1 天指数快忘（巩固窗口）
BETA = 0.3         # 强化增益基值：ΔS = β/(1+n_reinforced) 间隔重复递减
GAMMA = 0.6        # 扩散跳衰减：a_dst += a_src × conf × mode_w × γ^hop

MODE_W = {
    "recall": {"structural": 1.0, "coactive": 0.8, "probed": 0.3},
    "create": {"structural": 0.5, "coactive": 0.7, "probed": 1.2},
}
ANALOGICAL_BOOST = 1.5   # create 模式下 analogical 边加成（发散/收敛开关）
STRENGTH_FLOOR = 1e-4    # 沉睡线：拦 mind 干预降权后的记忆（遗忘主责=interference 在 mind；
                         # 时间幂律只慢退火不归零——Ebbinghaus 渐进线性质，5 年仅衰至~0.06）


@dataclass
class Atom:
    id: int
    slots: dict                      # who/when/what/where 符号槽
    t_event: float                   # 事件时间（记忆描述的事何时发生）
    t_intake: float                  # 摄入时间（何时存进来）
    vec: Optional[int] = None        # 向量库引用（bge-18088 侧 id，主场不存本体）
    w: dict = dc_field(default_factory=lambda: {
        "strength": 1.0, "freshness": 1.0, "specificity": 1.0, "valence": 0.5})
    n_reinforced: int = 0            # 已强化次数（间隔重复递减用）
    superseded_by: Optional[int] = None  # 冲突版本链：被纠正时挂新原子 id，原件不删

@dataclass
class Edge:
    src: int
    dst: int
    etype: str                       # structural（put）/ coactive（mind）/ probed（link）
    w: dict = dc_field(default_factory=lambda: {
        "confidence": 0.5, "semantic_distance": 1.0})
    analogical: bool = False         # link 远距类比金矿标记（probed 专属）


class Field:
    def __init__(self):
        self.atoms: dict[int, Atom] = {}
        self.edges: dict[int, Edge] = {}
        self._adj: dict[int, list[tuple[int, int]]] = {}   # src -> [(edge_id, dst)]
        self._next_atom = 0
        self._next_edge = 0
        self._last_decay: float = 0.0                     # 全场衰减基准钟
        self.traits: dict[str, dict] = {}                 # 人格特质账本（1108 人格线，box3/spec.md）：
        # {维度: {"s": 强度, "n": 折算次数}}——非原子不进图不吃 spread，mind 巩固折算调整
        self._last_trait_decay: float = 0.0               # 特质衰减基准钟（与 _last_decay 同模式）

    # ── 写入 ────────────────────────────────────────────────────────
    def add_atom(self, slots: dict, t_event: float, t_intake: float | None = None,
                 w: dict | None = None, vec: int | None = None) -> int:
        aid = self._next_atom; self._next_atom += 1
        wa = dict(Atom.__dataclass_fields__["w"].default_factory())
        if w: wa.update(w)
        self.atoms[aid] = Atom(aid, slots, t_event,
                               t_intake if t_intake is not None else t_event, vec, wa)
        return aid

    def add_edge(self, src: int, dst: int, etype: str,
                 w: dict | None = None, analogical: bool = False) -> int:
        assert etype in ("structural", "coactive", "probed")
        eid = self._next_edge; self._next_edge += 1
        we = dict(Edge.__dataclass_fields__["w"].default_factory())
        if w: we.update(w)
        self.edges[eid] = Edge(src, dst, etype, we, analogical and etype == "probed")
        self._adj.setdefault(src, []).append((eid, dst))
        return eid

    # ── 衰减与强化 ──────────────────────────────────────────────────
    def _decay_atom(self, a: Atom, now: float) -> None:
        """落袋折算：把 (last_decay → now) 区间的衰减算进存量，时钟拨到 now"""
        dt = now - self._last_decay
        if dt <= 0: return
        a.w["strength"] *= (1.0 + dt / TAU_S) ** (-ALPHA_S)       # 幂律：中期保留牢
        a.w["freshness"] *= 2.718281828 ** (-dt / TAU_F)          # 指数：短期快忘
        a.w["strength"] = max(a.w["strength"], 0.0)

    def decay(self, now: float | None = None) -> None:
        """全场批量衰减落袋（spread 前自动调用；多次分步折算见文件头 shortcut 注记）"""
        if now is None:
            import time; now = time.time()
        if self._last_decay <= 0.0:
            self._last_decay = now   # 钟未起算（纯新场首调）→从现在收账：不吃史前账
            return                   # （epoch-0 同款，1108 特质折算零窗口实证暴露）
        if now <= self._last_decay: return
        for a in self.atoms.values():
            self._decay_atom(a, now)
        self._last_decay = now

    def reinforce(self, atom_id: int, now: float | None = None) -> None:
        """访问强化（间隔重复效应）：增益随次数递减；触摸即重置该原子的衰减时钟
        实现：先做全场落袋到 now，再给该原子单独加增量（其 last 基准与全场同步）"""
        if now is None:
            import time; now = time.time()
        self.decay(now)
        a = self.atoms[atom_id]
        gain = BETA / (1.0 + a.n_reinforced)
        a.w["strength"] += gain
        a.n_reinforced += 1

    # ── 扩散激活 ────────────────────────────────────────────────────
    def spread(self, seeds: dict[int, float], mode: str = "recall",
               hops: int = 3, beam: int = 64, now: float | None = None) -> dict[int, float]:
        """束状扩散：种子激活沿边传导，a_dst += a_src × conf × mode_w × γ^hop
        每跳截 top-beam 防爆炸；激活允许重复到达叠加（更接近神经传导）"""
        assert mode in MODE_W
        if now is None:
            import time; now = time.time()
        self.decay(now)
        mw = MODE_W[mode]
        total: dict[int, float] = {s: v for s, v in seeds.items()}
        frontier = dict(seeds)
        for hop in range(1, hops + 1):
            influx: dict[int, float] = {}
            for aid, act in frontier.items():
                for eid, dst in self._adj.get(aid, ()):
                    e = self.edges[eid]
                    w = mw[e.etype] * (ANALOGICAL_BOOST if e.analogical and mode == "create" else 1.0)
                    influx[dst] = influx.get(dst, 0.0) + act * e.w["confidence"] * w * (GAMMA ** hop)
            if not influx: break
            top = heapq.nlargest(beam, influx.items(), key=lambda kv: kv[1])
            for aid, v in top:
                total[aid] = total.get(aid, 0.0) + v
            frontier = dict(top)   # 下一跳只从本跳 top-beam 继续
        return total

    # ── 读取 ────────────────────────────────────────────────────────
    def live(self) -> list[int]:
        """活跃原子（strength 高于遗忘阈值；沉睡的不删，可被强化唤醒）"""
        return [a.id for a in self.atoms.values() if a.w["strength"] > STRENGTH_FLOOR]

    def visible_strength(self, atom_id: int, now: float | None = None) -> float:
        """不落袋的即时读取（衰减现算，不污染存量）"""
        if now is None:
            import time; now = time.time()
        a = self.atoms[atom_id]
        dt = now - self._last_decay
        return a.w["strength"] * (1.0 + max(dt, 0.0) / TAU_S) ** (-ALPHA_S)
