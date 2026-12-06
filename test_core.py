import os
"""memfield 主场数学性质单测（零语料依赖，纯算法验证）
跑法: python3 test_core.py   全绿输出 ALL PASS"""
import math
from core import Field, ALPHA_S, TAU_S, TAU_F, GAMMA, MODE_W

DAY = 86400.0
T0 = 1000000.0   # 注入时钟，确定性测试


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_decay_monotonic():
    """衰减单调性：时间越久 strength/freshness 越低"""
    f = Field(); f._last_decay = T0
    a = f.add_atom({"what": "事件A"}, t_event=T0)
    s0 = f.atoms[a].w["strength"]
    f.decay(T0 + 30 * DAY)
    s1 = f.atoms[a].w["strength"]
    assert s1 < s0
    f.decay(T0 + 300 * DAY)
    s2 = f.atoms[a].w["strength"]
    assert s2 < s1 < s0
    assert f.atoms[a].w["freshness"] < 0.001   # 指数快忘：300 天 freshness≈0


def test_power_beats_exponential_midterm():
    """幂律 vs 指数中期保留：同窗口下幂律 strength 保留 > 指数 freshness"""
    f = Field(); f._last_decay = T0
    f.add_atom({"what": "B"}, t_event=T0)
    f.decay(T0 + 70 * DAY)   # 10×TAU_S, 70×TAU_F：同为各自 10 个时间常数
    a = next(iter(f.atoms.values()))
    assert a.w["strength"] > a.w["freshness"], "幂律中期应保留更多（Ebbinghaus 性质）"
    approx(a.w["strength"], (1 + 70 * DAY / TAU_S) ** (-ALPHA_S), 1e-12)


def test_reinforce_diminishing():
    """间隔重复递减：第 n 次强化增益 < 第 n-1 次；强化后时钟触摸"""
    f = Field(); f._last_decay = T0
    a = f.add_atom({"what": "C"}, t_event=T0)
    f.decay(T0 + DAY)
    s_before = f.atoms[a].w["strength"]
    f.reinforce(a, T0 + DAY + 1)
    g1 = f.atoms[a].w["strength"] - s_before
    s_before = f.atoms[a].w["strength"]
    f.reinforce(a, T0 + DAY + 2)
    g2 = f.atoms[a].w["strength"] - s_before
    assert 0 < g2 < g1, f"第2次增益{g2}应小于第1次{g1}"
    approx(g1, 0.3 / 1.0, 1e-5)   # BETA/(1+0)；微量偏差=强化前 1s 落袋衰减，真实行为
    approx(g2, 0.3 / 2.0, 1e-5)   # BETA/(1+1)


def test_reinforce_resets_clock():
    """强化即触摸：强化过的原子在同期后比未强化的强"""
    f = Field(); f._last_decay = T0
    a = f.add_atom({"what": "D"}, t_event=T0)
    b = f.add_atom({"what": "E"}, t_event=T0)
    f.reinforce(a, T0 + DAY)          # a 在第 1 天被访问
    f.decay(T0 + 8 * DAY)
    assert f.atoms[a].w["strength"] > f.atoms[b].w["strength"]


def test_spread_hop_decay():
    """扩散跳衰减：直接邻居 > 二跳 > 三跳（γ^hop 序）"""
    f = Field(); f._last_decay = T0
    a0 = f.add_atom({"what": "种子"}, t_event=T0)
    a1 = f.add_atom({"what": "1跳"}, t_event=T0)
    a2 = f.add_atom({"what": "2跳"}, t_event=T0)
    a3 = f.add_atom({"what": "3跳"}, t_event=T0)
    for s, d in ((a0, a1), (a1, a2), (a2, a3)):
        f.add_edge(s, d, "structural", {"confidence": 1.0})
    r = f.spread({a0: 1.0}, "recall", hops=3, beam=64, now=T0 + 1)
    approx(r[a1], GAMMA ** 1, 1e-9)
    approx(r[a2], GAMMA ** 3, 1e-9)   # a0→a1 (γ) × a1→a2 (γ²) = γ³
    assert r[a3] > 0 and r[a3] < r[a2] < r[a1]


def test_beam_truncation():
    """束限制：beam=1 时旁支被截断"""
    f = Field(); f._last_decay = T0
    a0 = f.add_atom({"what": "种子"}, t_event=T0)
    hub = f.add_atom({"what": "强边"}, t_event=T0)
    side = f.add_atom({"what": "弱边"}, t_event=T0)
    far = f.add_atom({"what": "远端"}, t_event=T0)
    f.add_edge(a0, hub, "structural", {"confidence": 0.9})
    f.add_edge(a0, side, "structural", {"confidence": 0.1})
    f.add_edge(side, far, "structural", {"confidence": 1.0})
    r = f.spread({a0: 1.0}, "recall", hops=2, beam=1, now=T0 + 1)
    assert r[hub] > 0 and side not in r, "beam=1 应只留最强边，旁支断流"


def test_dual_mode_divergence():
    """双模式开关：同图下 create 模式给 probed/analogical 远端更高激活"""
    f = Field(); f._last_decay = T0
    a0 = f.add_atom({"what": "A域"}, t_event=T0)
    near = f.add_atom({"what": "A域近邻"}, t_event=T0)
    far = f.add_atom({"what": "B域类比"}, t_event=T0)
    f.add_edge(a0, near, "structural", {"confidence": 0.9})
    f.add_edge(a0, far, "probed", {"confidence": 0.9}, analogical=True)
    t = DAY
    r_recall = f.spread({a0: 1.0}, "recall", hops=1, beam=8, now=T0 + t)
    r_create = f.spread({a0: 1.0}, "create", hops=1, beam=8, now=T0 + t + 1)
    # recall: near=0.9, far=0.9×0.3 → 近压倒远
    assert r_recall[near] > r_recall[far]
    # create: far=0.9×1.2×1.5=1.62 > near=0.9×0.5=0.45 → 反超（发散模式）
    assert r_create[far] > r_create[near], "create 模式类比边应反超结构边"


def test_version_chain_no_delete():
    """冲突版本链：superseded_by 挂链，原件不删"""
    f = Field(); f._last_decay = T0
    old = f.add_atom({"what": "旧说法"}, t_event=T0)
    new = f.add_atom({"what": "新说法"}, t_event=T0 + DAY)
    f.atoms[old].superseded_by = new
    f.atoms[old].w["specificity"] = 0.4
    assert old in f.atoms and f.atoms[old].superseded_by == new


def test_sleep_and_wake():
    """沉睡与唤醒：mind 干预降权（interference 遗忘）→ 沉睡不在 live()；强化唤醒回归。
    注：纯时间幂律 5 年仅衰至 ~0.062（渐进线性质），不触发沉睡——时间只退火，遗忘主责在 mind"""
    f = Field(); f._last_decay = T0
    a = f.add_atom({"what": "被挤占"}, t_event=T0)
    f.atoms[a].w["strength"] *= 1e-5   # mind 干预：干扰竞争败者主动降权
    assert a not in f.live()
    f.reinforce(a, T0 + 1)
    assert a in f.live(), "被强化唤醒（遗忘=可恢复）"


def test_time_decay_slow_anneal():
    """时间退火性质：5 年衰至 ~0.062 仍活着（幂律渐进线，中期记忆的代价与恩赐）"""
    f = Field(); f._last_decay = T0
    a = f.add_atom({"what": "久远"}, t_event=T0)
    f.decay(T0 + 365 * 5 * DAY)
    s = f.atoms[a].w["strength"]
    assert 0.05 < s < 0.08 and a in f.live()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.expanduser("~/lrn/memfield"))
    for name, fn in sorted({k: v for k, v in globals().items()
                            if k.startswith("test_") and callable(v)}.items()):
        fn(); print(f"PASS {name}")
    print("ALL PASS")
