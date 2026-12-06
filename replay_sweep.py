"""1110 重排策略扫描（依赖 replay_eval 的加载与评测函数）
策略工厂约定：返回 rec_keyfn(rec) -> key_fn(cand)"""
from __future__ import annotations

import math
import sys

from replay_eval import evaluate, rows, score_of, time_window

DAY = 86400.0
BASE = lambda rec: (lambda c: c["t"])


def make_sess_boost(w, topk=3, power=1.0):
    """session 共激活聚合：每 session top-k 原子分之和（多片段同属一场景 → 整场景更相关）"""
    def rec_keyfn(rec):
        agg = {}
        for c in rec["cands"]:
            agg.setdefault(c["sid"], []).append(c["t"])
        for sid, lst in agg.items():
            lst.sort(reverse=True)
            agg[sid] = sum(v ** power for v in lst[:topk])

        def key(c):
            return c["t"] * (1.0 + w * agg.get(c["sid"], 0.0))
        return key
    return rec_keyfn


def make_time(miss):
    def rec_keyfn(rec):
        tw = time_window(rec["q"], rec["now"])

        def key(c):
            if tw is None:
                return c["t"]
            t0, t1, sigma = tw
            if sigma is None:
                inner = t0 <= c["te"] <= t1
            else:
                inner = abs(c["te"] - (t0 + t1) / 2) <= 2.0 * sigma
            return c["t"] * (1.0 if inner else miss)
        return key
    return rec_keyfn


def make_time_gauss(scale=1.0):
    def rec_keyfn(rec):
        tw = time_window(rec["q"], rec["now"])

        def key(c):
            if tw is None:
                return c["t"]
            t0, t1, sigma = tw
            if sigma is None:
                return c["t"] * (1.0 if t0 <= c["te"] <= t1 else 0.4)
            d = (c["te"] - (t0 + t1) / 2) / (scale * sigma)
            return c["t"] * math.exp(-0.5 * d * d)
        return key
    return rec_keyfn


def make_age(tau_days, alpha):
    """显式临近先验：score × (1 + age/τ)^(-α)（干净 age，不依赖衰减时钟状态）"""
    def rec_keyfn(rec):
        now = rec["now"]

        def key(c):
            age = max((now - c["te"]) / DAY, 0.0)
            return c["t"] * (1.0 + age / tau_days) ** (-alpha)
        return key
    return rec_keyfn


def make_lexical(scale):
    """词面 IDF 重排：query 实词在池内按 df 反比加权，与候选文本重叠度做乘性修正。
    机理：区分度词（guitar/neem/plesiosaur）df 低 → 权重大；套话词（recommend/tips）df 高 → 近零。"""
    def rec_keyfn(rec):
        from ops import toks
        N = len(rec["cands"])
        atoks = {}
        df = {}
        for c in rec["cands"]:
            ws = toks(c.get("w", ""))
            atoks[c["aid"]] = ws
            for w in ws:
                df[w] = df.get(w, 0) + 1
        idf = {w: math.log((N + 1.0) / (1.0 + d)) for w, d in df.items()}
        qt = {w for w in toks(rec["q"]) if w in idf}
        z = sum(idf[w] for w in qt) or 1.0

        def key(c):
            at = atoks[c["aid"]]
            s = sum(idf[w] for w in qt if w in at) / z
            return c["t"] * (1.0 + scale * s)
        return key
    return rec_keyfn


def make_role(beta_assistant, beta_user=1.0):
    """角色先验：偏好/个人事实类答案多在 user 自述，assistant 长文易占榜"""
    def rec_keyfn(rec):
        def key(c):
            b = beta_user if c.get("who") == "user" else beta_assistant
            return c["t"] * b
        return key
    return rec_keyfn


def make_sessnorm(gamma):
    """会话规模归一：长会话（sharegpt/ultrachat 巨型档）靠原子数量挤占前 k → 按池内原子数归一"""
    def rec_keyfn(rec):
        n = {}
        for c in rec["cands"]:
            n[c["sid"]] = n.get(c["sid"], 0) + 1

        def key(c):
            return c["t"] * (1.0 / (1.0 + n.get(c["sid"], 1))) ** gamma
        return key
    return rec_keyfn


def make_sesssize(gamma):
    """会话规模正向先验：池内同会话原子多 = 多轮都在讲这个题 → 整场景更可能相关
    （sessnorm 反向实证：gold 恒比干扰 session 大，故正向才对）"""
    def rec_keyfn(rec):
        n = {}
        for c in rec["cands"]:
            n[c["sid"]] = n.get(c["sid"], 0) + 1

        def key(c):
            return c["t"] * (1.0 + n.get(c["sid"], 1)) ** gamma
        return key
    return rec_keyfn


def make_combo(*makers):
    def rec_keyfn(rec):
        keys = [m(rec) for m in makers]

        def key(c):
            v = 1.0
            for k in keys:
                v *= k(c)
            return v
        return key
    return rec_keyfn


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "base"):
        evaluate("BASE(t)", BASE)
    if which in ("all", "pref"):
        for w in (0.5, 1.0, 2.0, 4.0):
            evaluate(f"sessboost w={w} top3", make_sess_boost(w, 3))
        for w in (1.0, 2.0):
            evaluate(f"sessboost w={w} top5", make_sess_boost(w, 5))
        for a in (1.2, 1.5, 2.0):
            evaluate(f"strength^a={a}", lambda rec, a=a: (lambda c: score_of(c, alpha=a)))
    if which in ("all", "age"):
        for tau in (2.0, 5.0, 10.0):
            for a in (0.5, 1.0):
                evaluate(f"age τ={tau} α={a}", make_age(tau, a))
    if which in ("all", "lex"):
        for sc in (0.5, 1.0, 2.0, 4.0):
            evaluate(f"lexical scale={sc}", make_lexical(sc))
    if which in ("all", "size"):
        for gm in (0.2, 0.35, 0.5, 0.75):
            evaluate(f"sesssize γ={gm}", make_sesssize(gm))
        evaluate("age10.5+size0.35", make_combo(make_age(10.0, 0.5), make_sesssize(0.35)))
        evaluate("age10.5+size0.5", make_combo(make_age(10.0, 0.5), make_sesssize(0.5)))
    if which in ("all", "struct"):
        for b in (0.6, 0.3):
            evaluate(f"role asst×{b}", make_role(b))
        for gm in (0.3, 0.6, 1.0):
            evaluate(f"sessnorm γ={gm}", make_sessnorm(gm))
        evaluate("age10.5+sessnorm0.5", make_combo(make_age(10.0, 0.5), make_sessnorm(0.5)))
        evaluate("age10.5+role0.6", make_combo(make_age(10.0, 0.5), make_role(0.6)))
    if which in ("all", "combo"):
        evaluate("age10.5+lex2", make_combo(make_age(10.0, 0.5), make_lexical(2.0)))
        evaluate("age10.5+lex4", make_combo(make_age(10.0, 0.5), make_lexical(4.0)))
        evaluate("age10.5+time0.25", make_combo(make_age(10.0, 0.5), make_time(0.25)))
    if which in ("all", "time"):
        for miss in (0.6, 0.4, 0.25, 0.1):
            evaluate(f"time miss={miss}", make_time(miss))
        for sc in (0.5, 1.0, 2.0):
            evaluate(f"timegauss scale={sc}", make_time_gauss(sc))
