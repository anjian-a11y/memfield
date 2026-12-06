"""1110 离线重排扫描：读 exp_lme dump，测多种 rerank 策略，报分题型 R@k。
基线校验：base 策略应与 data/lme_rows_m_rule.jsonl 的 hit_rank 完全一致。
"""
from __future__ import annotations

import glob
import json
import math
import re
import sys

DAY = 86400.0
DUMPS = glob.glob("data/lme_cand_*.jsonl")

rows = []
for p in DUMPS:
    with open(p, encoding="utf-8") as fp:
        for ln in fp:
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
print(f"loaded {len(rows)} questions from {len(DUMPS)} dumps")

NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
       "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
       "a": 1, "an": 1, "couple": 2, "few": 3}
WD = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
      "friday": 4, "saturday": 5, "sunday": 6}


def _num(tok: str) -> int | None:
    if tok.isdigit():
        return int(tok)
    return NUM.get(tok)


def time_window(q: str, now: float):
    """改进版时间解析 → (t0,t1,sigma)；sigma=None 表示硬窗"""
    ql = q.lower()
    if "yesterday" in ql:
        return (now - DAY, now, None)
    if "tonight" in ql:
        return (now - DAY, now, None)
    if re.search(r"\b(last|this) weekend\b", ql):
        return (now - 7 * DAY, now, None)
    if re.search(r"\b(last|this) week\b", ql):
        return (now - 7 * DAY, now, None)
    if re.search(r"\b(last|this) month\b", ql):
        return (now - 31 * DAY, now, None)
    if re.search(r"\b(last|this) year\b", ql):
        return (now - 366 * DAY, now, None)
    if re.search(r"\brecently\b|\bin recent\b", ql):
        return (now - 60 * DAY, now, None)
    m = re.search(r"\bpast\s+(\w+)\s+(day|week|month|year)s?\b", ql)
    if m:
        n = _num(m.group(1))
        mult = {"day": DAY, "week": 7 * DAY, "month": 31 * DAY, "year": 366 * DAY}[m.group(2)]
        if n:
            return (now - n * mult, now, None)
    m = re.search(r"\b(\d+|\w+)\s+(day|week|month|year)s?\s+ago\b", ql)
    if m:
        n = _num(m.group(1))
        mult = {"day": DAY, "week": 7 * DAY, "month": 31 * DAY, "year": 366 * DAY}[m.group(2)]
        if n:
            center = now - n * mult
            half = max(2 * DAY, 0.25 * n * mult)
            return (center - half, center + half, half / 2)
    m = re.search(r"\b(?:last|past|previous)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", ql)
    if m:
        # 上一个该星期几（相对 question_date 当天）
        import datetime
        dt = datetime.datetime.fromtimestamp(now, datetime.UTC)
        want = WD[m.group(1)]
        back = (dt.weekday() - want) % 7 or 7
        center = now - back * DAY
        return (center - 0.7 * DAY, center + 0.7 * DAY, 0.5 * DAY)
    return None


def score_of(c, alpha=1.0, spec_beta=1.0):
    """由 dump t 反解 act，再按 (ws^alpha, sp^beta) 重加权。
    t = act * ws * sp → act = t/(ws*sp)"""
    ws, sp, t = c["ws"], c["sp"], c["t"]
    if ws <= 0 or sp <= 0:
        return 0.0
    act = t / (ws * sp)
    return act * (ws ** alpha) * (sp ** spec_beta)


def _sid(s: str) -> str:
    """同 eval_lme._sid：gold 偶带 answer_ 前缀而 dump 侧没有（89527b6b）。"""
    return s.removeprefix("answer_")


def rank_of(rec, rec_keyfn, sess_div=0, level="sess", norm=True):
    """level="sess"（LME 官方口径：同会话原子去重）/ "atom"（旧口径）
    norm=False 用于与旧断点档（answer_ 未归一化口径）对账。"""
    cands = rec["cands"]
    key = rec_keyfn(rec)
    sc = [(c, key(c)) for c in cands]
    sc.sort(key=lambda kv: -kv[1])
    if sess_div > 0:
        head, tail, cnt = [], [], {}
        for c, v in sc:
            sid = c["sid"]
            if cnt.get(sid, 0) < sess_div:
                head.append((c, v))
                cnt[sid] = cnt.get(sid, 0) + 1
            else:
                tail.append((c, v))
        sc = head + tail
    f = _sid if norm else (lambda x: x)
    gold = {f(s) for s in rec["gold"]}
    if level == "atom":
        return next((i + 1 for i, (c, _) in enumerate(sc) if f(c["sid"]) in gold), None)
    seen, order = set(), []
    for c, _ in sc:
        if c["sid"] not in seen:
            seen.add(c["sid"])
            order.append(c["sid"])
    return next((i + 1 for i, s in enumerate(order) if f(s) in gold), None)


def evaluate(name, rec_keyfn, sel=None, sess_div=0, level="sess"):
    res = {}
    for r in rows:
        if sel and not sel(r):
            continue
        res[r["qtype"] + "|" + r["qid"]] = (r["qtype"],
                                            rank_of(r, rec_keyfn, sess_div, level))
    by = {}
    for qt, rk in res.values():
        by.setdefault(qt, []).append(rk)
    allr = [rk for _, rk in res.values()]

    def s(lst):
        n = len(lst)
        return " ".join(f"R@{k}={sum(1 for v in lst if v is not None and v <= k)/n:.3f}"
                        for k in (5, 10, 20))
    print(f"--- {name} (n={len(allr)}) {s(allr)}")
    for qt in sorted(by):
        print(f"      {qt:<28} n={len(by[qt]):>3} {s(by[qt])}")
    return by


BASERANKS = {}
with open("data/lme_rows_m_rule.jsonl", encoding="utf-8") as fp:
    for ln in fp:
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        BASERANKS[r["qid"]] = r.get("hit_rank")

def lex_keyfn(scale: float, rare: float = 0.0):
    """词面 IDF 加权分：s=命中 query 词的 idf 占比；score=t*(1+scale*s)。
    rare>0 时只计 df/N<rare 的稀有词（泛词题如 preference 免疫噪声词）。"""
    from ops import toks
    cache: dict = {}

    def prep(rec):
        key = rec["qid"]
        if key in cache:
            return cache[key]
        cands = rec["cands"]
        N = len(cands)
        df: dict = {}
        for x in cands:
            for w in toks(x.get("w", "")):
                df[w] = df.get(w, 0) + 1
        idf = {w: math.log((N + 1) / (1 + d)) for w, d in df.items()}
        qts = {w for w in toks(rec["q"]) if w in idf and (rare <= 0 or df[w] / N < rare)}
        z = sum(idf[w] for w in qts) or 1.0
        cache[key] = (qts, idf, z, {c["aid"]: toks(c.get("w", "")) for c in cands})
        return cache[key]

    def kf(rec):
        qts, idf, z, ats = prep(rec)

        def f(c):
            s = sum(idf[w] for w in qts if w in ats[c["aid"]]) / z
            return c["t"] * (1 + scale * s)
        return f
    return kf


if __name__ == "__main__":
    BASE = lambda rec: (lambda c: c["t"])
    # 基线校验（atom 旧口径 + 未归一 gold，与断点档 hit_rank 原样对账）
    mism = 0
    for r in rows:
        rk = rank_of(r, BASE, level="atom", norm=False)
        if BASERANKS.get(r["qid"]) != rk:
            mism += 1
            if mism <= 8:
                print(f"[MISMATCH] {r['qid']} dump={rk} ckpt={BASERANKS.get(r['qid'])}")
    print(f"[baseline mismatch] {mism}/{len(rows)}")
    evaluate("BASE(t) 会话级", BASE)
    evaluate("BASE(t) 原子级", BASE, level="atom")
    miss = [(r["qtype"], r["qid"], rank_of(r, BASE), rank_of(r, BASE, level="atom"))
            for r in rows if (rank_of(r, BASE) or 10 ** 9) > 20]
    if miss:
        print(f"[R@20 miss] {len(miss)} 题（qtype/qid/会话级/原子级）")
        for qt, qid, sr, ar in sorted(miss):
            print(f"      {qt:<28} {qid:<20} sess={sr} atom={ar}")
    if "--scan" in sys.argv:
        for rare in (0.0, 0.02, 0.05, 0.1):
            for scale in (0.1, 0.15, 0.2, 0.3):
                evaluate(f"lex s{scale} rare{rare}", lex_keyfn(scale, rare))
