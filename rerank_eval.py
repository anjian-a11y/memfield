"""1110 两阶段检索离线验证：bi-encoder 召回池 → cross-encoder（bge-reranker-v2-m3）精排。

用法：
  python3 rerank_eval.py [--types t1,t2] [--topk 0] [--workers 4]
输出：BASE 与 rerank / RRF 混合的 R@5/10/20 分题型对比。
分数缓存 data/rerank_cache.jsonl（key=qid:aid），可反复扫描零重算。
"""
from __future__ import annotations
import os

import glob
import json
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("RERANK_URL", "http://127.0.0.1:18099/v1/rerank")
CACHE = "data/rerank_cache.jsonl"
BATCH = 16   # 每请求文档数（-c 16384 -np 4 → 每槽 4096 token，16×~120 token 安全）

args = sys.argv[1:]
TYPES = None
TOPK = 0
WORKERS = 4
i = 0
while i < len(args):
    if args[i] == "--types":
        TYPES = set(args[i + 1].split(",")); i += 2
    elif args[i] == "--topk":
        TOPK = int(args[i + 1]); i += 2
    elif args[i] == "--workers":
        WORKERS = int(args[i + 1]); i += 2
    else:
        i += 1

rows = []
for p in sorted(glob.glob("data/lme_cand_*.jsonl")):
    for ln in open(p, encoding="utf-8"):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if TYPES and r["qtype"] not in TYPES:
            continue
        if not (r["cands"] and r["cands"][0].get("w")):
            continue          # 无原子文本的旧 dump 跳过
        rows.append(r)
print(f"[load] {len(rows)} recs (types={TYPES or 'ALL'})")

BASERANKS = {}
for ln in open("data/lme_rows_m_rule.jsonl", encoding="utf-8"):
    try:
        r = json.loads(ln)
    except json.JSONDecodeError:
        continue
    if "qid" in r:
        BASERANKS[r["qid"]] = r.get("hit_rank")

cache: dict[str, float] = {}
if os.path.exists(CACHE):
    for ln in open(CACHE, encoding="utf-8"):
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            continue
        cache[f"{d['qid']}:{d['aid']}"] = d["s"]
print(f"[cache] {len(cache)} scores")


def _req(q, docs):
    body = json.dumps({"model": "bge-reranker", "query": q, "documents": docs}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["results"]


lock = threading.Lock()
todo = []
for r in rows:
    cands = r["cands"] if not TOPK else r["cands"][:TOPK]
    for c in cands:
        k = f"{r['qid']}:{c['aid']}"
        if k not in cache:
            todo.append((k, r["q"], c["w"][:600]))
print(f"[rerank] pending {len(todo)} pairs, workers={WORKERS}")


def work(chunk):
    for q, group in chunk:
        try:
            res = _req(q, [t for _, _, t in group])
        except Exception as e:                      # 服务侧偶发 500：留空重试
            print(f"[warn] {e}")
            continue
        line = []
        with lock:
            for (k, _, _), it in zip(group, res):
                cache[k] = it["relevance_score"]
                qid, aid = k.split(":")
                line.append({'qid': qid, 'aid': int(aid), 's': it['relevance_score']})
        with open(CACHE, "a", encoding="utf-8") as f:
            for d in line:
                f.write(json.dumps(d) + "\n")


# 组装 (qid → 同题同 query 的待算文档分组)，再切 BATCH
by_q = {}
for k, q, t in todo:
    by_q.setdefault(q, []).append((k, q, t))
jobs = []
for q, group in by_q.items():
    for j in range(0, len(group), BATCH):
        jobs.append((q, group[j:j + BATCH]))
print(f"[rerank] {len(jobs)} requests")
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    list(ex.map(work, [[j] for j in jobs]))
print(f"[rerank] done, cache={len(cache)}")


def ranks_of(rec, keyfn):
    gold = set(rec["gold"])
    sc = sorted(((c, keyfn(rec, c)) for c in rec["cands"]), key=lambda kv: -kv[1])
    return next((i + 1 for i, (c, _) in enumerate(sc) if c["sid"] in gold), None)


def report(name, keyfn, sel=None):
    res = []
    by = {}
    for r in rows:
        if sel and not sel(r):
            continue
        rk = ranks_of(r, keyfn)
        res.append(rk)
        by.setdefault(r["qtype"], []).append(rk)

    def s(lst):
        n = len(lst)
        return " ".join(f"R@{k}={sum(1 for v in lst if v is not None and v <= k)/n:.3f}"
                        for k in (5, 10, 20))
    print(f"--- {name:<26} n={len(res):>3} {s(res)}")
    for qt in sorted(by):
        print(f"      {qt:<28} n={len(by[qt]):>3} {s(by[qt])}")
    return by


def rs(rec, c):
    return cache.get(f"{rec['qid']}:{c['aid']}", -99.0)


_pos = {}


def _positions(rec):
    p = _pos.get(rec["qid"])
    if p is None:
        bp = {c["aid"]: i for i, c in enumerate(
            sorted(rec["cands"], key=lambda c: -c["t"]))}
        rr = sorted(rec["cands"], key=lambda c: -rs(rec, c))
        rp = {c["aid"]: i for i, c in enumerate(rr)}
        p = _pos[rec["qid"]] = (bp, rp)
    return p


BASE = lambda rec, c: c["t"]
RERANK = rs


# RRF：1/(60+base_rank) + 1/(60+rerank_rank)
def rrf(rec, c):
    bp, rp = _positions(rec)
    return 1.0 / (60 + bp[c["aid"]]) + 1.0 / (60 + rp[c["aid"]])


report("BASE(t)", BASE)
report("RERANK", RERANK)
report("RRF(base,rerank)", rrf)
