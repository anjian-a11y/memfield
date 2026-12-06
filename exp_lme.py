"""1110 离线重放数据采集：每题跑一次 put+recall，dump 全候选池
（aid/sid/t_event/cos/strength/spec/act）→ 供 rerank 策略离线扫描，免反复重嵌入。

用法: python3 exp_lme.py <OUT_JSONL> <TYPE1,TYPE2,...>
口径与 eval_lme 一致（profile qwen030 走环境变量）。
"""
from __future__ import annotations
import os

import json
import sys
import time as _time

import numpy as np

from core import Field
from eval_lme import CachedEmbedder, parse_dt
from ops import OutOp, PutOp, _EmbedStore


def main() -> None:
    out_path = sys.argv[1]
    types = {t.strip() for t in sys.argv[2].split(",") if t.strip()}
    DATA = os.environ.get("LME_DATA", "data/longmemeval_m.json")
    with open(DATA, encoding="utf-8") as f:
        data = json.load(f)

    done = set()
    if os.path.exists(out_path):
        for ln in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(ln)["qid"])
            except json.JSONDecodeError:
                continue
    print(f"[exp] start types={types} done={len(done)}", flush=True)

    emb = CachedEmbedder()
    items = [it for it in data if it["question_type"] in types and it["question_id"] not in done]
    _prio = {"single-session-preference": 0, "multi-session": 1, "temporal-reasoning": 2,
             "single-session-user": 3, "single-session-assistant": 4}
    items.sort(key=lambda it: _prio.get(it["question_type"], 9))
    _lim = int(os.environ.get("EXP_LIMIT", "0"))
    if _lim:
        items = items[:_lim]
    print(f"[exp] to_run={len(items)}", flush=True)
    for k, item in enumerate(items, 1):
        t0 = _time.time()
        fld = Field()
        put = PutOp(fld, embed=emb)
        sid2atoms: dict[str, list[int]] = {}
        for sid, dt, turns in zip(item["haystack_session_ids"], item["haystack_dates"],
                                 item["haystack_sessions"]):
            when = parse_dt(dt)
            for t in turns:
                txt = (t.get("content") or "").strip()
                if not txt:
                    continue
                ids = put.ingest({"who": t["role"], "what": txt, "when": when, "where": sid})
                sid2atoms.setdefault(sid, []).extend(ids)
        out_op = OutOp(fld, embed=emb)
        q_now = parse_dt(item["question_date"])
        out_op.recall({"what": item["question"]}, now=q_now, dbg=True)
        atom2sid = {aid: sid for sid, aids in sid2atoms.items() for aid in aids}
        cands = []
        for aid, t in out_op.dbg_scored.items():
            a = fld.atoms[aid]
            if a.slots.get("layer") == "L1" or a.superseded_by is not None:
                continue
            c = out_op.dbg_cand.get(aid)
            cands.append({"aid": aid, "sid": atom2sid.get(aid),
                          "te": round(a.t_event, 1), "t": round(float(t), 6),
                          "cos": None if c is None else round(float(c[0]), 5),
                          "ws": round(float(a.w.get("strength", 1.0)), 5),
                          "sp": round(float(a.w.get("specificity", 1.0)), 5),
                          "who": a.slots.get("who", ""),
                          "w": str(a.slots.get("what", ""))[:400]})
        rec = {"qid": item["question_id"], "qtype": item["question_type"],
               "q": item["question"], "qdate": item["question_date"],
               "now": round(q_now, 1), "gold": item["answer_session_ids"], "cands": cands}
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{k}/{len(items)}] {rec['qid']} {rec['qtype']:<26} "
              f"n_cand={len(cands)} ({_time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
