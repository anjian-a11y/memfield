"""离线重放器：吃 eval dump 的候选明细（cand: aid/sid/cos/p/w_s/w_sp），扫 th×种子策略
用法: python3 replay_th.py data/ssp_<qt>_rows.json
重放口径（纯 put 场 spread=种子直通）：seed=闸后候选 → t=seed×w_s×w_sp → 按 t 降序 → any-hit gold sid
"""
import json
import sys

from heads import load as _head_load

K_LIST = (5, 10, 20)
HEAD = _head_load("out_head")
BASE_TH = HEAD.th


def replay(rows, th, seed_fn):
    out = []
    for r in rows:
        if not r.get("cand"):
            continue
        gold = r["gold"]
        scored = [(seed_fn(c["cos"], c["p"]) * c["w_s"] * c["w_sp"], c["sid"])
                  for c in r["cand"] if seed_fn(c["cos"], c["p"]) >= 0]  # <0 = 未过闸
        scored.sort(key=lambda x: -x[0])
        rank = next((i + 1 for i, (_, sid) in enumerate(scored) if sid in gold), None)
        out.append(rank)
    return out


def show(name, ranks):
    if not ranks:
        return
    print(f"{name:<30} n={len(ranks)} "
          + " ".join(f"R@{k}={sum(1 for x in ranks if x is not None and x <= k) / len(ranks):.3f}"
                     for k in K_LIST))


def main():
    rows = json.load(open(sys.argv[1], encoding="utf-8"))
    # gold 侧表：qid → answer_session_ids（rows 无 gold，从源数据补）
    data = json.load(open("data/longmemeval_s_cleaned.json", encoding="utf-8"))
    qid2gold = {d["question_id"]: set(d["answer_session_ids"]) for d in data}
    for r in rows:
        r["gold"] = qid2gold[r["qid"]]

    for th in (BASE_TH, 0.10, 0.08, 0.05, 0.03, 0.02, 0.01, 0.0):
        show(f"p-seed th={th:.4f}", replay(rows, th, lambda c, p: p if p >= th else -1))
    show("cos-seed th=0", replay(rows, 0, lambda c, p: c))
    show("0.8-seed th=0(退化对照)", replay(rows, 0, lambda c, p: 0.8))


if __name__ == "__main__":
    main()
