"""rule 档撒种扫档器：吃 eval_lme jsonl 断点档（cand: aid/sid/cos/p/w_s/w_sp），扫 SEED_COS×种子策略
重放口径（纯 put 场 spread=种子直通）：seed=闸后候选 → t=seed×w_s×w_sp → 按 t 降序 → any-hit gold sid
sanity：th=0.20/0.8-seed 应≈在线 0.20 档成绩（.156/.252/.416），偏离大=spread 传导显著、离线扫档失效
用法: python3 replay_seed.py data/lme_rows_rule.jsonl
"""
import json
import sys

K_LIST = (5, 10, 20)


def replay(rows, seed_fn):
    out = []
    for r in rows:
        if not r.get("cand"):
            continue
        gold = r["gold"]
        scored = [(seed_fn(c["cos"]) * c["w_s"] * c["w_sp"], c["sid"])
                  for c in r["cand"] if seed_fn(c["cos"]) >= 0]
        scored.sort(key=lambda x: -x[0])
        rank = next((i + 1 for i, (_, sid) in enumerate(scored) if sid in gold), None)
        out.append(rank)
    return out


def show(name, ranks):
    if not ranks:
        print(f"{name:<24} no cand rows")
        return
    print(f"{name:<24} n={len(ranks)} "
          + " ".join(f"R@{k}={sum(1 for x in ranks if x is not None and x <= k) / len(ranks):.3f}"
                     for k in K_LIST))


def main():
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    data = json.load(open("data/longmemeval_s_cleaned.json", encoding="utf-8"))
    qid2gold = {d["question_id"]: set(d["answer_session_ids"]) for d in data}
    for r in rows:
        r["gold"] = qid2gold[r["qid"]]

    for th in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        show(f"0.8-seed th={th:.2f}", replay(rows, lambda c, t=th: 0.8 if c >= t else -1))
        show(f"cos-seed th={th:.2f}", replay(rows, lambda c, t=th: c if c >= t else -1))
    show("cos-seed th=0 无闸", replay(rows, lambda c: c))


if __name__ == "__main__":
    main()
