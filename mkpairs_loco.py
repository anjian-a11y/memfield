"""LoCoMo 问题→轮次检索对生成（LoRA 微调训练数据）。

原料 data/locomo_cand.jsonl（locomo_eval.py LOCOMO_DUMP=1 落盘的 cand 明细，103M）：
  每题 q/gold_dia/cands[{dia, who, w, sc, sid}]——cands 池即天然 hard negative 矿。
正例 = (q, "who: 轮文本") 每 gold dia 一条（gold 不在池内的题跳过）。
负例 = 同题池内非 gold 高分轮（hard）+ 跨题同 cat 采样；gold ±1 邻轮剔除（标注偏移保护，
  1111 实证证据标注存在 ±1 轮偏移，邻轮常是真答案）。
折协议：fold = sample_id % 5，fold 0 为 held-out 测试折（绝不能进训练）。
产物 data/loco_pairs.json {train, test, meta}。
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

N_HARD = 8    # 同题池内高分 hard negatives
N_RAND = 4    # 跨题同 cat 随机负例
TEST_FOLD = 0
random.seed(7)


def dia_key(d: str) -> tuple:
    p_, _, j_ = d.rpartition(":")
    return p_, int(j_) if j_.isdigit() else -1


def main():
    rows = [json.loads(l) for l in Path("data/locomo_cand.jsonl").read_text().splitlines()]
    by_cat: dict[str, list[tuple[str, str]]] = defaultdict(list)   # cat → [(qid, text)]
    pairs: list[dict] = []
    n_no_gold = 0
    for r in rows:
        sid = int(r["qid"].split("-")[1])
        fold = sid % 5
        golds = set(r["gold_dia"])
        gold_keys = {dia_key(g) for g in golds}
        pool = [c for c in r["cands"] if c["dia"]]
        pos_c = [c for c in pool if c["dia"] in golds]
        if not pos_c:
            n_no_gold += 1
            continue
        # 邻轮保护：dia 与任一 gold ±1 的非 gold 轮不进负例
        neg_c = [c for c in pool if c["dia"] not in golds and c["sc"] is not None
                 and not any(c["dia"] != g and dia_key(c["dia"])[0] == gk[0]
                             and abs(dia_key(c["dia"])[1] - gk[1]) <= 1
                             for gk in gold_keys for g in golds)]
        neg_c.sort(key=lambda c: -c["sc"])
        hard = neg_c[:N_HARD]
        for c in pos_c + hard:
            by_cat[r["cat"]].append((r["qid"], f'{c["who"]}: {c["w"]}'))
        for c in pos_c:
            negs = [f'{h["who"]}: {h["w"]}' for h in hard]
            pairs.append({"q": r["q"], "pos": f'{c["who"]}: {c["w"]}',
                          "neg": negs, "qid": r["qid"], "cat": r["cat"], "fold": fold})
    # 跨题随机负例
    for p in pairs:
        pool = [t for qid, t in by_cat[p["cat"]] if not qid.startswith(p["qid"][:8])]
        p["neg"] += [t for t in random.sample(pool, min(N_RAND, len(pool)))]
    tr = [p for p in pairs if p["fold"] != TEST_FOLD]
    te = [p for p in pairs if p["fold"] == TEST_FOLD]
    meta = {"n": len(pairs), "train": len(tr), "test": len(te), "no_gold_in_pool": n_no_gold,
            "cats": {c: sum(1 for p in pairs if p["cat"] == c) for c in by_cat}}
    Path("data/loco_pairs.json").write_text(json.dumps(
        {"train": tr, "test": te, "meta": meta}, ensure_ascii=False))
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
