"""ssp 子集对拍器：single-session-preference 30 题，复用 eval_lme 件（暖缓存零嵌入）
用法: python3 eval_ssp.py [qtype]"""
import json
import sys
import time as _time

from eval_lme import K_LIST, CachedEmbedder, eval_q

QT = sys.argv[1] if len(sys.argv) > 1 else "single-session-preference"
data = [d for d in json.load(open("data/longmemeval_s_cleaned.json", encoding="utf-8"))
        if d["question_type"] == QT]
emb = CachedEmbedder()
rows = []
for d in data:
    t0 = _time.time()
    r = eval_q(d, emb)
    rows.append(r)
    print(f"{r['qid'][:8]} rank={str(r['hit_rank']):>4} atoms={r['n_atoms']} "
          f"({ _time.time() - t0:.1f}s)", flush=True)


def recall_at(rs, k):
    return sum(1 for r in rs if r["hit_rank"] is not None and r["hit_rank"] <= k) / len(rs)


print(f"\n=== {QT} n={len(rows)} ===")
print(" ".join(f"R@{k}={recall_at(rows, k):.3f}" for k in K_LIST))
with open(f"data/ssp_{QT}_rows.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
