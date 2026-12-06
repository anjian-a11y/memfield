"""out 重排头训练对生成：(query, atom) → P(relevant)
复用 eval_lme 管线；放宽 SEED_COS 0.45 + beam 放大收全量候选，防门限截断丢负例
标签: atom.where ∈ answer_session_ids → 1（session 级，与评测口径一致）
1107 v3: 换 CachedEmbedder 复用 embed_cache_lme（免全量重嵌）+ 排序特征增强 4 列
  q_overlap（query↔atom 词面 jaccard，实体名判别）/ who_user / pos_sess（session 内归一位置）/ sess_len
产物: data/out_pairs_v3.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from core import Field
from ops import PutOp, _EmbedStore, toks
from eval_lme import CachedEmbedder, parse_dt, q_texts

N_Q = 500  # 1105 夜：题池拉满（500 非弃答题全用）
SKIP_TYPES = {"abstention"}


def eval_q(item, emb):
    fld = Field()
    put = PutOp(fld, embed=emb)
    sid2atoms, atom2sid = {}, {}
    qdt = parse_dt(item["question_date"])
    for sid, dt, ses in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]):
        t = parse_dt(dt)
        ids = []
        for turn in ses:
            txt = turn.get("content", "").strip()
            if txt:
                ids += put.ingest({"who": turn["role"], "what": txt, "when": t, "where": sid})
        sid2atoms[sid] = ids
        for i in ids:
            atom2sid[i] = sid
    gold = set(item["answer_session_ids"])
    emb.prefetch(q_texts(item))        # 全量预嵌（eval_lme cache 已填，全命中零 IO）
    q_raw = emb.cache[emb._k(item["question"])]
    qtok = toks(item["question"])
    # session 分组特征：组内位置（aid 序）+ 组大小——图内信息，recall 侧同口径可得
    sess_rank = {}
    for sid, aids in sid2atoms.items():
        for k, aid in enumerate(aids):
            sess_rank[aid] = (k / max(len(aids) - 1, 1), len(aids))
    import math
    pairs = []
    for aid in fld.live():
        atom = fld.atoms[aid]
        if atom.vec is None:
            continue
        va = _EmbedStore.get(atom.vec)
        na, nq = math.sqrt(sum(x * x for x in va)), math.sqrt(sum(x * x for x in q_raw))
        cos = sum(a * b for a, b in zip(va, q_raw)) / (na * nq + 1e-8)
        cos = float(cos)   # numpy float32 → float（round 不转型，json.dumps 炸）
        if cos < 0.30:   # 宽过滤防爆炸（训练头需要难负例，阈值放低）
            continue
        dt_days = (qdt - atom.t_event) / 86400
        what = atom.slots.get("what", "")
        atok = toks(what)
        ov = qtok | atok
        pos, sl = sess_rank.get(aid, (0.5, 1))
        pairs.append({
            "cos": round(cos, 4), "t_days": round(dt_days, 1),
            "strength": round(atom.w.get("strength", 1.0), 3),
            "specificity": atom.w.get("specificity", 1.0),
            "valence": atom.w.get("valence", 0.5),
            "q_len": len(item["question"]),
            "a_len": len(what),
            "q_overlap": round(len(qtok & atok) / len(ov), 4) if ov else 0.0,
            "who_user": int(atom.slots.get("who") == "user"),
            "pos_sess": round(pos, 3),
            "sess_len": sl,
            "y": int(atom2sid.get(aid, "") in gold),
        })
    return pairs


def main():
    items = json.loads(Path("data/longmemeval_s_cleaned.json").read_text())
    items = [it for it in items if it["question_type"] not in SKIP_TYPES][:N_Q]
    emb = CachedEmbedder()
    all_pairs = []
    for n, item in enumerate(items, 1):
        try:
            all_pairs += eval_q(item, emb)
        except Exception as e:  # noqa: BLE001 单题失败不拖全批
            print(f"[{n}] {item['question_id']}: {e}", flush=True)
        if n % 25 == 0:
            print(f"{n}/{len(items)} pairs={len(all_pairs)}", flush=True)
    n_pos = sum(p["y"] for p in all_pairs)
    Path("data/out_pairs_v3.json").write_text(json.dumps(
        {"pairs": all_pairs, "meta": {"n_q": len(items), "n": len(all_pairs), "pos": n_pos}}))
    print(f"done pairs={len(all_pairs)} pos={n_pos}")


if __name__ == "__main__":
    main()
