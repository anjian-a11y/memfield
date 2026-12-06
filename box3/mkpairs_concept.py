"""concept_head 训练对生成：(query, 概念词) → P(relevant)
L1 概念盒撒种头（box3 三层盒）。标签：词来自 gold session → 1（session 级同评测口径）。
特征与 OutOp L1 撒种严格同面：cos/t_days/strength/specificity/q_len/a_len/q_overlap/deg
（q_overlap 词面精确命中=主信号——词↔句 cos 各向同性无区分度 1107 实证；deg=泛度 O(1) 邻接长）
候选：宽过滤 cos≥0.45（同撒种）+ 强制收录 q_overlap>0 词（难例对）。
嵌入：词级新向量走 CachedEmbedder prefetch（句级 2.9G cache 全命中，词级增量嵌入一次）。
产物: data/concept_pairs.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core import Field
from eval_lme import CachedEmbedder, parse_dt
from ops import PutOp, _cjk_bits, _EmbedStore, toks

N_Q = 500
SKIP_TYPES = {"abstention"}


def eval_q(item: dict, emb: CachedEmbedder) -> list[dict]:
    fld = Field()
    put = PutOp(fld, embed=emb)
    qdt = parse_dt(item["question_date"])
    texts = []
    for sid, dt, ses in zip(item["haystack_session_ids"], item["haystack_dates"],
                            item["haystack_sessions"]):
        t = parse_dt(dt)
        for turn in ses:
            txt = turn.get("content", "").strip()
            if txt:
                texts.append((sid, txt))
                put.ingest({"who": turn["role"], "what": txt, "when": t, "where": sid})
    put.flush_concepts()   # 题尾批归并收尾（攒批词全部入图再出对）
    gold = set(item["answer_session_ids"])
    # 词→母 session 集（gold 判定：词至少出现在一个 gold session）
    w2sids: dict[str, set[str]] = {}
    for aid, a in fld.atoms.items():
        if a.slots.get("layer") != "L1":
            continue
        w2sids.setdefault(str(a.slots["what"]), set()).add(a.slots.get("where", ""))

    emb.prefetch([item["question"]])
    q = item["question"]
    qv = _EmbedStore.get(emb(q))
    qtok = toks(q)
    pairs = []
    for aid, a in fld.atoms.items():
        if a.slots.get("layer") != "L1" or a.vec is None:
            continue
        word = str(a.slots["what"])
        v = _EmbedStore.get(a.vec)
        cos = float(np.dot(v, qv)
                    / (np.linalg.norm(v) * np.linalg.norm(qv) + 1e-8))
        ov = len(qtok & {word.lower()}) / max(len(qtok | {word.lower()}), 1)
        if cos < 0.45 and ov == 0.0:   # 宽过滤同撒种；q_overlap>0 难例强制收
            continue
        pairs.append({
            "cos": round(cos, 4), "t_days": round((qdt - a.t_event) / 86400, 1),
            "strength": round(a.w.get("strength", 1.0), 3),
            "specificity": a.w.get("specificity", 1.0),
            "q_len": len(q), "a_len": len(word),
            "q_overlap": round(ov, 4),
            "deg": len(fld._adj.get(aid, ())),
            "y": int(bool(w2sids.get(word, set()) & gold)),
        })
    return pairs


def main():
    items = json.loads(Path("data/longmemeval_s_cleaned.json").read_text())
    items = [it for it in items if it["question_type"] not in SKIP_TYPES][:N_Q]
    # 词级预嵌：全语料词集一次批量（ingest 阶段全命中零 IO）
    vocab: set[str] = set()
    for it in items:
        for ses in it["haystack_sessions"]:
            for turn in ses:
                txt = (turn.get("content") or "").strip()
                if txt:
                    vocab |= toks(txt) | _cjk_bits(txt)
        vocab |= toks(it["question"])
    emb = CachedEmbedder()
    print(f"vocab={len(vocab)} prefetch…", flush=True)
    emb.prefetch(list(vocab))
    if emb._dirty:
        emb.dump()   # 全命中零 miss 跳过：7G 全量序列化 3-5min，盘满曾炸此处（1107）

    all_pairs: list[dict] = []
    for n, item in enumerate(items, 1):
        try:
            all_pairs += eval_q(item, emb)
        except Exception as e:  # noqa: BLE001 单题失败不拖全批
            print(f"[{n}] {item['question_id']}: {e}", flush=True)
        if n % 50 == 0:
            print(f"{n}/{len(items)} pairs={len(all_pairs)}", flush=True)
    n_pos = sum(p["y"] for p in all_pairs)
    Path("data/concept_pairs.json").write_text(json.dumps(
        {"pairs": all_pairs, "meta": {"n_q": len(items), "n": len(all_pairs), "pos": n_pos}}))
    print(f"done pairs={len(all_pairs)} pos={n_pos}")


if __name__ == "__main__":
    main()
