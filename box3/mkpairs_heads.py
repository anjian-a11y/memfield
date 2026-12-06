"""link/merge 双头训练对生成：一轮 ingest 双档提取
link_head: 跨 session 原子对 → P(该连语义边)（episode binding——temporal/multi-session 拉回通道）
  正例=跨 session 同 gold（事实关联），负例=同 cos 带（0.30-0.88）非 gold 采样配平
merge_head: 原子对 → P(该并)（替换 MERGE_COS 0.80 硬门——cos 之外的时间/词面/结构边际）
  正例=同 gold cos 0.70-0.97（0.70-0.80 为判别重叠带），负例=cos 0.55-0.80 非 gold/久远对
特征面与运行时严格同源（9 列：cos/ov/dt_days/who_same/a_len/b_len/deg_a/deg_b/sess_gap_days）
产物: data/link_pairs.json + data/merge_pairs.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core import Field
from eval_lme import CachedEmbedder, parse_dt
from ops import PutOp, _EmbedStore, toks

N_Q = 500
SKIP_TYPES = {"abstention"}
LINK_LO, LINK_HI = 0.30, 0.88   # link 中带（>0.88 近重复留给 merge）
NEG_RATIO = 3                    # 负例配平比
CAP = 400                        # 单题单档对数上限（防爆档）
CHUNK = 4096                     # gemm 行块（界住 cs 阵内存：4096×N float32）
FEAT_CAP = 6000                  # 单块单带进 pair_feats 前候选上限（先采样再算特征，防百万级 toks）


def pair_feats(fld, aid_a, aid_b, cos_v: float) -> dict:
    a, b = fld.atoms[aid_a], fld.atoms[aid_b]
    wa, wb = str(a.slots["what"]), str(b.slots["what"])
    ta, tb = toks(wa), toks(wb)
    return {
        "cos": round(cos_v, 4),
        "ov": round(len(ta & tb) / max(len(ta | tb), 1), 4),
        "dt_days": round(abs(a.t_event - b.t_event) / 86400, 1),
        "who_same": int(a.slots.get("who") == b.slots.get("who")),
        "a_len": len(wa), "b_len": len(wb),
        "deg_a": len(fld._adj.get(aid_a, ())),
        "deg_b": len(fld._adj.get(aid_b, ())),
        "sess_gap_days": round(abs(a.t_event - b.t_event) / 86400, 1),
    }


def eval_q(item: dict, emb: CachedEmbedder, seed: int) -> tuple[list[dict], list[dict]]:
    fld = Field()
    put = PutOp(fld, embed=emb)
    for sid, dt, ses in zip(item["haystack_session_ids"], item["haystack_dates"],
                            item["haystack_sessions"]):
        t = parse_dt(dt)
        for turn in ses:
            txt = (turn.get("content") or "").strip()
            if txt:
                put.ingest({"who": turn["role"], "what": txt,
                            "when": t, "where": sid})
    put.flush_concepts()
    gold = set(item["answer_session_ids"])

    l2 = [(aid, a) for aid, a in fld.atoms.items()
          if a.slots.get("layer") != "L1" and a.vec is not None]
    A = np.stack([_EmbedStore.get(a.vec) for _, a in l2])
    A = (A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    sids = [a.slots.get("where", "") for _, a in l2]
    uniq = {s: k for k, s in enumerate(set(sids))}
    sv = np.array([uniq[s] for s in sids], dtype=np.int32)          # session 序号
    gv = np.isin(sv, [uniq[s] for s in gold if s in uniq])           # 该原子属 gold session
    n = len(l2)
    rng = np.random.default_rng(seed)

    def cand(mask2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ii, jj = np.nonzero(mask2d)
        if len(ii) > FEAT_CAP:   # 先采样再算特征——大题带内百万对只算 6000
            sel = rng.choice(len(ii), FEAT_CAP, replace=False)
            ii, jj = ii[sel], jj[sel]
        return ii, jj

    link_pos, link_neg, m_pos, m_neg = [], [], [], []
    jcol = np.arange(n)
    for i0 in range(0, n, CHUNK):
        i1 = min(i0 + CHUNK, n)
        C = A[i0:i1] @ A.T
        upper = jcol[None, :] > np.arange(i0, i1)[:, None]   # 全局 j>i，对角半阵不重采
        sg = gv[i0:i1, None] & gv[None, :]                   # 双方均属 gold
        cross = sv[i0:i1, None] != sv[None, :]
        ii, jj = cand((C >= LINK_LO) & (C <= LINK_HI) & cross & upper)
        for r, j in zip(ii, jj):
            y = int(gv[r + i0] and gv[j])
            f = pair_feats(fld, l2[r + i0][0], l2[j][0], float(C[r, j])) | {"y": y}
            (link_pos if y else link_neg).append(f)
        ii, jj = cand((C >= 0.70) & (C <= 0.97) & sg & upper)
        for r, j in zip(ii, jj):
            m_pos.append(pair_feats(fld, l2[r + i0][0], l2[j][0], float(C[r, j])) | {"y": 1})
        ii, jj = cand((C >= 0.55) & (C <= 0.80) & ~sg & upper)
        for r, j in zip(ii, jj):
            m_neg.append(pair_feats(fld, l2[r + i0][0], l2[j][0], float(C[r, j])) | {"y": 0})
    # 负例配平采样（link 按 cos 分桶匹配正例分布；merge 简单随机）
    link_neg = _bucket_sample(link_pos, link_neg, NEG_RATIO, rng)[:CAP]
    link_pos = link_pos[:CAP]
    if len(m_neg) > len(m_pos) * NEG_RATIO:
        idx = rng.choice(len(m_neg), len(m_pos) * NEG_RATIO, replace=False)
        m_neg = [m_neg[k] for k in idx]
    m_pos, m_neg = m_pos[:CAP], m_neg[:CAP]
    return link_pos + link_neg, m_pos + m_neg


def _bucket_sample(pos: list[dict], neg: list[dict], ratio: int, rng) -> list[dict]:
    """按 cos 0.05 分桶配平采样：负例分布贴正例（防判别面学在分布差上）"""
    by_b: dict[int, list[int]] = {}
    for k, p in enumerate(neg):
        by_b.setdefault(int(p["cos"] / 0.05), []).append(k)
    out = []
    pb: dict[int, int] = {}
    for p in pos:
        pb[int(p["cos"] / 0.05)] = pb.get(int(p["cos"] / 0.05), 0) + 1
    for b, cnt in pb.items():
        pool = by_b.get(b, [])
        take = min(cnt * ratio, len(pool))
        if take:
            out += [neg[k] for k in rng.choice(pool, take, replace=False)]
    return out


def _dump(lp: list[dict], mp: list[dict], n_done: int) -> None:
    for name, pairs in (("link", lp), ("merge", mp)):
        Path(f"data/{name}_pairs.json").write_text(json.dumps(
            {"pairs": pairs,
             "meta": {"n_q_done": n_done, "n": len(pairs),
                      "pos": sum(p["y"] for p in pairs)}}))


def main():
    items = json.loads(Path("data/longmemeval_s_cleaned.json").read_text())
    items = [it for it in items if it["question_type"] not in SKIP_TYPES][:N_Q]
    emb = CachedEmbedder()   # 句级+词级全命中（136k 已入 cache），零嵌入需求
    lp, mp = [], []
    for n, item in enumerate(items, 1):
        try:
            a, b = eval_q(item, emb, seed=n)
            lp += a
            mp += b
        except Exception as e:  # noqa: BLE001 单题失败不拖全批
            print(f"[{n}] {item['question_id']}: {e}", flush=True)
        if n % 25 == 0:
            print(f"{n}/{len(items)} link={len(lp)} merge={len(mp)}", flush=True)
        if n % 100 == 0:   # 防丢数据：中途落盘
            _dump(lp, mp, n)
    _dump(lp, mp, len(items))
    print(f"link: n={len(lp)} pos={sum(p['y'] for p in lp)}", flush=True)
    print(f"merge: n={len(mp)} pos={sum(p['y'] for p in mp)}", flush=True)


if __name__ == "__main__":
    main()
