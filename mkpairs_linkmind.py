"""link 类比头 + mind 合并头训练对生成（弱标注自举版）
link: 正例=同题跨 session 中距带对（同用户故事线远距关联）；负例=跨题中距带对（纯干扰）
mind: 正例=同 session 高 cos 对（该并）；负例=同 session 低 cos + 跨题高 cos（不该并）
特征: cos/len比/who同否/t间隔/两段向量差→特征向量存原始 bge 引用
产物: data/link_pairs.json + data/mind_pairs.json
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import ops as ops_mod
from core import Field
from ops import PutOp, _EmbedStore

N_Q = 500  # 1105 夜：题池拉满（用户给了 22h 预算，蒸馏标签替换弱标注后题量不再是瓶颈）
LINK_LO, LINK_HI = 0.45, 0.80
MERGE_HI = 0.75     # mind 正例线（比规则 MERGE_COS 0.80 略宽，灰带留给头学）
MIND_NEG_HI = 0.62  # 同 session 负例上界（低于此=明显不并）
PER_Q = 100         # 1105 扩题：每题每类采样×4
random.seed(7)


class RawEmbedder:
    def __init__(self):
        self.raws: dict[str, list] = {}

    def __call__(self, text: str) -> int:
        if text not in self.raws:
            ops_mod.bge_embed(text)
            self.raws[text] = _EmbedStore.get(len(_EmbedStore._vecs) - 1)
        return _EmbedStore.put(self.raws[text])


def parse_dt(s):
    s = s.split(" (")[0]
    from datetime import UTC, datetime
    for f in ("%Y/%m/%d %H:%M", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, f).replace(tzinfo=UTC)
        except ValueError:
            continue
    raise ValueError(s)


def cos(a, b):
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb + 1e-8)


def ingest_q(item, emb):
    """题 → Field（turn 粒度）+ (atom_id → session_idx) 映射"""
    fld = Field()
    put = PutOp(fld, embed=emb)
    atom2si = {}
    for si, (sid, dt, ses) in enumerate(zip(item["haystack_session_ids"],
                                            item["haystack_dates"], item["haystack_sessions"])):
        t = parse_dt(dt)
        for turn in ses:
            txt = turn.get("content", "").strip()
            if txt:
                for aid in put.ingest({"who": turn["role"], "what": txt, "when": t, "where": sid}):
                    atom2si[aid] = si
    return fld, atom2si


def atom_meta(fld, aid):
    a = fld.atoms[aid]
    return {"what": a.slots.get("what", ""), "who": a.slots.get("who", ""), "t": a.t_event}


def mk_pair(f1, a1, f2, a2, y, kind):
    m1, m2 = atom_meta(f1, a1), atom_meta(f2, a2)
    return {"i": m1["what"], "j": m2["what"], "y": y, "kind": kind,
            "who_same": int(m1["who"] == m2["who"]),
            "dt_days": round(abs((m1["t"] - m2["t"]).total_seconds()) / 86400, 1)}


def main():
    items = json.loads(Path("data/longmemeval_s_cleaned.json").read_text())
    items = [it for it in items if it["question_type"] not in {"abstention"}][:N_Q]
    emb = RawEmbedder()
    link_p, mind_p = [], []
    fields_cache = []   # (fld, atom2si) 留给跨题负例
    for n, item in enumerate(items, 1):
        try:
            fld, atom2si = ingest_q(item, emb)
        except Exception as e:  # noqa: BLE001
            print(f"[{n}] {item['question_id']}: {e}", flush=True)
            continue
        fields_cache.append((fld, atom2si, emb))
        vecs = {aid: _EmbedStore.get(fld.atoms[aid].vec) for aid in fld.live()
                if fld.atoms[aid].vec is not None}
        aids = list(vecs)
        intra, cross = [], []   # 同题内: session 内对 / 跨 session 对
        if len(aids) > 400:
            aids = random.sample(aids, 400)
        for x, a1 in enumerate(aids):
            for a2 in aids[x + 1:]:
                c = cos(vecs[a1], vecs[a2])
                if LINK_LO <= c <= LINK_HI and atom2si[a1] != atom2si[a2]:
                    cross.append((a1, a2, c))
                if c >= MERGE_HI and atom2si[a1] == atom2si[a2]:
                    intra.append((a1, a2, c))
        # link 正例: 同题跨 session 中距带
        for a1, a2, c in random.sample(cross, min(PER_Q, len(cross))):
            p = mk_pair(fld, a1, fld, a2, 1, "link"); p["cos"] = round(c, 4); link_p.append(p)
        # mind 正例: 同 session 高 cos
        for a1, a2, c in random.sample(intra, min(PER_Q, len(intra))):
            p = mk_pair(fld, a1, fld, a2, 1, "mind"); p["cos"] = round(c, 4); mind_p.append(p)
        if n % 10 == 0:
            print(f"{n}/{len(items)} link={len(link_p)} mind={len(mind_p)}", flush=True)

    # 跨题负例：随机配两题的原子，重算 cos 带内配对
    print("cross-question negatives...", flush=True)
    for _ in range(len(items) * PER_Q):
        (f1, _, _e1), (f2, _, _e2) = random.sample(fields_cache, 2)
        a1 = random.choice(f1.live()); a2 = random.choice(f2.live())
        v1, v2 = f1.atoms[a1].vec, f2.atoms[a2].vec
        if v1 is None or v2 is None:
            continue
        c = cos(_EmbedStore.get(v1), _EmbedStore.get(v2))
        if LINK_LO <= c <= LINK_HI:   # link 负例（中距带但跨题无关）
            p = mk_pair(f1, a1, f2, a2, 0, "link"); p["cos"] = round(c, 4)
            link_p.append(p)
        if c >= MERGE_HI:             # mind 负例（高 cos 但跨题不该并）
            p = mk_pair(f1, a1, f2, a2, 0, "mind"); p["cos"] = round(c, 4)
            mind_p.append(p)

    # mind 同 session 低 cos 负例（补：明显不并的对）
    for fld, atom2si, _ in fields_cache[:20]:
        aids = [a for a in fld.live() if fld.atoms[a].vec is not None]
        random.shuffle(aids)
        got = 0
        for x, a1 in enumerate(aids[:100]):
            for a2 in aids[x + 1:x + 6]:
                if atom2si.get(a1) == atom2si.get(a2):
                    c = cos(_EmbedStore.get(fld.atoms[a1].vec), _EmbedStore.get(fld.atoms[a2].vec))
                    if c < MIND_NEG_HI:
                        p = mk_pair(fld, a1, fld, a2, 0, "mind"); p["cos"] = round(c, 4)
                        mind_p.append(p); got += 1
                        break
            if got >= PER_Q:
                break

    for name, ps in (("link", link_p), ("mind", mind_p)):
        Path(f"data/{name}_pairs.json").write_text(json.dumps(
            {"pairs": ps, "meta": {"n": len(ps), "pos": sum(p["y"] for p in ps)}}))
        print(f"{name}: n={len(ps)} pos={sum(p['y'] for p in ps)}")


if __name__ == "__main__":
    main()
