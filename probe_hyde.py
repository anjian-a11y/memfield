"""HyDE 探针（零管线改动）：miss 题 query vs 假设答案 与 gold 轮的余弦对比。

miss 清单来自 LOCOMO_JDIAG=1 的 stderr（diag2.err JSON 行）；负例=判官点名轮+同会话邻轮。
指标：cos(query,gold) vs cos(hyde,gold)；池={gold+负例} 下 top1/top3 召回对比。
生成走 4B@18094（CPU 档不撞游戏），嵌入 qemb@18091；结果追加 cache/hyde_probe.tsv。
"""
from __future__ import annotations
import os

import json
import random
import urllib.request

DATA = "data/locomo/locomo10.json"
GEN_URL = "http://127.0.0.1:18094/v1/chat/completions"
EMB_URL = "http://127.0.0.1:18091/embedding"
OUT = os.environ.get("HYDE_PROBE_OUT", "cache/hyde_probe.tsv")
random.seed(7)


def _post(url: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def _emb(text: str) -> list[float]:
    r = _post(EMB_URL, {"content": text})
    if isinstance(r, list):                      # llama-server /embedding: [{index, embedding:[[v...]]}]
        v = r[0]["embedding"]
        return v[0] if v and isinstance(v[0], list) else v
    return r["embedding"]


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (_norm(a) * _norm(b))


def _norm(v) -> float:
    return sum(x * x for x in v) ** 0.5 or 1.0


def gen_hyde(q: str) -> str:
    prompt = (f"Question about a long chat conversation: {q}\n"
              "Write the 1-2 most likely utterances (chat messages, with speaker names) "
              "that would contain the answer. Output the utterance text only.")
    r = _post(GEN_URL, {"messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2, "max_tokens": 110})
    return r["choices"][0]["message"]["content"].strip()


def main():
    dia2txt: dict[str, str] = {}
    for s in json.load(open(DATA, encoding="utf-8")):
        conv = s["conversation"]
        for sn in sorted(k for k in conv if k.startswith("session_") and not k.endswith("_date_time")):
            n = sn.split("_")[1]
            for t in conv[sn]:
                if t.get("dia_id"):
                    dia2txt[f"D{n}:{t['dia_id'].split(':')[1] if ':' in t['dia_id'] else t['dia_id']}"] = t["text"]
    rows = [json.loads(l) for l in open("cache/diag2.err", encoding="utf-8") if l.startswith("{")]
    # gold dia 归一化（同 eval：补零）
    for r in rows:
        r["gold"] = [f"{g.partition(':')[0]}:{int(t)}" for g in r["gold"]
                     for t in [g.partition(':')[2]] if t.isdigit()]  # 复合 gold（"D8:6; D9"）弃后半
    done = set()
    if os.path.exists(OUT):
        done = {l.split("\t")[0] for l in open(OUT, encoding="utf-8")}
    out = open(OUT, "a", encoding="utf-8")
    n = qhit = hhit = 0
    qcos_sum = hcos_sum = ncos_sum = 0.0
    for r in rows:
        gold = next((g for g in r["gold"] if g in dia2txt), None)
        if not gold:
            continue
        key = r["q"]
        if key in done:
            continue
        pool_dias = [p for p in r["picks"] if p != gold and p in dia2txt]
        if len(pool_dias) < 3:  # 负例不足跳过（判官没点够）
            continue
        hyde = gen_hyde(key)
        gv, qv, hv = _emb(dia2txt[gold]), _emb(key), _emb(hyde)
        negs = [_emb(dia2txt[p]) for p in pool_dias[:8]]
        qc, hc = _cos(qv, gv), _cos(hv, gv)
        nc = sum(_cos(x, gv) for x in negs) / len(negs)
        # top1/top3 召回（gold vs 负例 按与 query/hyde 的相似度排）
        qs = sorted([qc] + [_cos(qv, x) for x in negs], reverse=True)
        hs = sorted([hc] + [_cos(hv, x) for x in negs], reverse=True)
        t1q, t3q = qs.index(qc) < 1, qs.index(qc) < 3
        t1h, t3h = hs.index(hc) < 1, hs.index(hc) < 3
        out.write(f"{key}\t{r['cat']}\t{qc:.4f}\t{hc:.4f}\t{nc:.4f}\t{int(t1q)}{int(t3q)}\t{int(t1h)}{int(t3h)}\t{hyde[:120]}\n")
        out.flush()
        n += 1
        qhit += t1q
        hhit += t1h
        qcos_sum += qc
        hcos_sum += hc
        ncos_sum += nc
        print(f"[{n}] {r['cat']:<12} cos q={qc:.3f} hyde={hc:.3f} neg={nc:.3f} top1 {'HIT' if t1h else '-'}", flush=True)
    if n:
        print(f"\n== n={n}  cos(query,gold)={qcos_sum/n:.3f}  cos(hyde,gold)={hcos_sum/n:.3f}  cos(neg,gold)={ncos_sum/n:.3f}"
              f"  top1: q={qhit/n:.2f} hyde={hhit/n:.2f}")
    out.close()


if __name__ == "__main__":
    main()
