"""换芯 probe（1108 夜班）：Qwen3-Embedding-0.6B vs bge-m3 冻结编码对照。

同出对口径（query↔turn 原子，y=turn 属 gold session）cos-only AUC：
bge 向量走 LME 缓存零嵌入，qwen3-emb 真嵌（query 侧官方 instruction 模板）。
用法: python3 swap_probe.py [n_questions=50]
"""
from __future__ import annotations
import os

import json
import sys
import time as _time
import urllib.request

import numpy as np

from eval_lme import CACHE_PATH, MAXLEN, SKIP_TYPES, q_texts

QEMB_URL = "http://127.0.0.1:18091/v1/embeddings"
QMODEL = os.path.expanduser("~/bigdata2/models/Qwen3-Embedding-0.6B-Q8_0.gguf")
INSTR = "" if os.environ.get("SWAP_BARE") else (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query: ")


def qemb(texts: list[str], instr: bool = False, batch: int = 256) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        chunk = [(INSTR + t)[:MAXLEN] if instr else t[:MAXLEN] for t in texts[i:i + batch]]
        req = urllib.request.Request(
            QEMB_URL, json.dumps({"input": chunk, "model": QMODEL}).encode(),
            {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
        out.extend(e["embedding"] for e in sorted(d["data"], key=lambda e: e["index"]))
    return out


def auc(y: np.ndarray, s: np.ndarray) -> float:
    o = np.argsort(s)
    r = np.empty(len(s), dtype=np.float64)
    r[o] = np.arange(1, len(s) + 1)   # 并列罕见（float cos），简化无并列校正
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    n_q = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    with open("data/longmemeval_s_cleaned.json", encoding="utf-8") as f:
        data = [it for it in json.load(f) if it["question_type"] not in SKIP_TYPES][:n_q]
    with open(CACHE_PATH, encoding="utf-8") as f:
        cache: dict[str, list[float]] = json.load(f)

    qs, docs, ys = [], [], []
    for it in data:
        gold = set(it["answer_session_ids"])
        for sid, turns in zip(it["haystack_session_ids"], it["haystack_sessions"]):
            for t in turns:
                txt = (t.get("content") or "").strip()
                if txt:
                    qs.append(it["question"])
                    docs.append(txt)
                    ys.append(1 if sid in gold else 0)
    print(f"{n_q} 题 → {len(docs)} 对", flush=True)

    t0 = _time.time()
    qv = qemb([qs[0]], instr=True)  # 接口冒烟 + 维度
    assert qv and qv[0], "qemb 接口异常"
    uniq_q = list(dict.fromkeys(qs))
    qmat = {q: v for q, v in zip(uniq_q, qemb(uniq_q, instr=True))}
    uniq_d = list(dict.fromkeys(docs))
    dmat = {d: v for d, v in zip(uniq_d, qemb(uniq_d))}
    print(f"qwen3-emb 嵌入 {len(uniq_q)} query + {len(uniq_d)} doc，{_time.time()-t0:.0f}s", flush=True)

    Q = np.array([qmat[q] for q in qs], dtype=np.float32)
    D = np.array([dmat[d] for d in docs], dtype=np.float32)
    Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
    Dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
    cos_q = (Qn * Dn).sum(1)

    Bq = np.array([cache[q[:MAXLEN]] for q in qs], dtype=np.float32)
    Bd = np.array([cache[d[:MAXLEN]] for d in docs], dtype=np.float32)
    Bq /= np.linalg.norm(Bq, axis=1, keepdims=True) + 1e-9
    Bd /= np.linalg.norm(Bd, axis=1, keepdims=True) + 1e-9
    cos_b = (Bq * Bd).sum(1)

    y = np.array(ys)
    print(f"bge-m3       cos AUC = {auc(y, cos_b):.4f}")
    print(f"qwen3-emb.6B cos AUC = {auc(y, cos_q):.4f}")
    print(f"qwen cos 分布: gold {np.quantile(cos_q[y==1], [.1,.5,.9]).round(3)} "
          f"noise {np.quantile(cos_q[y==0], [.1,.5,.9]).round(3)}")
    print(f"bge   cos 分布: gold {np.quantile(cos_b[y==1], [.1,.5,.9]).round(3)} "
          f"noise {np.quantile(cos_b[y==0], [.1,.5,.9]).round(3)}")


if __name__ == "__main__":
    main()
