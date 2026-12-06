"""put 训练对批量嵌入（bge-m3 GPU 档 18088，llm 编排在管）
段去重 → batch 128 → float16 npz；写回 put_pairs.json 增加向量索引 (ia, ib)
断点续传：每 100 批存 ckpt（vecs+done），挂死重跑从断点继续不丢进度
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np

PAIRS = Path("data/put_pairs.json")
VECS = Path("data/put_vecs.npz")
CKPT = Path("data/put_ckpt.npz")
PORT = 18088   # bge-m3 GPU 档（llm 编排在管）
BATCH = 32   # 劣化实证：服务端单批 task 连环 cancel（128 连发），缩批缩爆炸半径；32 段 @170seg/s 亚秒级不触发内部超时
CKPT_EVERY = 400  # 批（32×400=12800 段/ckpt，同原 128×100 粒度）


def embed_batch(texts: list[str]) -> np.ndarray:
    for k in range(3):
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/embeddings",
                json.dumps({"input": texts, "model": "bge-m3"}).encode(),
                {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            data = sorted(d["data"], key=lambda x: x["index"])
            return np.array([x["embedding"] for x in data], dtype=np.float16)
        except Exception as e:  # noqa: BLE001 网络重试须兜全类错
            print(f"batch fail retry {k + 1}: {e}", flush=True)
            time.sleep(5)
    raise SystemExit("embed 反复失败，检查 bge-18088 服务")


def main():
    d = json.loads(PAIRS.read_text())
    uniq: dict[str, int] = {}
    for split in ("train", "test"):
        for p in d[split]:
            for seg in p["a"]:
                if seg not in uniq:
                    uniq[seg] = len(uniq)
    texts = list(uniq)
    n = len(texts)
    print(f"unique segments: {n}", flush=True)
    vecs = np.zeros((n, 1024), dtype=np.float16)
    start = 0
    if CKPT.exists():
        c = np.load(CKPT)
        k = int(c["done"])
        if c["vecs"].shape[1] == 1024 and k <= n:
            vecs[:k] = c["vecs"][:k]
            start = k
            print(f"resume from {start}/{n}", flush=True)
    t0 = time.time()
    done, nb = start, 0
    for nb, i in enumerate(range(start, n, BATCH), 1):
        vecs[i:i + BATCH] = embed_batch(texts[i:i + BATCH])
        done = min(i + BATCH, n)
        if nb % CKPT_EVERY == 0:
            np.savez(CKPT, vecs=vecs[:done], done=done)   # 无压缩：zlib 压 float16 熵极高，压不动还 5min+/次
            print(f"{done}/{n} ({done / n:.0%}) {time.time() - t0:.0f}s ckpt", flush=True)
    np.savez(VECS, vecs=vecs)
    for split in ("train", "test"):
        for p in d[split]:
            p["ia"], p["ib"] = uniq[p["a"][0]], uniq[p["a"][1]]
            del p["a"]
    PAIRS.write_text(json.dumps(d))
    print(f"done {time.time() - t0:.0f}s → {VECS}", flush=True)


if __name__ == "__main__":
    main()
