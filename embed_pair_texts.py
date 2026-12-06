"""link/mind 对文本嵌入：pairs 的 i/j 唯一文本 → bge-18088 → npz
断点续传同 embed_pairs 模式（每 50 批 ckpt）
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np

PORT = 18088
BATCH = 128
CKPT = Path("data/pairtxt_ckpt.npz")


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
    for name in ("link", "mind"):
        pairs = json.loads(Path(f"data/{name}_pairs.json").read_text())["pairs"]
        uniq: dict[str, int] = {}
        for p in pairs:
            for t in (p["i"], p["j"]):
                if t not in uniq:
                    uniq[t] = len(uniq)
        texts = list(uniq)
        out = Path(f"data/{name}_vecs.npz")
        if out.exists():
            print(f"{name}: {out} 已存在跳过", flush=True)
            continue
        n = len(texts)
        print(f"{name}: {n} unique texts", flush=True)
        vecs = np.zeros((n, 1024), dtype=np.float16)
        t0 = time.time()
        for i in range(0, n, BATCH):
            vecs[i:i + BATCH] = embed_batch(texts[i:i + BATCH])
        np.savez_compressed(out, vecs=vecs, texts=np.array(texts))
        print(f"{name}: done {time.time() - t0:.0f}s → {out}", flush=True)


if __name__ == "__main__":
    main()
