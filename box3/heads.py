r"""判别头加载器：heads/<name>.npz → score(feats) → 校准概率
训练口径复刻：len/days 列 log1p·sign 压缩 → mu/std 标准化 → MLP → sigmoid(z/T)
npz 缺失或旧档缺 mu/std/th → None（ops 回落规则版）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HEADS_DIR = Path(__file__).parent / "heads"


class Head:
    def __init__(self, name: str):
        h = np.load(HEADS_DIR / f"{name}.npz")
        self.name = name
        self.cols = [str(c) for c in h["cols"]]
        self.W1, self.b1, self.W2, self.b2 = h["W1"], h["b1"], h["W2"], h["b2"]
        self.mu, self.std = h["mu"], h["std"]
        self.T, self.th = float(h["T"][0]), float(h["th"][0])

    def score(self, feats: dict) -> float:
        x = np.array([[float(feats[c]) for c in self.cols]], dtype=np.float32)
        for ci, c in enumerate(self.cols):
            if "len" in c or "days" in c:
                x[:, ci] = np.log1p(np.abs(x[:, ci])) * np.sign(x[:, ci])
        x = (x - self.mu) / self.std
        z = (np.maximum(x @ self.W1 + self.b1, 0.0) @ self.W2 + self.b2)[0, 0]
        return 1.0 / (1.0 + np.exp(-z / self.T))

    def score_batch(self, rows: list[dict]) -> np.ndarray:
        """批量打分（score 的向量化版）：bind_links 候选批量过闸"""
        x = np.array([[float(r[c]) for c in self.cols] for r in rows], dtype=np.float32)
        for ci, c in enumerate(self.cols):
            if "len" in c or "days" in c:
                x[:, ci] = np.log1p(np.abs(x[:, ci])) * np.sign(x[:, ci])
        x = (x - self.mu) / self.std
        z = np.maximum(x @ self.W1 + self.b1, 0.0) @ self.W2 + self.b2
        return 1.0 / (1.0 + np.exp(-np.clip(z[:, 0] / self.T, -60.0, 60.0)))


def load(name: str) -> Head | None:
    """加载判别头；不存在/旧档缺统计量 → None（调用方回落规则）"""
    if not (HEADS_DIR / f"{name}.npz").exists():
        return None
    try:
        return Head(name)
    except KeyError:
        return None
