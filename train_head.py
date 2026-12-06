"""通用判别头训练器（numpy MLP）：out/link/mind 表格特征版
用法: python3 train_head.py data/out_pairs.json out_head [特征列...]
基线: cos 单特征扫阈值最优 F1（判别头打不赢不留）
校准: val 拟合 temperature，ECE 10 桶
产物: heads/<name>.npz + heads/<name>.json
"""
from __future__ import annotations
import os

import json
import math
import sys
from pathlib import Path

import numpy as np

# 1107：正例加权旋钮（治闸级 FN——LME 29/500 gold 被头误杀 p<th，类不平衡产物）
POS_W = float(os.environ.get("POS_W", "1.0"))

HIDDEN = 64
EPOCHS = 60
BS = 256
LR = 3e-3
SEED = 42
rng = np.random.default_rng(SEED)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def auc(y, p):
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    n_pos, n_neg = y.sum(), (1 - y).sum()
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def best_f1(y, p):
    best = (0.0, 0.0)
    for t in np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197))):
        pred = p >= t
        tp, fp, fn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), ((pred == 0) & (y == 1)).sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0
        if f1 > best[1]:
            best = (t, f1)
    return best


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return out


def main():
    src, name = sys.argv[1], sys.argv[2]
    cols = sys.argv[3:] or ["cos", "t_days", "strength", "specificity", "valence", "q_len", "a_len"]
    d = json.loads(Path(src).read_text())
    pairs = d["pairs"]
    rng.shuffle(pairs)
    X = np.array([[float(p[c]) for c in cols] for p in pairs], dtype=np.float32)
    # 长度列 log1p 压缩（q_len/a_len/dt_days 量纲大）
    for ci, c in enumerate(cols):
        if "len" in c or "days" in c:
            X[:, ci] = np.log1p(np.abs(X[:, ci])) * np.sign(X[:, ci])
    mu, std = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / std
    y = np.array([p["y"] for p in pairs], dtype=np.float32)
    cos = np.array([p.get("cos", 0) for p in pairs], dtype=np.float32)
    n_test = int(len(X) * 0.15)
    n_val = int(len(X) * 0.05)
    Xt, cost, yt = X[:n_test], cos[:n_test], y[:n_test]
    Xv, yv = X[n_test:n_test + n_val], y[n_test:n_test + n_val]
    Xtr, ytr = X[n_test + n_val:], y[n_test + n_val:]

    dim = X.shape[1]
    W1 = rng.normal(0, math.sqrt(2 / dim), (dim, HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2 / HIDDEN), (HIDDEN, 1)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)
    params = [(W1, np.zeros_like(W1)), (b1, np.zeros_like(b1)),
              (W2, np.zeros_like(W2)), (b2, np.zeros_like(b2))]
    mts = [[np.zeros_like(p_) for p_, _ in params] for _ in range(2)]  # adam m/v
    beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0

    for _ in range(EPOCHS):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), BS):
            b = idx[i:i + BS]
            xb, yb = Xtr[b], ytr[b][:, None]
            h = np.maximum(xb @ W1 + b1, 0.0)
            pr = sigmoid(h @ W2 + b2)
            dz = (pr - yb) * np.where(yb == 1, POS_W, 1.0) / len(b)
            gs = [xb.T @ ((dz @ W2.T) * (h > 0)) + 1e-5 * W1, ((dz @ W2.T) * (h > 0)).sum(0),
                  h.T @ dz + 1e-5 * W2, dz.sum(0)]
            step += 1
            for (p_, _), g, m_, v_ in zip(params, gs, mts[0], mts[1]):
                m_ *= beta1; m_ += (1 - beta1) * g
                v_ *= beta2; v_ += (1 - beta2) * g * g
                p_ -= LR * (m_ / (1 - beta1**step)) / (np.sqrt(v_ / (1 - beta2**step)) + eps)

    zt = Xt @ W1 + b1
    zt = np.maximum(zt, 0) @ W2 + b2
    pv = (np.maximum(Xv @ W1 + b1, 0) @ W2 + b2)
    best_T, best_nll = 1.0, np.inf
    for T in np.arange(0.5, 3.01, 0.1):
        q = sigmoid(pv / T)[:, 0]
        nll = -np.mean(yv * np.log(q + 1e-9) + (1 - yv) * np.log(1 - q + 1e-9))
        if nll < best_nll:
            best_T, best_nll = T, nll
    p_raw = sigmoid(zt)[:, 0]
    p_cal = sigmoid(zt / best_T)[:, 0]
    th, f1 = best_f1(yt, p_raw)
    bth, bf1 = best_f1(yt, cost)
    out = {"head": name, "src": src, "cols": cols, "n": len(X),
           "auc": float(auc(yt, p_raw)), "f1_best": float(f1), "th": float(th),
           "ece_raw": float(ece(yt, p_raw)), "ece_cal": float(ece(yt, p_cal)), "T": float(best_T),
           "baseline_cos": {"auc": float(auc(yt, cost)), "f1_best": float(bf1), "th": float(bth)},
           "beats_cos": bool(f1 > bf1)}
    Path("heads").mkdir(exist_ok=True)
    np.savez(f"heads/{name}.npz", W1=W1, b1=b1, W2=W2, b2=b2, T=np.array([best_T]),
             cols=np.array(cols), mu=mu, std=std, th=np.array([th]))
    Path(f"heads/{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
