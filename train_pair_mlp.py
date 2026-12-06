"""文本对判别头（冻结 bge + numpy）：link/mind 内容版
用法: python3 train_pair_mlp.py data/link_pairs.json data/link_vecs.npz link_text_head [HIDDEN] [标量列...]
特征: [e_i, e_j, e_i⊙e_b, cos, 标量列(log1p)]；HIDDEN=0 → 单层逻辑回归
小样本(≤3k)双打：MLP 与 logreg 都报，held-out 赢者留（json 里 hidden 记录）
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

EPOCHS = 80
BS = 64
LR = 1e-3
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


def train(Xtr, ytr, Xv, hidden):
    d = Xtr.shape[1]
    if hidden:
        W1 = rng.normal(0, math.sqrt(2 / d), (d, hidden)).astype(np.float32)
        b1 = np.zeros(hidden, dtype=np.float32)
        W2 = rng.normal(0, math.sqrt(2 / hidden), (hidden, 1)).astype(np.float32)
        b2 = np.zeros(1, dtype=np.float32)
        params = [(W1, 1e-4), (b1, 0.0), (W2, 1e-4), (b2, 0.0)]
        fwd = lambda X: (np.maximum(X @ W1 + b1, 0) @ W2 + b2,)
    else:
        W2 = rng.normal(0, math.sqrt(2 / d), (d, 1)).astype(np.float32)
        b2 = np.zeros(1, dtype=np.float32)
        params = [(W2, 1e-4), (b2, 0.0)]
        fwd = lambda X: (X @ W2 + b2,)
    mts = [[np.zeros_like(p_) for p_, _ in params] for _ in range(2)]
    beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
    for _ in range(EPOCHS):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), BS):
            b = idx[i:i + BS]
            xb, yb = Xtr[b], ytr[b][:, None]
            if hidden:
                h = np.maximum(xb @ W1 + b1, 0)
                z = h @ W2 + b2
                pr = sigmoid(z)
                dz = (pr - yb) / len(b)
                gs = [xb.T @ ((dz @ W2.T) * (h > 0)) + 1e-4 * W1, ((dz @ W2.T) * (h > 0)).sum(0),
                      h.T @ dz + 1e-4 * W2, dz.sum(0)]
            else:
                z = xb @ W2 + b2
                pr = sigmoid(z)
                dz = (pr - yb) / len(b)
                gs = [xb.T @ dz + 1e-4 * W2, dz.sum(0)]
            step += 1
            for (p_, _), g, m_, v_ in zip(params, gs, mts[0], mts[1]):
                m_ *= beta1; m_ += (1 - beta1) * g
                v_ *= beta2; v_ += (1 - beta2) * g * g
                p_ -= LR * (m_ / (1 - beta1**step)) / (np.sqrt(v_ / (1 - beta2**step)) + eps)
    return fwd, params


def main():
    src, vecf, name = sys.argv[1], sys.argv[2], sys.argv[3]
    hidden = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    cols = sys.argv[5:] or ["who_same", "dt_days"]
    d = json.loads(Path(src).read_text())
    v = np.load(vecf, allow_pickle=False)
    vecs, tidx = v["vecs"].astype(np.float32), {t: i for i, t in enumerate(v["texts"].tolist())}
    pairs = d["pairs"]
    rng.shuffle(pairs)
    ei = vecs[[tidx[p["i"]] for p in pairs]]
    ej = vecs[[tidx[p["j"]] for p in pairs]]
    ei_n = ei / (np.linalg.norm(ei, axis=1, keepdims=True) + 1e-8)
    ej_n = ej / (np.linalg.norm(ej, axis=1, keepdims=True) + 1e-8)
    cos = (ei_n * ej_n).sum(1, keepdims=True)
    extra = np.array([[float(p[c]) for c in cols] for p in pairs], dtype=np.float32)
    for ci, c in enumerate(cols):
        if "days" in c or "len" in c:
            extra[:, ci] = np.log1p(np.abs(extra[:, ci])) * np.sign(extra[:, ci])
    extra = (extra - extra.mean(0)) / (extra.std(0) + 1e-6)
    X = np.hstack([ei_n, ej_n, ei_n * ej_n, cos, extra])
    y = np.array([p["yy"] if "yy" in p else p["y"] for p in pairs], dtype=np.float32)
    n_test = int(len(X) * 0.15)
    n_val = int(len(X) * 0.05)
    Xt, cost, yt = X[:n_test], cos[:n_test, 0], y[:n_test]
    Xv, yv = X[n_test:n_test + n_val], y[n_test:n_test + n_val]
    Xtr, ytr = X[n_test + n_val:], y[n_test + n_val:]

    results = {}
    for h in {0, hidden} if hidden else {0}:
        fwd, params = train(Xtr, ytr, Xv, h)
        zt = fwd(Xt)[0]
        pv = fwd(Xv)[0]
        bT, bnll = 1.0, np.inf
        for T in np.arange(0.5, 3.01, 0.1):
            q = sigmoid(pv / T)[:, 0]
            nll = -np.mean(yv * np.log(q + 1e-9) + (1 - yv) * np.log(1 - q + 1e-9))
            if nll < bnll:
                bT, bnll = T, nll
        p_raw = sigmoid(zt)[:, 0]
        th, f1 = best_f1(yt, p_raw)
        results[h] = {"auc": float(auc(yt, p_raw)), "f1_best": float(f1), "th": float(th),
                      "ece_cal": float(ece(yt, sigmoid(zt / bT)[:, 0])), "T": float(bT), "params": params}
    bth, bf1 = best_f1(yt, cost)
    winner = max(results, key=lambda h: results[h]["f1_best"])
    r = results[winner]
    out = {"head": name, "src": src, "hidden": winner, "cols": cols, "n": len(X),
           "auc": r["auc"], "f1_best": r["f1_best"], "th": r["th"], "T": r["T"], "ece_cal": r["ece_cal"],
           "all_variants": {str(h): {k: v2 for k, v2 in results[h].items() if k != "params"} for h in results},
           "baseline_cos": {"auc": float(auc(yt, cost)), "f1_best": float(bf1), "th": float(bth)},
           "beats_cos": bool(r["f1_best"] > bf1)}
    Path("heads").mkdir(exist_ok=True)
    ps = r["params"]
    if winner:
        np.savez(f"heads/{name}.npz", W1=ps[0][0], b1=ps[1][0], W2=ps[2][0], b2=ps[3][0], T=np.array([r["T"]]))
    else:
        np.savez(f"heads/{name}.npz", W2=ps[0][0], b2=ps[1][0], T=np.array([r["T"]]))
    Path(f"heads/{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
