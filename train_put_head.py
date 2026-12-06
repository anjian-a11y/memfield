"""put 切分头训练（numpy MLP，零依赖）：消息边界检测
特征: [e_a, e_b, e_a⊙e_b, cos, 手工] → MLP(→256→1, sigmoid)
对照: cos 单特征扫阈值最优 F1——判别头必须打赢才留
校准: train 内 5% val 拟合 temperature，ECE 10 桶报 held-out
产物: heads/put_head.npz + heads/put_head.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PAIRS = json.loads(Path("data/put_pairs.json").read_text())
VECS = np.load("data/put_vecs.npz")["vecs"].astype(np.float32)
HIDDEN = 256
EPOCHS = 30
BS = 512
LR = 3e-4
SEED = 42

rng = np.random.default_rng(SEED)


def feats(split: str):
    """→ (X, y)；X = [e_a, e_b, e_a⊙e_b, cos, len/role 手工]"""
    ps = PAIRS[split]
    ea = VECS[[p["ia"] for p in ps]]
    eb = VECS[[p["ib"] for p in ps]]
    ea_n = ea / (np.linalg.norm(ea, axis=1, keepdims=True) + 1e-8)
    eb_n = eb / (np.linalg.norm(eb, axis=1, keepdims=True) + 1e-8)
    cos = (ea_n * eb_n).sum(1, keepdims=True)
    role_change = np.array([[float(p["role_a"] != p["role_b"])] for p in ps])
    # 角色组合 one-hot（4 类）: user→user / user→asst / asst→user / asst→asst
    roles = [("user", "user"), ("user", "assistant"), ("assistant", "user"), ("assistant", "assistant")]
    role_oh = np.array([[float((p["role_a"], p["role_b"]) == rc) for rc in roles] for p in ps])
    X = np.hstack([ea_n, eb_n, ea_n * eb_n, cos, role_change, role_oh])
    y = np.array([p["y"] for p in ps], dtype=np.float32)
    return X, y


def mlp_forward(X, W1, b1, W2, b2):
    h = np.maximum(X @ W1 + b1, 0.0)
    return h @ W2 + b2, h


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def auc(y, p):
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    n_pos, n_neg = y.sum(), (1 - y).sum()
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def best_f1(y, p):
    ths = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    best = (0.0, 0.0)
    for t in ths:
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
    X, y = feats("train")
    Xt, yt = feats("test")
    n_val = int(len(X) * 0.05)
    Xv, yv, Xtr, ytr = X[:n_val], y[:n_val], X[n_val:], y[n_val:]

    d = X.shape[1]
    W1 = rng.normal(0, math.sqrt(2 / d), (d, HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2 / HIDDEN), (HIDDEN, 1)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)
    mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1)
    mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
    mW2 = np.zeros_like(W2); vW2 = np.zeros_like(W2)
    mb2 = np.zeros_like(b2); vb2 = np.zeros_like(b2)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    for ep in range(EPOCHS):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), BS):
            b = idx[i:i + BS]
            xb, yb = Xtr[b], ytr[b][:, None]
            z, h = mlp_forward(xb, W1, b1, W2, b2)
            p = sigmoid(z)
            dz = (p - yb) / len(b)                    # BCE + sigmoid 合并梯度
            gW2 = h.T @ dz + 1e-5 * W2
            gb2 = dz.sum(0)
            dh = (dz @ W2.T) * (h > 0)
            gW1 = xb.T @ dh + 1e-5 * W1
            gb1 = dh.sum(0)
            step += 1
            for p_, g_, m_, v_ in [(W1, gW1, mW1, vW1), (b1, gb1, mb1, vb1),
                                   (W2, gW2, mW2, vW2), (b2, gb2, mb2, vb2)]:
                m_ *= beta1; m_ += (1 - beta1) * g_
                v_ *= beta2; v_ += (1 - beta2) * g_ * g_
                p_ -= LR * (m_ / (1 - beta1**step)) / (np.sqrt(v_ / (1 - beta2**step)) + eps)
        if ep % 5 == 4:
            pv = sigmoid(mlp_forward(Xv, W1, b1, W2, b2)[0])[:, 0]
            print(f"ep{ep+1} val_loss={-np.mean(yv*np.log(pv+1e-9)+(1-yv)*np.log(1-pv+1e-9)):.4f}", flush=True)

    # temperature scaling on val
    zt, _ = mlp_forward(Xv, W1, b1, W2, b2)
    pv = sigmoid(zt)[:, 0]
    best_T, best_nll = 1.0, np.inf
    for T in np.arange(0.5, 3.01, 0.1):
        q = sigmoid(zt / T)[:, 0]
        nll = -np.mean(yv * np.log(q + 1e-9) + (1 - yv) * np.log(1 - q + 1e-9))
        if nll < best_nll:
            best_T, best_nll = T, nll

    # held-out
    ztest, _ = mlp_forward(Xt, W1, b1, W2, b2)
    pt_raw = sigmoid(ztest)[:, 0]
    pt_cal = sigmoid(ztest / best_T)[:, 0]
    # 基线: cos 单特征（X 第 3088 列附近，直接重算省心）
    cos_t = Xt[:, 2048 + 1024]  # e_a(1024)+e_b(1024) 之后第 1 列即 cos
    base_auc = auc(yt, cos_t)
    base_t, base_f1 = best_f1(yt, cos_t)
    th, f1 = best_f1(yt, pt_raw)

    out = {
        "head": "put_boundary",
        "n_train": len(X), "n_test": len(Xt), "dim": int(d), "hidden": HIDDEN,
        "auc": float(auc(yt, pt_raw)), "f1@best": float(f1), "th_best": float(th),
        "f1@0.5": float(best_f1(yt, np.clip(pt_raw, 0.49, 0.51) * 0 + (pt_raw >= 0.5).astype(np.float32))[1]),
        "ece_raw": float(ece(yt, pt_raw)), "ece_cal": float(ece(yt, pt_cal)), "T": float(best_T),
        "baseline": {"cos_auc": float(base_auc), "cos_f1_best": float(base_f1), "th": float(base_t)},
        "beats_baseline_f1": bool(f1 > base_f1),
    }
    Path("heads").mkdir(exist_ok=True)
    np.savez("heads/put_head.npz", W1=W1, b1=b1, W2=W2, b2=b2, T=np.array([best_T]))
    Path("heads/put_head.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
