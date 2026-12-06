r"""put 头域移位冒烟：corpus/bonsai（真实 bonsai_agent 生产分布）当考卷
只生成对（不进训练集）→ 嵌入 → put_head 推理 → AUC/F1 vs cos 基线
回答：LME(英)+corpus(混) 训出的头，在中文 agent 生产分布上还灵不灵
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from embed_pairs import embed_batch
from mkpairs_put import _MSG_RE, _mk_neg, _mk_pair
from train_put_head import auc, best_f1, mlp_forward, sigmoid


def gen():
    pairs = []
    for f in sorted(Path("corpus/bonsai").glob("*.md")):
        msgs = [(m[0].lower(), m[1].strip()) for m in _MSG_RE.findall(f.read_text())]
        msgs = [(r, c) for r, c in msgs if len(c) > 30]
        for (ra, ca), (rb, cb) in itertools.pairwise(msgs):
            pairs.append({"a": _mk_pair(ca, cb), "y": 1, "role_a": ra, "role_b": rb})
            pairs.extend({"a": neg, "y": 0, "role_a": ra, "role_b": ra} for neg in _mk_neg(ca, k=1))
    return pairs


def featurize(pairs, vecs, uniq):
    ea = vecs[[uniq[p["a"][0]] for p in pairs]].astype(np.float32)
    eb = vecs[[uniq[p["a"][1]] for p in pairs]].astype(np.float32)
    ea_n = ea / (np.linalg.norm(ea, axis=1, keepdims=True) + 1e-8)
    eb_n = eb / (np.linalg.norm(eb, axis=1, keepdims=True) + 1e-8)
    cos = (ea_n * eb_n).sum(1, keepdims=True)
    role_change = np.array([[float(p["role_a"] != p["role_b"])] for p in pairs])
    roles = [("user", "user"), ("user", "assistant"), ("assistant", "user"), ("assistant", "assistant")]
    role_oh = np.array([[float((p["role_a"], p["role_b"]) == rc) for rc in roles] for p in pairs])
    X = np.hstack([ea_n, eb_n, ea_n * eb_n, cos, role_change, role_oh])
    y = np.array([p["y"] for p in pairs], dtype=np.float32)
    return X, y


def main():
    pairs = gen()
    uniq: dict[str, int] = {}
    for p in pairs:
        for seg in p["a"]:
            uniq.setdefault(seg, len(uniq))
    texts = list(uniq)
    vecs = np.vstack([embed_batch(texts[i:i + 128]) for i in range(0, len(texts), 128)])
    X, y = featurize(pairs, vecs, uniq)
    h = np.load("heads/put_head.npz")
    p_raw = sigmoid(mlp_forward(X, h["W1"], h["b1"], h["W2"], h["b2"])[0])[:, 0]
    p_cal = sigmoid(mlp_forward(X, h["W1"], h["b1"], h["W2"], h["b2"])[0] / float(h["T"][0]))[:, 0]
    cos_x = X[:, 2048 + 1024]
    _, f1 = best_f1(y, p_raw)
    bt, bf1 = best_f1(y, cos_x)
    out = {"n": len(pairs), "pos%": float(y.mean()),
           "head_auc": float(auc(y, p_raw)), "head_f1@best": float(f1),
           "head_f1@0.5": float(((p_raw >= 0.5) & (y == 1)).sum() * 2 /
                                 (((p_raw >= 0.5) & (y == 1)).sum() * 2 +
                                  ((p_raw >= 0.5) & (y == 0)).sum() +
                                  ((p_raw < 0.5) & (y == 1)).sum())),
           "cal_mean_pos": float(p_cal[y == 1].mean()), "cal_mean_neg": float(p_cal[y == 0].mean()),
           "cos_auc": float(auc(y, cos_x)), "cos_f1@best": float(bf1), "cos_th": float(bt)}
    print(json.dumps(out, indent=1))
    Path("heads/put_smoke_domain.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
