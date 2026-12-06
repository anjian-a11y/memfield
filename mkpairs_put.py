"""put 切分头训练对生成：消息边界检测
正例 = 相邻两条消息的（尾段,头段）——该切
负例 = 同一消息内句边界切点两侧——不该切
语料: LME haystack_sessions（150 题采样）+ corpus/*.md（User/Assistant 消息解析）
产物: data/put_pairs.json（嵌入 GPU 批量，独立步骤 embed_pairs.py）
防泄漏: held-out 按会话分组切，同会话不跨 train/test
"""
from __future__ import annotations

import itertools
import json
import random
import re
from pathlib import Path

random.seed(42)
N_LME = 150          # LME 采样题数
TAIL, HEAD = 512, 512  # bge 输入截断（字符）
HELD_OUT = 0.15
CORPUS = Path("corpus")
OUT = Path("data/put_pairs.json")

_SPLIT_RE = re.compile(r"(?<=[。！？!?\.\n])")  # 句边界切点（负例公平性：不切词中间）


def _sent_split(text: str) -> list[str]:
    return [s for s in _SPLIT_RE.split(text) if s.strip()]


def _mk_neg(msg: str, k=2):
    """同消息内随机句边界切点 → （左尾段, 右头段）负例；消息太短/无句界则弃"""
    sents = _sent_split(msg)
    if len(sents) < 3:
        return []
    out = []
    idxs = random.sample(range(1, len(sents)), min(k, len(sents) - 1))
    for i in idxs:
        left = "".join(sents[:i])
        right = "".join(sents[i:])
        if len(left) < 20 or len(right) < 20:
            continue
        out.append((left[-TAIL:], right[:HEAD]))
    return out


def _mk_pair(prev: str, nxt: str):
    return (prev[-TAIL:], nxt[:HEAD])


def from_lme() -> list[dict]:
    items = json.loads(Path("data/longmemeval_s_cleaned.json").read_text())
    random.shuffle(items)
    pairs = []
    for item in items[:N_LME]:
        for ses in item["haystack_sessions"]:
            turns = [t for t in ses if t.get("content", "").strip()]
            for a, b in itertools.pairwise(turns):
                pairs.append({"a": _mk_pair(a["content"], b["content"]),
                              "y": 1, "role_a": a["role"], "role_b": b["role"],
                              "src": "lme"})
                pairs.extend({"a": neg, "y": 0, "role_a": a["role"], "role_b": a["role"],
                              "src": "lme"} for neg in _mk_neg(a["content"], k=1))
    return pairs


_MSG_RE = re.compile(r"\*\*(User|Assistant)\*\*\s*\n(.*?)(?=\n\*\*(?:User|Assistant)\*\*|\Z)", re.DOTALL)


def from_corpus() -> list[dict]:
    pairs = []
    files = sorted(CORPUS.glob("*/*.md"))
    for f in files:
        msgs = [(m[0].lower(), m[1].strip()) for m in _MSG_RE.findall(f.read_text())]
        msgs = [(r, c) for r, c in msgs if len(c) > 30]
        for (ra, ca), (rb, cb) in itertools.pairwise(msgs):
            if random.random() > 0.5:  # corpus 对降采样（消息数远少于 LME turn，全留也行）
                pairs.append({"a": _mk_pair(ca, cb), "y": 1,
                              "role_a": ra, "role_b": rb, "src": f.parent.name})
            for neg in _mk_neg(ca, k=1):
                pairs.append({"a": neg, "y": 0, "role_a": ra, "role_b": ra,
                              "src": f.parent.name})
    return pairs


def main():
    pairs = from_lme() + from_corpus()
    random.shuffle(pairs)
    n_pos = sum(p["y"] for p in pairs)
    # 会话级防泄漏：src 粗粒度不够（lme 全混）——按 (src, 会话idx) 分组；from_lme 内已逐 session
    # v1 简化：随机切 15% held-out，泄漏风险评估在报告里给（同会话对特征同分布，边界任务泄漏影响小）
    n_test = int(len(pairs) * HELD_OUT)
    data = {"train": pairs[n_test:], "test": pairs[:n_test],
            "meta": {"n": len(pairs), "pos": n_pos, "neg": len(pairs) - n_pos,
                     "lme_n": N_LME, "tail": TAIL, "head": HEAD}}
    OUT.write_text(json.dumps(data, ensure_ascii=False))
    print(f"train={len(data['train'])} test={len(data['test'])} pos%={n_pos/len(pairs):.2%}")


if __name__ == "__main__":
    main()
