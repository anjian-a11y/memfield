#!/usr/bin/env python3
"""规则出题器 v0（纯 CPU，无 LLM）：从 qq_locomo 语料挖独特词出 3 类题。

cat4 single-hop「谁说的」/ cat2 temporal「哪天说的」/ cat4 数字事实「说的是什么」。
题面必含关键词（规则版无改写能力，LEX 通道会秒——v0 目标是打通管线+基线，难度版等 LLM 出题）。
输出直接挂进样本 dict['qa']，locomo_eval 兼容。用法：python3 qq_mkq.py
"""
import json
import re
from collections import Counter, defaultdict

SRC = "data/qq_locomo.json"
OUT = "data/qq_locomo_q.json"
STOP = set("的了是在我你他她它们呢吧啊哦哈就都也很和与跟这个那什么怎么没有不有啊呀嘛啦呗"
           "么吧吗么的时候会来去说到要对还会上下中大小自己感觉真的不是一个人说为因为所以"
           "然后可能应该可以现在今天明天昨天这那也又再着过被把没日年月号点分秒里外前后".split()) \
      | {"[引用]", "表情", "图片", "视频", "回复"}
_MINQ = 3      # 题面关键词最短 3 字（滤掉语气词窗口）
_QMAX = 12     # 每类上限


def grams(text: str) -> set[str]:
    t = re.sub(r"\[.*?\]|\s", "", text)
    out = set()
    for n in (3, 4, 5):
        for i in range(len(t) - n + 1):
            g = t[i:i + n]
            if not any(ch in STOP for ch in g) and not g.isdigit():
                out.add(g)
    return out


def main():
    sample = json.load(open(SRC))[0]
    conv = sample["conversation"]
    keys = sorted((k for k in conv if k.startswith("session_") and not k.endswith("_date_time")),
                  key=lambda s: int(s.split("_")[1]))
    dias = [(m["dia_id"], m["speaker"], m["text"], k, conv[k + "_date_time"][:10])
            for k in keys for m in conv[k]]
    # 词频与倒排
    freq, inv = Counter(), defaultdict(list)
    for i, (d, sp, t, k, day) in enumerate(dias):
        for g in grams(t):
            freq[g] += 1
            inv[g].append(i)
    uniq = {g: ix for g, ix in inv.items() if freq[g] == 1 and len(g) >= _MINQ}
    # 独特词取最长覆盖（3-5gram 同源去重：被更长 uniq 包含的短词丢弃）
    uniq = {g: ix for g, ix in uniq.items() if not any(g != h and g in h for h in uniq)}

    qs, used_idx = [], set()
    def pick(pool, offset=0):
        for i in pool:
            if dias[i][0] not in used_idx:
                used_idx.add(dias[i][0])
                return i
        return None

    # cat4 谁说的：独特词轮
    c4 = sorted(uniq.items(), key=lambda kv: -len(kv[0]))
    for g, ix in c4:
        if len([q for q in qs if q["category"] == 4]) >= _QMAX * 2:
            break
        i = pick(ix)
        if i is None:
            continue
        d, sp, t, k, day = dias[i]
        if len(t) > 200 or "[引用]" in t[:4]:
            continue
        qs.append({"question": f"群里是谁提到过「{g}」？",
                   "answer": sp, "evidence": [d], "category": 4})
        qs.append({"question": f"「{g}」是哪一天在群里聊起来的？",
                   "answer": day, "evidence": [d], "category": 2})
    # cat4 数字事实：含数字的独特轮
    for g, ix in sorted(uniq.items(), key=lambda kv: -len(kv[0])):
        if len([q for q in qs if q["category"] == 4 and "说的" in q["question"]]) >= _QMAX:
            break
        i = pick(ix)
        if i is None:
            continue
        d, sp, t, k, day = dias[i]
        if not re.search(r"\d", t) or len(t) > 150:
            continue
        qs.append({"question": f"{sp} 说的带数字那句关于「{g}」的话原文是什么？",
                   "answer": t, "evidence": [d], "category": 4})
    sample["qa"] = qs
    json.dump([sample], open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    from collections import Counter as C
    print(f"出题 {len(qs)} 道：{dict(C(q['category'] for q in qs))}")
    for q in qs[:6]:
        print(" ", q["question"], "→", q["evidence"])


if __name__ == "__main__":
    main()
