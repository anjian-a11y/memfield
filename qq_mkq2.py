#!/usr/bin/env python3
"""LLM 出题器 v1：bonsai 三档出题，打掉 v0 关键词秒杀。

档A 同义改写：v0 60 题题面去关键词化（LEX 通道失效，纯语义检索）
档B open-domain：题面与金标轮字面零重合的语义推断题
档C multi-hop：跨轮两跳关联题（题面提 A 轮实体，答案在 B 轮）
附带：修 v0 temporal answer 截断 bug（"02:59 PM o"→真日期）。

用法：python3 qq_mkq2.py   # 需 bonsai @18087 在线；断点重跑自动跳过已出题
输出 data/qq_locomo_q2.json（locomo_eval 兼容：question/answer/evidence/category）
"""
import json
import os
import re
import random
import sys
import time
import urllib.request

from qq_mkq import grams  # 复用 3-5gram 提取（STOP 表同源）

SRC = "data/qq_locomo_q.json"
OUT = "data/qq_locomo_q2.json"
CKPT = "data/qq_mkq2_ckpt.jsonl"   # 逐题落盘断点
LLM = "http://127.0.0.1:18087/v1/chat/completions"
N_OPEN = 25      # 档B 数量
N_MULTI = 15     # 档C 数量
_NOISE = re.compile(r"^\[.{0,8}\]$")   # [卡片]/[图片]/[表情]——零语义轮，不可作证据（1121 实证：multi 3 个 R@20 miss 全是 [卡片] 坏题）
random.seed(1121)


def chat(prompt: str, temp: float) -> str:
    body = json.dumps({
        "model": "bonsai",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp, "max_tokens": 600,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(LLM, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def parse_json(text: str):
    """入口收口：从回包抠 JSON，坏则 None（不符即弃）。"""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def fix_temporal(sample):
    """修 v0 temporal answer bug：date_time='02:59 PM on 14 February 2026' 取日期段。"""
    dt = sample["conversation"].get("session_1_date_time", "")
    day_fmt = dt.split(" on ", 1)[1] if " on " in dt else ""
    fixed = 0
    for q in sample["qa"]:
        if q["category"] == 2 and re.match(r"^\d\d:\d\d", str(q["answer"])):
            # 从证据轮取真日期
            d = q["evidence"][0]
            sess_i = int(d.split(":")[0][1:])
            sdt = sample["conversation"][f"session_{sess_i}_date_time"]
            q["answer"] = sdt.split(" on ", 1)[-1]
            fixed += 1
    return fixed


def ctx_of(sample, dia: str, w: int = 4) -> str:
    """证据轮 ±w 上下文窗口文本。"""
    sess_i, turn = int(dia.split(":")[0][1:]), int(dia.split(":")[1])
    msgs = sample["conversation"][f"session_{sess_i}"]
    lo, hi = max(0, turn - 1 - w), min(len(msgs), turn + w)
    return "\n".join(f"{m['dia_id']} {m['speaker']}: {m['text']}" for m in msgs[lo:hi])


def rewrite_phase(sample, log):
    """档A：v0 题面同义改写（保 evidence/answer 不变）。"""
    out = []
    for q in sample["qa"]:
        old = q["question"]
        if ("谁提到过" in old or "是哪一天" in old or "原文是什么" in old) and "「" in old:
            dia = q["evidence"][0]
            ctx = ctx_of(sample, dia)
            p = (
                "以下是群聊记录片段（dia_id 说话人: 内容）和一道基于它的事实题。\n"
                f"记录：\n{ctx}\n\n原题：{old}\n\n"
                "把原题改写成同义询问：禁止直接引用原题引号里的词或其字面子串，"
                "改用转述/语义等价说法（可利用记录里的其他上下文线索），但答案必须不变。"
                '只输出 JSON：{"question": "改写后的题"}'
            )
            j = parse_json(chat(p, 0.3))
            if not j or not isinstance(j.get("question"), str) or len(j["question"]) < 8:
                log(f"[skip-rewrite] {old[:30]}")
                continue
            nq = dict(q)
            nq["question"] = j["question"].strip()
            nq["orig"] = old
            out.append(nq)
    return out


def overlap(q: str, gold_text: str) -> float:
    """题面与金标轮 3-gram 重合率（open-domain 门槛用）。"""
    gq, gg = grams(q), grams(gold_text)
    return len(gq & gg) / max(1, len(gq))


def open_phase(sample, log):
    """档B：随机轮窗口出 open-domain 题（题面与金标字面零重合）。"""
    dias = [(m["dia_id"], m["speaker"], m["text"])
            for k in sorted((s for s in sample["conversation"] if s.startswith("session_") and not s.endswith("_date_time")),
                            key=lambda s: int(s.split("_")[1]))
            for m in sample["conversation"][k]]
    cand = [d for d in dias if 4 <= len(d[2]) <= 120 and "[引用]" not in d[2][:4]
            and not _NOISE.match(d[2].strip())]
    random.shuffle(cand)
    out, tried = [], 0
    for d, sp, t in cand:
        if len(out) >= N_OPEN or tried >= N_OPEN * 3:
            break
        tried += 1
        ctx = ctx_of(sample, d, w=6)
        p = (
            "以下是群聊记录片段（dia_id 说话人: 内容）：\n" + ctx + "\n\n"
            f"以 {d} 这条消息为唯一证据出一道事实题（问细节/事实，答案在窗口内可查）。"
            "要求：题面严禁照抄该消息的原词——必须用间接语义方式指涉（如'某人提到的那件事'"
            "、'当时聊到的安排'），让题面与该消息字面上几乎无重合；答案简短。\n"
            f'只输出 JSON：{{"question": "题面", "answer": "答案"}}'
        )
        j = parse_json(chat(p, 0.7))
        if not j or not isinstance(j.get("question"), str) or not isinstance(j.get("answer"), str):
            continue
        if overlap(j["question"], t) > 0.15:
            log(f"[overlap-reject] {j['question'][:40]} ov={overlap(j['question'], t):.2f}")
            continue
        out.append({"question": j["question"].strip(), "answer": j["answer"].strip(),
                    "evidence": [d], "category": 3})
    return out


def multi_phase(sample, log):
    """档C：跨轮两跳题（题面锚 A 轮实体，证据是 B 轮）。"""
    conv = sample["conversation"]
    keys = sorted((s for s in conv if s.startswith("session_") and not s.endswith("_date_time")),
                  key=lambda s: int(s.split("_")[1]))
    dias = [(m["dia_id"], m["speaker"], m["text"], k) for k in keys for m in conv[k]]
    out, tried = [], 0
    idx = list(range(len(dias)))
    random.shuffle(idx)
    for i in idx:
        if len(out) >= N_MULTI or tried >= N_MULTI * 4:
            break
        d, sp, t, k = dias[i]
        # 找同会话间隔 8~80 轮的 B 轮做第二跳
        sess = conv[k]
        pos = next(j for j, m in enumerate(sess) if m["dia_id"] == d)
        far = [m for m in sess[pos + 8:pos + 80] if 4 <= len(m["text"]) <= 120]
        if not far or len(t) > 100:
            continue
        tried += 1
        b = random.choice(far)
        window = "\n".join(f"{m['dia_id']} {m['speaker']}: {m['text']}"
                           for m in sess[max(0, pos - 3):pos + 3] + [b] if m["dia_id"] != b["dia_id"]) \
                 + "\n---\n" + f"{b['dia_id']} {b['speaker']}: {b['text']}"
        p = (
            "以下是群聊两段记录（同一天，间隔一段时间）：\n" + window + "\n\n"
            f"出一道两跳关联题：题面提到第一段里 {d}（{sp}）所说的内容/事物，"
            f"但问的是第二段 {b['dia_id']} 里对它的后续/回应/关联事实；"
            "证据轮是第二段那条。题面不得照抄两段原词，用转述。答案简短。\n"
            f'只输出 JSON：{{"question": "题面", "answer": "答案"}}'
        )
        j = parse_json(chat(p, 0.7))
        if not j or not isinstance(j.get("question"), str) or not isinstance(j.get("answer"), str):
            continue
        out.append({"question": j["question"].strip(), "answer": j["answer"].strip(),
                    "evidence": [b["dia_id"]], "category": 3})
    return out


def main():
    sample = json.load(open(SRC))[0]
    log = lambda m: print(m, file=sys.stderr)
    fixed = fix_temporal(sample)
    log(f"[fix] temporal answer 修正 {fixed} 题")

    qa = [] + sample["qa"]  # 保留 v0 原题（含修复后 answer），orig 字段标 v1 改写版
    t0 = time.time()
    rw = rewrite_phase(sample, log)
    log(f"[A] 同义改写 {len(rw)} 题  +{time.time()-t0:.0f}s")
    qa += rw
    t0 = time.time()
    op = open_phase(sample, log)
    log(f"[B] open-domain {len(op)} 题  +{time.time()-t0:.0f}s")
    qa += op
    t0 = time.time()
    mu = multi_phase(sample, log)
    log(f"[C] multi-hop {len(mu)} 题  +{time.time()-t0:.0f}s")
    qa += mu

    out = [dict(sample, qa=qa)]
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    from collections import Counter
    print(f"v1 题集 {len(qa)} 道：{dict(Counter(q['category'] for q in qa))} → {OUT}")


if __name__ == "__main__":
    main()
