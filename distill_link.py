"""link 头蒸馏重标注：bonsai 读两段文本判"是否同一话题/故事线"，替换被污染的弱标注
背景: 弱标注 y=同题跨session 实测标签污染过半（LME haystack 30+ session 大杂烩，同题≠相关，AUC .542 的真死因）
用法: 先 llm start bonsai（bge 自动降 CPU），再 python3 distill_link.py
产物: data/link_distill.json {idx: [y_weak, y_llm]}；train_link_head.py 用 y_llm 重训
"""
from __future__ import annotations

import json
import random
import re
import time
import urllib.request
from pathlib import Path

PAIRS = json.loads(Path("data/link_pairs.json").read_text())["pairs"]
OUT = Path("data/link_distill.json")
BATCH = 10          # 对/批：一批 10 对打包喂，prefill 摊薄往返开销
URL = "http://127.0.0.1:18087/v1/chat/completions"
MAXLEN = 300        # 单段截断：turn 粒度文本大多 <200 tok，超长的是总结类，300 字符保主题可判
CAP = 24000         # 分层抽样上限：94k 全蒸按吞吐 8h 装不下，抽 2.4 万保 y×cos 分布

PROMPT = """判断每对对话片段 A/B 是否属于同一话题/故事线/相关事项（同一宠物、同一项目、同一人、同一正在进行的事）。
背景性闲聊、都提到"建议/推荐"等泛化相似不算相关；要有实质内容关联才算。

{}

只输出 {} 个数字（1=相关 0=无关），逗号分隔，按顺序，不要其他文字。例：1,0,1,1,0,0,1,0,1,1"""


def ask_bonsai(pairs, tries=3):
    body = "\n\n".join(
        f"对{k+1}\nA: {p['i'][:MAXLEN]}\nB: {p['j'][:MAXLEN]}" for k, p in enumerate(pairs)
    )
    req = urllib.request.Request(URL, data=json.dumps({
        "messages": [{"role": "user", "content": PROMPT.format(body, len(pairs))}],
        "temperature": 0.0, "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode(), headers={"Content-Type": "application/json"})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                txt = json.loads(r.read())["choices"][0]["message"]["content"]
            nums = re.findall(r"[01]", txt)
            if len(nums) >= len(pairs):
                return [int(x) for x in nums[:len(pairs)]]
        except Exception as e:  # noqa: BLE001
            print(f"  retry {t+1}: {e}", flush=True)
            time.sleep(5)
    return None


def sample_todo():
    """y×cos 双维分层抽样 CAP 条，保弱标签分布的前提下压缩蒸馏量"""
    if len(PAIRS) <= CAP:
        return list(range(len(PAIRS)))
    buckets: dict[tuple, list[int]] = {}
    for k, p in enumerate(PAIRS):
        buckets.setdefault((p["y"], int(p["cos"] * 10) // 2 * 0.2), []).append(k)
    rng = random.Random(7)
    out = []
    quota = CAP / len(PAIRS)
    for _, idxs in buckets.items():
        take = max(1, int(quota * len(idxs)))
        out.extend(idxs if len(idxs) <= take else rng.sample(idxs, take))
    return sorted(out)


def main():
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [k for k in sample_todo() if str(k) not in done]
    print(f"{len(PAIRS)} pairs, {len(done)} distilled, {len(todo)} todo", flush=True)
    agree = sum(1 for k, v in done.items() if v[1] == PAIRS[int(k)]["y"])
    if done:
        print(f"weak/llm 一致率: {agree/len(done):.1%}（越低=弱标注污染越重）", flush=True)
    t0 = time.time()
    for bi in range(0, len(todo), BATCH):
        idxs = todo[bi:bi + BATCH]
        labels = ask_bonsai([PAIRS[k] for k in idxs])
        if labels is None:
            print(f"  batch at {idxs[0]} FAILED, skip", flush=True)
            continue
        for k, lab in zip(idxs, labels):
            done[str(k)] = [PAIRS[k]["y"], lab]
        if (bi // BATCH) % 20 == 0:
            OUT.write_text(json.dumps(done))
            n = sum(v[1] for v in done.values())
            print(f"{len(done)}/{len(PAIRS)} llm_pos={n} {time.time()-t0:.0f}s", flush=True)
    OUT.write_text(json.dumps(done))
    n = sum(v[1] for v in done.values())
    agree = sum(1 for k, v in done.items() if v[1] == PAIRS[int(k)]["y"])
    print(f"DONE {len(done)} pairs, llm_pos={n} ({n/len(done):.1%}), weak一致率={agree/len(done):.1%}", flush=True)


if __name__ == "__main__":
    main()
