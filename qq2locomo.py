#!/usr/bin/env python3
import os
"""qq_mem.db → LoCoMo 同构格式：主群消息按天切 session，dia_id=D<会话>:<轮>。

输出 data/qq_locomo.json（list[样本]，每样本一个 dict：conversation + 本体字段兼容 locomo_eval）。
用法：python3 qq2locomo.py [chat_id]   # 默认 g1074894398 主群
"""
import json
import sqlite3
import sys
import time
from datetime import datetime, UTC

DB = os.path.expanduser("~/lrn/qqbot/qq_mem.db")
OUT = "data/qq_locomo.json"
GAP_SPLIT = 45 * 60   # 同天内静默 >45min 也切会话（群聊潮汐）
MIN_TURNS = 8         # 不足 8 轮的碎片段并入前一会话


def load(chat_id: str):
    db = sqlite3.connect(f"file:{DB}?immutable=1", uri=True)
    rows = db.execute(
        "SELECT user_name, text, ts FROM messages WHERE chat_id=? ORDER BY ts", (chat_id,)
    ).fetchall()
    return [(n, (t or "").strip(), float(ts)) for n, t, ts in rows if (t or "").strip()]


def split_sessions(msgs):
    """按天切 + 静默切；返回 [(date, [(speaker, text, ts), ...]), ...]"""
    sess, cur, last, curday = [], [], None, None
    for n, t, ts in msgs:
        d = datetime.fromtimestamp(ts, tz=UTC)
        day = d.strftime("%Y-%m-%d")
        new = curday != day or (last is not None and ts - last > GAP_SPLIT)
        if new and cur:
            sess.append((curday, cur))
            cur = []
        cur.append((n, t, ts))
        curday, last = day, ts
    if cur:
        sess.append((curday, cur))
    # 碎片段并入前段
    out = []
    for day, s in sess:
        if out and len(s) < MIN_TURNS:
            out[-1][1].extend(s)
        else:
            out.append((day, s))
    return out


def main():
    chat = sys.argv[1] if len(sys.argv) > 1 else "g1074894398"
    msgs = load(chat)
    sess = split_sessions(msgs)
    conv = {}
    for i, (day, s) in enumerate(sess, 1):
        key = f"session_{i}"
        conv[key] = [
            {"dia_id": f"D{i}:{j+1}", "speaker": n, "text": t,
             "timestamp": datetime.fromtimestamp(ts, tz=UTC).strftime("%I:%M %p on %d %B %Y")}
            for j, (n, t, ts) in enumerate(s)
        ]
        # 会话时间取段内首条（LoCoMo 格式），回填 day
        first = datetime.fromtimestamp(s[0][2], tz=UTC)
        conv[key + "_date_time"] = first.strftime("%I:%M %p on %d %B %Y")
    sample = {
        "sample_id": f"qq_{chat}", "conversation": conv,
        "n_sessions": len(sess), "n_turns": len(msgs),
        "n_speakers": len({n for n, _, _ in msgs}),
        "date_range": [time.strftime("%Y-%m-%d", time.gmtime(msgs[0][2])),
                       time.strftime("%Y-%m-%d", time.gmtime(msgs[-1][2]))],
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump([sample], f, ensure_ascii=False, indent=1)
    turns_per = [len(s) for _, s in sess]
    print(f"{chat}: {len(msgs)} 轮 → {len(sess)} 会话（{min(turns_per)}~{max(turns_per)} 轮/会话），"
          f"{sample['n_speakers']} 人，{sample['date_range'][0]}~{sample['date_range'][1]}")


if __name__ == "__main__":
    main()
