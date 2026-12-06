"""1110 诊断：抽单题里指定 session 的轮次原文（流式，不整 load）。

用法：python3 peek_sess.py <qid> <sid> [sid2 ...]
"""
from __future__ import annotations

import json
import sys

from peek_gold import find_item


def main() -> None:
    item = find_item(sys.argv[1])
    want = set(sys.argv[2:])
    for sid, dt, turns in zip(item["haystack_session_ids"], item["haystack_dates"],
                              item["haystack_sessions"]):
        if sid not in want:
            continue
        print(f"=== {sid}  {dt}  turns={len(turns)}")
        for t in turns:
            txt = (t.get("content") or "").replace("\n", " ")
            print(f"  [{t['role']}] {txt[:400]}")


if __name__ == "__main__":
    main()
