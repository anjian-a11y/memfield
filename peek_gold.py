"""1110 诊断：抽单题 gold 会话的日期/轮数 + 时间窗覆盖情况（流式，不整 load）。

用法：python3 peek_gold.py <qid> [窗口前后天数]
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

PATH = "data/longmemeval_m.json"


def find_item(qid: str) -> dict:
    with open(PATH, encoding="utf-8") as f:
        buf = ""
        chunk = 1 << 24
        while True:
            s = f.read(chunk)
            if not s:
                break
            buf += s
            i = buf.find(qid)
            if i >= 0:
                j = buf.rfind("{", 0, i)
                try:
                    obj, _ = json.JSONDecoder().raw_decode(buf[j:])
                except json.JSONDecodeError:
                    buf = buf[j:]
                    continue
                return obj
            buf = buf[-1024:]
    raise SystemExit("not found")


def pdt(s: str) -> float:
    return datetime.strptime(s, "%Y/%m/%d (%a) %H:%M").timestamp()


def main() -> None:
    item = find_item(sys.argv[1])
    now = pdt(item["question_date"])
    print("Q:", item["question"])
    print("qdate:", item["question_date"], " A:", item.get("answer"))
    gold = set(item["answer_session_ids"])
    print("gold:", item["answer_session_ids"])
    days = []
    for sid, dt in zip(item["haystack_session_ids"], item["haystack_dates"]):
        if sid in gold:
            d = (now - pdt(dt)) / 86400
            days.append(d)
            print(f"  GOLD {sid}  date={dt}  ({d:.1f} 天前)")
    if not days:
        print("  [gold 会话不在 haystack！]")
    print("haystack 会话数:", len(item["haystack_session_ids"]))
    import collections
    c = collections.Counter(dt.split(" ")[0] for dt in item["haystack_dates"])
    print("同日会话数 top:", c.most_common(6))


if __name__ == "__main__":
    main()
