"""流式抽取 M 档单题（2.7GB 不整load）：python3 peek_q.py <qid> [n_chars]
按 '"question_id"' 定位后 json.JSONDecoder().raw_decode 解出该对象。"""
from __future__ import annotations

import json
import sys

PATH = "data/longmemeval_m.json"


def main() -> None:
    qid = sys.argv[1]
    with open(PATH, encoding="utf-8") as f:
        buf = ""
        chunk = 1 << 24
        pos = 0
        while True:
            s = f.read(chunk)
            if not s:
                break
            buf += s
            i = buf.find(qid)
            if i >= 0:
                # 回退到对象起点 {，再 raw_decode
                j = buf.rfind("{", 0, i)
                try:
                    obj, _ = json.JSONDecoder().raw_decode(buf[j:])
                except json.JSONDecodeError:
                    buf = buf[j:]     # 可能跨块，继续读
                    pos += len(buf)
                    continue
                print(json.dumps(obj, ensure_ascii=False)[:int(sys.argv[2]) if len(sys.argv) > 2 else 200000])
                return
            if i < 0:
                buf = buf[-1024:]  # qid 可能被块边界切开
    print("not found", file=sys.stderr)


if __name__ == "__main__":
    main()
