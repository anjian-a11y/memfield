"""JSON cache 档 → SQLite 增量档流式迁移（1109 根修配套，一次性工具）

用法: python3 tools/json2sqlite.py <src.json> <dst.sqlite3> [maxlen]
峰值 RAM ~200MB（64MB 滑窗 raw_decode，7.3GB 档在 30GB 机不爆）。
key 口径与 eval_lme.CachedEmbedder 一致：sha256(text[:maxlen])，value=float64 BLOB。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from array import array

WIN = 64 << 20  # 滑窗 64MB
FLUSH = 10000  # 攒批写


def iter_obj(path: str):
    """流式产出 (key, list[float])；entry 跨窗截断自动回退重解"""
    dec = json.JSONDecoder()
    leftover, loff = "", 0
    first = True
    with open(path, encoding="utf-8") as f:
        while True:
            chunk = f.read(WIN)
            buf = leftover[loff:] + chunk
            idx, n = 0, len(buf)
            if first:
                while idx < n and buf[idx] in " \n\r\t":
                    idx += 1
                if idx >= n:
                    leftover, loff = "", 0
                    if not chunk:
                        return
                    continue
                assert buf[idx] == "{", f"expect dict, got {buf[idx]!r}"
                idx += 1
                first = False
            while True:
                while idx < n and buf[idx] in ", \n\r\t":
                    idx += 1
                if idx < n and buf[idx] == "}":
                    return  # 对象闭合=真 EOF
                if idx >= n:  # 窗口耗尽：refill（EOF 无闭合=截断档，弃）
                    if not chunk:
                        return
                    leftover, loff = buf, idx
                    break
                start = idx
                try:
                    k, end = dec.raw_decode(buf, idx)
                    assert isinstance(k, str)
                    while end < n and buf[end] in ": \n\r\t":
                        end += 1
                    if end >= n:
                        raise json.JSONDecodeError("trunc", buf, end)
                    v, end2 = dec.raw_decode(buf, end)
                except (json.JSONDecodeError, ValueError, AssertionError):
                    if not chunk:  # EOF 仍解不动=档尾损坏，弃尾
                        return
                    leftover, loff = buf, start
                    break
                yield k, v
                idx = end2
            if not chunk:
                return


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    maxlen = int(sys.argv[3]) if len(sys.argv) > 3 else 3800
    con = sqlite3.connect(dst)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS emb(k TEXT PRIMARY KEY, v BLOB) WITHOUT ROWID")
    t0, n, dup = time.time(), 0, 0
    pend = []
    for k, v in iter_obj(src):
        hk = hashlib.sha256(k[:maxlen].encode("utf-8", "surrogatepass")).hexdigest()
        pend.append((hk, array("d", v).tobytes()))
        if len(pend) >= FLUSH:
            cur = con.executemany("INSERT OR IGNORE INTO emb VALUES(?,?)", pend)
            dup += len(pend) - cur.rowcount
            con.commit()
            n += len(pend)
            pend.clear()
            print(f"\r{n} rows {time.time()-t0:.0f}s", end="", flush=True)
    if pend:
        cur = con.executemany("INSERT OR IGNORE INTO emb VALUES(?,?)", pend)
        dup += len(pend) - cur.rowcount
        con.commit()
        n += len(pend)
    print(f"\n[done] {n} rows (dup/ignored {dup}) {time.time()-t0:.0f}s -> {dst}")


if __name__ == "__main__":
    main()
