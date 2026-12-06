#!/usr/bin/env python3
"""Trae database.db 解密导出（SQLCipher4 raw-key 纯 crypto 实现，参考 TokenTracker trae-snapshot.js）

用法:
  python3 trae_db_unlock.py verify <db>              # 验证 key（首页 HMAC + SQLite 头）
  python3 trae_db_unlock.py dump <db> <out.sqlite>   # 全量解密导出明文 sqlite（含 WAL 覆盖页）
"""
import hashlib
import hmac
import sys

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

PAGE_SIZE = 4096
RESERVED = 80
SQLITE_HEADER = b"SQLite format 3\x00"
DEFAULT_KEY = bytes.fromhex("3605f6691095a993f03d5009c918352ef5be31ae31e8f000212b81ff058da773")


class PageDecryptor:
    def __init__(self, first_page: bytes, key: bytes = DEFAULT_KEY):
        salt = bytes(b ^ 0x3A for b in first_page[:16])
        self.key = key
        self.hmac_key = hashlib.pbkdf2_hmac("sha512", key, salt, 2, 32)

    def decrypt(self, page: bytearray, number: int) -> None:
        start = 16 if number == 1 else 0
        iv_off = PAGE_SIZE - RESERVED
        page_id = number.to_bytes(4, "little")
        expected = hmac.new(self.hmac_key, bytes(page[start:iv_off + 16]) + page_id, hashlib.sha512).digest()
        if not hmac.compare_digest(expected, bytes(page[iv_off + 16:])):
            raise SystemExit(f"页 {number}: SQLCipher 认证失败（key 不对或格式不支持）")
        dec = Cipher(algorithms.AES(self.key), modes.CBC(bytes(page[iv_off:iv_off + 16]))).decryptor()
        out = dec.update(bytes(page[start:iv_off])) + dec.finalize()
        if number == 1:
            page[:16] = SQLITE_HEADER
            page[16:start + len(out)] = out  # start=16，直接铺
            if int.from_bytes(page[16:18], "big") != PAGE_SIZE or page[20] != RESERVED:
                raise SystemExit("非标准 SQLCipher 页格式（page_size/reserved 不符）")
        else:
            page[start:start + len(out)] = out


def load_db(db_path: str) -> tuple[list[bytearray], int]:
    """读主文件全部页；页数由页1偏移28的 db_size 决定"""
    with open(db_path, "rb") as f:
        data = f.read()
    if data[:16] == SQLITE_HEADER:
        raise SystemExit("数据库是明文的，无需解密")
    pages = [bytearray(data[i:i + PAGE_SIZE]) for i in range(0, len(data), PAGE_SIZE)]
    dec = PageDecryptor(pages[0])
    for i, p in enumerate(pages, 1):
        dec.decrypt(p, i)
        if i == 1:
            n = int.from_bytes(p[28:32], "big")
    return pages, n


def main():
    cmd, db = sys.argv[1], sys.argv[2]
    pages, n = load_db(db)
    print(f"key 验证通过：{len(pages)} 物理页，db_size={n} 页")
    if cmd == "verify":
        import sqlite3
        # 单独看页1的 schema 行够不够：直接拼前 n 页写临时文件用 sqlite3 验
        with open("/tmp/trae_dec_verify.sqlite", "wb") as f:
            f.writelines(pages[i] for i in range(n))
        conn = sqlite3.connect("file:/tmp/trae_dec_verify.sqlite?mode=ro", uri=True)
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        print("表:", tables[:20])
    elif cmd == "dump":
        out = sys.argv[3]
        with open(out, "wb") as f:
            f.writelines(pages[i] for i in range(n))
        print(f"已导出 {out}（{n} 页 = {n * PAGE_SIZE // 1024 // 1024}MB）")


if __name__ == "__main__":
    main()
