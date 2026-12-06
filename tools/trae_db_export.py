#!/usr/bin/env python3
"""明文 trae sqlite → 每会话一个 md（与 traelog 导出格式对齐）

用法: python3 trae_db_export.py <decrypted.sqlite> <outdir> [source_tag]
"""
import json
import os
import sqlite3
import sys
from datetime import datetime

db_path, outdir, tag = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "linux_db")
os.makedirs(outdir, exist_ok=True)
c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def text_of(raw: str) -> str:
    """content JSON 数组 → 纯文本（text 块拼接，非 text 块取 type 标记）"""
    try:
        arr = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return str(raw)
    if isinstance(arr, str):
        return arr
    parts = []
    for b in arr:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text" and b.get("text_content"):
            parts.append(b["text_content"])
        elif b.get("type") and b.get("type") not in ("text",):
            # 工具/卡片块：保留类型标记，内容序列化截断
            s = json.dumps({k: v for k, v in b.items() if k not in ("text_content",)}, ensure_ascii=False)
            parts.append(f"`[{b['type']}] {s[:200]}`")
    return "\n".join(parts)


rows = c.execute("""
    SELECT s.session_id, s.session_title, s.created_at, m.message_role, m.message_index, g.content
    FROM chat_message m
    JOIN chat_message_general g ON g.message_id = m.message_id
    JOIN chat_session s ON s.session_id = m.session_id
    WHERE m.deleted_at = 0 AND m.message_role IN ('user','assistant')
    ORDER BY s.session_id, m.message_index
""").fetchall()

sessions: dict[str, dict] = {}
for sid, title, created, role, _idx, content in rows:
    s = sessions.setdefault(sid, {"title": title or "", "created": created, "msgs": []})
    s["msgs"].append((role, text_of(content)))

n_files = 0
for sid, s in sessions.items():
    if not s["msgs"]:
        continue
    dt = datetime.fromtimestamp(s["created"]).strftime("%Y%m%d")
    title = (s["title"] or sid)[:60].replace("/", "_")
    out = os.path.join(outdir, f"[{tag}] {dt} {title}.md")
    with open(out, "w") as f:
        f.write(f"# {s['title'] or sid}\n\n> **source:** trae-db/{tag} session={sid}\n\n---\n\n")
        for role, content in s["msgs"]:
            if not content.strip():
                continue
            f.write(f"**{'User' if role == 'user' else 'Assistant'}**\n\n{content}\n\n---\n\n")
    n_files += 1

total_turns = sum(len(s["msgs"]) for s in sessions.values())
print(f"{n_files} 会话 / {total_turns} 消息 → {outdir}")
