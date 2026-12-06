"""ZCode 会话批量导出：~/.zcode/cli/db/db.sqlite（明文）→ corpus/zcode_export/*.md
链路: session → message(sequence) → part(sequence)；对齐 trae_export 惯例（**User**/**Assistant**）
part 渲染: text=正文 / reasoning=think 块 / tool=工具名+input+output / step-*,timeline,file=跳过
跳过 model-only 系统注入消息（metadata.visibility=model-only）
"""
import json
import re
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

DB = Path.home() / ".zcode/cli/db/db.sqlite"
OUT = Path(__file__).parent / "corpus/zcode_export"
SKIP_PARTS = {"step-start", "step-finish", "timeline", "file"}


def render_part(d):
    t = d.get("type")
    if t == "text":
        return d.get("text", "")
    if t == "reasoning":
        txt = d.get("text", "")
        return f"```thinking\n{txt}\n```" if txt else ""
    if t == "tool":
        name = d.get("tool", "?")
        st = d.get("state", {})
        inp = st.get("input", {})
        lines = [f"**[tool:{name}]**"]
        if inp:
            lines.append("```json\n" + json.dumps(inp, ensure_ascii=False, indent=1) + "\n```")
        out = st.get("output")
        if out:
            lines.append("```output\n" + str(out) + "\n```")
        return "\n\n".join(lines)
    return ""


def safe_name(s):
    return re.sub(r'[\\/:*?"<>|\s]+', " ", s).strip()[:60] or "untitled"


def main():
    only_sub = "--sub" in sys.argv  # 只导 subagent_child
    OUT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    n = 0
    for s in con.execute("SELECT * FROM session ORDER BY time_created"):
        is_sub = s["task_type"] == "subagent_child"
        if is_sub != only_sub:
            continue
        dt = datetime.fromtimestamp(s["time_created"] / 1000, tz=UTC).astimezone()
        fname = f"[zcode{'-sub' if is_sub else ''}] {dt:%Y%m%d} {safe_name(s['title'])}.md"
        lines = [f"# {s['title']}", "", (f"> **dir:** {s['directory']} | {dt:%Y-%m-%d %H:%M} ~ "
                 f"{datetime.fromtimestamp(s['time_updated']/1000, tz=UTC).astimezone():%m-%d %H:%M}"), "", "---", ""]
        n_msg = 0
        for m in con.execute(
            "SELECT * FROM message WHERE session_id=? ORDER BY sequence", (s["id"],)
        ):
            md = json.loads(m["data"])
            if md.get("metadata", {}).get("visibility") == "model-only":
                continue
            parts = [render_part(json.loads(p["data"])) for p in con.execute(
                "SELECT data FROM part WHERE message_id=? ORDER BY sequence", (m["id"],)
            )]
            body = "\n\n".join(x for x in parts if x)
            if not body:
                continue
            role = md.get("role", "?")
            model = md.get("modelSelection", {}).get("modelId", "")
            tag = f" ({model})" if role == "assistant" and model else ""
            lines += [f"**{role.capitalize()}**{tag}", "", body, "", "---", ""]
            n_msg += 1
        if n_msg == 0:
            continue
        (OUT / fname).write_text("\n".join(lines), encoding="utf-8")
        n += 1
        print(f"{n_msg:4d} msg  {fname}")
    print(f"\n共 {n} 个会话 → {OUT}")


if __name__ == "__main__":
    main()
