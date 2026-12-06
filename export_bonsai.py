r"""bonsai_agent 会话导出：~/.bonsai_agent/sessions/**\/*.events.jsonl → corpus/bonsai/*.md
事件流 → User/Assistant 消息流（bash/obs 折进 assistant 轮内，state/tool/condense 弃）
格式对齐 mkpairs_put._MSG_RE（**User**/**Assistant** 消息块）
"""
from __future__ import annotations

import json
from pathlib import Path

SESS = Path.home() / ".bonsai_agent/sessions"
OUT_DIR = Path("corpus/bonsai")
OBS_CAP = 1500  # obs 尾部截断（TAIL/HEAD=512，够用）


def flush(role, buf, msgs):
    if role and (t := "\n\n".join(b for b in buf if b.strip()).strip()):
        msgs.append((role, t))


def export_file(p: Path) -> tuple[str, list[tuple[str, str]]]:
    role, buf, msgs = None, [], []
    for line in p.open():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            break  # 崩溃半写尾巴止读（与 bonsai_agent 重放语义一致）
        k = (e.get("source"), e.get("kind"))
        pl = e.get("payload", {})
        if k == ("user", "user"):
            flush(role, buf, msgs); role, buf = "user", [pl.get("content", "")]
        elif k == ("assistant", "assistant"):
            flush(role, buf, msgs); role, buf = "assistant", [pl.get("content", "")]
        elif k == ("agent", "bash"):
            if role != "assistant":
                flush(role, buf, msgs); role, buf = "assistant", []
            buf.append("```bash\n" + pl.get("cmd", "") + "\n```")
        elif k == ("harness", "obs"):
            if role != "assistant":
                flush(role, buf, msgs); role, buf = "assistant", []
            buf.append("执行结果：\n" + pl.get("content", "")[-OBS_CAP:])
    flush(role, buf, msgs)
    return p.stem, msgs


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_f = n_m = 0
    for p in sorted(SESS.rglob("*.events.jsonl")):
        name, msgs = export_file(p)
        msgs = [(r, c) for r, c in msgs if len(c) > 30]
        if len(msgs) < 2:
            continue
        (OUT_DIR / f"{name}.md").write_text(
            "\n\n".join(f"**{r.capitalize()}**\n{c}" for r, c in msgs),
            encoding="utf-8")
        n_f += 1; n_m += len(msgs)
    print(f"files={n_f} msgs={n_m} -> {OUT_DIR}")


if __name__ == "__main__":
    main()
