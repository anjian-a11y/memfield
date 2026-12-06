"""memfield 常驻记忆服务：Field 持久化 + put/recall 端点（bonsai_agent 两钩子后端）

用法: python3 fieldd.py [port=18095]
端点:
  POST /put    {"who","what","when","where"[,"facts"]} → {"aids":[...]}   ingest 钩子
  POST /recall {"what"[,"who"],"k":20} → {"verbatim":[...],"gist":[...],"ambient":[...]}  prefill 钩子
  POST /mind   {} → 巩固一轮（freshness 收账 + gist 合并 + 重放共激）
  POST /save   {} → 落盘；GET /health
持久化: data/field_live.json（atoms/edges/计数器/衰减钟）+ data/field_live_vecs.npz
        （_EmbedStore 向量 + 引用→行映射）；启动时存在即热加载，put 每 20 次自动落盘
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

# 域适配（1106 实证）：out_head 系 LME 英文长对话训练，中文短句对 p=0.002 全拦
# （cos 0.77 好种子被杀）；fieldd 面向 agent 中文/短文本场景默认规则档（SEED_COS 0.70 硬门），
# MEMFIELD_HEAD=1 显式开英文域头档
import os as _os
_os.environ.setdefault("MEMFIELD_RULE", "1")
if _os.environ.get("MEMFIELD_HEAD") == "1":
    del _os.environ["MEMFIELD_RULE"]

from core import Field
from ops import _EmbedStore, MindOp, OutOp, PutOp, bge_embed

STATE = Path("data/field_live.json")
VECS = Path("data/field_live_vecs.npz")
AUTOSAVE_EVERY = 1  # shortcut: 全量save一步一存, ~26ms@557atoms 无感; 万级 atoms(>500ms/次)时升级 WAL 追加+checkpoint


def save(fld: Field) -> dict:
    atoms = [{"id": a.id, "slots": a.slots, "t_event": a.t_event, "t_intake": a.t_intake,
              "vec": a.vec, "w": a.w, "n_reinforced": a.n_reinforced,
              "superseded_by": a.superseded_by} for a in fld.atoms.values()]
    edges = [{"id": eid, "src": e.src, "dst": e.dst, "etype": e.etype, "w": e.w,
              "analogical": e.analogical} for eid, e in fld.edges.items()]
    state = {"atoms": atoms, "edges": edges, "next_atom": fld._next_atom,
             "next_edge": fld._next_edge, "last_decay": fld._last_decay}
    STATE.parent.mkdir(parents=True, exist_ok=True)  # 首跑无 data/ 时兜底
    STATE.write_text(json.dumps(state, ensure_ascii=False))
    vecs = _EmbedStore._vecs
    np.savez_compressed(VECS, vecs=np.array(vecs, dtype=np.float32),
                        n=len(vecs))
    return {"atoms": len(atoms), "edges": len(edges), "vecs": len(vecs)}


def load(fld: Field) -> bool:
    if not STATE.exists():
        return False
    state = json.loads(STATE.read_text())
    v = np.load(VECS, allow_pickle=False)
    _EmbedStore._vecs = list(v["vecs"])  # 逐行 ndarray（与 put 存态一致，勿 tolist）
    from core import Atom, Edge
    for a in state["atoms"]:
        at = Atom(a["id"], a["slots"], a["t_event"], a["t_intake"], a["vec"], a["w"])
        at.n_reinforced = a["n_reinforced"]
        at.superseded_by = a["superseded_by"]
        fld.atoms[a["id"]] = at
    for e in state["edges"]:
        ed = Edge(e["src"], e["dst"], e["etype"], e["w"], e["analogical"])
        fld.edges[e["id"]] = ed
        fld._adj.setdefault(e["src"], []).append((e["id"], e["dst"]))
    fld._next_atom = state["next_atom"]
    fld._next_edge = state["next_edge"]
    fld._last_decay = state["last_decay"]
    return True


class Handler(BaseHTTPRequestHandler):
    fld = Field()
    put_op = out_op = mind_op = None

    def log_message(self, *a):
        pass

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "atoms": len(self.fld.atoms),
                             "edges": len(self.fld.edges),
                             "vecs": len(_EmbedStore._vecs)})
        else:
            self._json(404, {"err": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/put":
                # 入口收口（1106 实证：字符串 facts 被 ops list() 逐字符拆原子）：str→分号拆 list
                if isinstance(req.get("facts"), str):
                    req["facts"] = [x.strip() for x in req["facts"].replace("\n", ";").split(";")
                                    if x.strip()]
                ev = {"who": req.get("who", ""), "what": req["what"],
                      "when": float(req["when"]) if req.get("when") else time.time(),
                      "where": req.get("where", "")}
                if req.get("facts"):
                    ev["facts"] = req["facts"]
                ids = self.put_op.ingest(ev)
                self.n_puts += 1
                if self.n_puts % AUTOSAVE_EVERY == 0:
                    save(self.fld)
                self._json(200, {"aids": ids})
            elif self.path == "/recall":
                self._json(200, self._recall(req))
            elif self.path == "/mind":
                rep = self.mind_op.consolidate()
                self._json(200, {"migrated": rep["migrated"], "merged": len(rep["merged"]),
                                 "coactive_new": rep["coactive_new"],
                                 "coactive_strengthened": rep["coactive_strengthened"]})
            elif self.path == "/save":
                self.put_op.flush_concepts()   # 攒批词先入图（防存盘丢 pending 词）
                self._json(200, save(self.fld))
            else:
                self._json(404, {"err": "not found"})
        except Exception as e:  # noqa: BLE001 HTTP 服务边界须兜全类错回 500
            self._json(500, {"err": f"{type(e).__name__}: {e}"})

    def _recall(self, req):
        k = int(req.get("k", 20))
        b = self.out_op.recall({"what": req["what"], "who": req.get("who", "")})
        return {"verbatim": b.verbatim[:k], "gist": b.gist[:k],
                "ambient": b.ambient[:k], "n_atoms": len(self.fld.atoms)}


Handler.n_puts = 0

MIND_EVERY = 6 * 3600  # 自动巩固周期：一轮≈一晚睡眠（core 衰落/间隔重复语义），无人值守时 /mind 没人调


def _mind_loop():
    while True:
        time.sleep(MIND_EVERY)
        try:
            rep = Handler.mind_op.consolidate()
            n_saved = save(Handler.fld)
            print(f"[mind] auto 巩固: migrated={rep.get('migrated', 0)} "
                  f"merged={len(rep.get('merged', []))} saved={n_saved}", flush=True)
        except Exception as e:  # noqa: BLE001 巩固线程须兜全类错，不炸主服务
            print(f"[mind] auto 巩固失败: {type(e).__name__}: {e}", flush=True)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18095
    Handler.put_op = PutOp(Handler.fld, embed=bge_embed)
    Handler.out_op = OutOp(Handler.fld, embed=bge_embed)
    Handler.mind_op = MindOp(Handler.fld, embed=bge_embed)
    restored = load(Handler.fld)
    Handler.put_op.rebuild_concept_idx()   # 词→cid 精确重复通道恢复（L1 矩阵同步置 dirty）
    threading.Thread(target=_mind_loop, daemon=True).start()
    print(f"fieldd :{port} atoms={len(Handler.fld.atoms)} "
          f"restored={restored}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
