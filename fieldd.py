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

import hashlib
import json
import re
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

# ---- 判官通道（1121 接入，locomo_eval 评测线同源管线，甜点参数 W=4/N=2 迁移）----
# 头部点名：verbatim+gist 合并池交 bonsai 点名，点名条目温度叠加 JUDGE_W*DECAY^n
# XCTX 复判：点名锚同 where 邻域 ±XR 组 chrono 表再判（QQ 实证：答案轮常在锚后数轮出现）
JUDGE_ON = _os.environ.get("FIELD_JUDGE", "1") == "1"
JUDGE_URL = _os.environ.get("FIELD_JUDGE_URL", "http://127.0.0.1:18087/v1/chat/completions")
JUDGE_K = int(_os.environ.get("FIELD_JUDGE_K", "2"))
JUDGE_W = float(_os.environ.get("FIELD_JUDGE_W", "4.0"))
JUDGE_DECAY = float(_os.environ.get("FIELD_JUDGE_DECAY", "0.8"))
JUDGE_CAND = int(_os.environ.get("FIELD_JUDGE_CAND", "40"))
JUDGE_X = _os.environ.get("FIELD_JUDGE_X", "1") == "1"
JUDGE_XR = int(_os.environ.get("FIELD_JUDGE_XR", "16"))
JUDGE_XP = int(_os.environ.get("FIELD_JUDGE_XP", "1"))
JUDGE_XN = int(_os.environ.get("FIELD_JUDGE_XN", "2"))
JUDGE_TMO = float(_os.environ.get("FIELD_JUDGE_TMO", "8"))
JUDGE_CACHE_TSV = Path(_os.environ.get("FIELD_JUDGE_CACHE", "data/judge_cache.tsv"))

_JSYS = ("你在做长对话记忆检索裁决。给定一个问题与若干候选记忆条目，选出真正包含回答问题所需信息的条目。"
         "判断依据是语义与事实，不是字面重合：答案可能需要在某条记忆里推断，也可能藏在答复里。只输出 JSON，不要解释。")
_JCACHE: dict[str, list[int]] = {}
if JUDGE_CACHE_TSV.exists():
    for _ln in JUDGE_CACHE_TSV.read_text(encoding="utf-8").splitlines():
        _k, _, _v = _ln.partition("\t")
        if _k:
            try:
                _JCACHE[_k] = json.loads(_v)
            except ValueError:
                pass


def _jpick(q: str, cands: list[tuple[int, str, str]], ask_n: int | None = None) -> list[int]:
    """判官点名（返回 1-based 序号）。cands=[(aid, who, what)]；key=问题+aid 序列，重复 recall 零调用。"""
    ask_n = ask_n or JUDGE_K
    key = hashlib.sha1((f"K{ask_n}|" + q + "\x00" + ",".join(str(a) for a, _, _ in cands)).encode()).hexdigest()[:20]  # K| 前缀：ask_n 改提示词必须分流缓存键（locomo_eval A| 同类盲区第三次收口）
    if key in _JCACHE:
        return _JCACHE[key]
    lines = [f"{i}. {w}: {t[:120]}" for i, (_, w, t) in enumerate(cands, 1)]
    ask = '\n\n输出格式：{"turns": [序号1, 序号2]}（最多 ' + str(ask_n) + " 个，按相关度从高到低；不确定也必须给）"
    prompt = "问题：\n" + q + "\n\n候选条目：\n" + "\n".join(lines) + ask
    body = json.dumps({"messages": [{"role": "system", "content": _JSYS}, {"role": "user", "content": prompt}],
                       "max_tokens": 120, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(JUDGE_URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=JUDGE_TMO) as r:
            txt = json.loads(r.read())["choices"][0]["message"]["content"]
        m = re.search(r"\{[^{}]*\}", txt, re.DOTALL)
        ids = (json.loads(m.group(0)).get("turns", []) if m else []) or \
            [int(x) for x in re.findall(r"\d+", txt)[:3]]
        out, seen = [], set()
        for x in ids:
            if isinstance(x, int) and 1 <= x <= len(cands) and x not in seen:
                seen.add(x)
                out.append(x)
    except (OSError, ValueError):
        return []  # 判官不在线/超时：跳过（不落缓存，下次重试）
    _JCACHE[key] = out
    with open(JUDGE_CACHE_TSV, "a", encoding="utf-8") as f:
        f.write(f"{key}\t{json.dumps(out)}\n")
    return out


def save(fld: Field) -> dict:
    # 空档熔断（1121 实证：分区手术中断链起服 restored=False，6h 后 mind 空档覆写
    # 掉 2976 atoms）——内存零 atoms 而磁盘档有货=断崖，拒写保档
    if not fld.atoms and STATE.exists():
        try:
            if json.loads(STATE.read_text()).get("atoms"):
                print(f"[save] 熔断：内存 0 atoms 拒覆写磁盘档 {STATE}", flush=True)
                return {"atoms": 0, "edges": 0, "vecs": len(_EmbedStore._vecs), "fuse": True}
        except (OSError, ValueError):
            pass  # 磁盘档读不动：不拦（让新档顶上，坏档留着无从比）
    atoms = [{"id": a.id, "slots": a.slots, "t_event": a.t_event, "t_intake": a.t_intake,
              "vec": a.vec, "w": a.w, "n_reinforced": a.n_reinforced,
              "superseded_by": a.superseded_by} for a in fld.atoms.values()]
    edges = [{"id": eid, "src": e.src, "dst": e.dst, "etype": e.etype, "w": e.w,
              "analogical": e.analogical} for eid, e in fld.edges.items()]
    state = {"atoms": atoms, "edges": edges, "next_atom": fld._next_atom,
             "next_edge": fld._next_edge, "last_decay": fld._last_decay,
             "traits": fld.traits, "last_trait_decay": fld._last_trait_decay}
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
    fld._last_decay = state["last_decay"] or time.time()  # 新档/迁移档钟未起算→从现在收账；epoch-0 一次性收 56 年衰减账实证（1108 迁移档 strength 1.0→0.018，verbatim 全灭）
    fld.traits = state.get("traits", {})                  # 旧档无特质段→空（main 播种兜底）
    fld._last_trait_decay = state.get("last_trait_decay", 0.0)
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
        elif self.path == "/traits" or self.path.startswith("/traits?"):
            k = 3
            if "?" in self.path:
                from urllib.parse import parse_qs
                k = int(parse_qs(self.path.split("?", 1)[1]).get("k", ["3"])[0])
            top = sorted(self.fld.traits.items(), key=lambda kv: -kv[1]["s"])[:k]
            self._json(200, {"traits": [{"dim": d, "s": round(v["s"], 3),
                                         "n": v["n"]} for d, v in top]})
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
                                 "coactive_strengthened": rep["coactive_strengthened"],
                                 "traits": rep.get("traits", [])})
            elif self.path == "/save":
                self._json(200, save(self.fld))
            else:
                self._json(404, {"err": "not found"})
        except Exception as e:  # noqa: BLE001 HTTP 服务边界须兜全类错回 500
            self._json(500, {"err": f"{type(e).__name__}: {e}"})

    def _recall(self, req):
        k = int(req.get("k", 20))
        b = self.out_op.recall({"what": req["what"], "who": req.get("who", "")})
        if JUDGE_ON and len(self.fld.atoms) >= 50 and str(req["what"]).strip():
            self._judge_boost(b, str(req["what"]).strip())
        return {"verbatim": b.verbatim[:k], "gist": b.gist[:k],
                "ambient": b.ambient[:k], "n_atoms": len(self.fld.atoms)}

    def _judge_boost(self, bundle, q: str) -> None:
        """就地重排：合并池判官点名温度叠加 + XCTX 邻域复判——评测线 R@20 .908→.928 同源逻辑。"""
        pool, seen = [], set()
        for it in list(bundle.verbatim) + list(bundle.gist):
            if it["id"] not in seen:
                seen.add(it["id"])
                pool.append(it)
        if len(pool) < JUDGE_CAND:
            # 语义候选兜底（评测线同构：规则档 SEED_COS 硬门空手时判官也要有候选可裁）
            # bge_embed 出厂是 int 引用（主场只存引用），此处要向量本体：直打嵌入端点
            req = urllib.request.Request(
                _os.environ.get("MEMFIELD_EMBED_URL", "http://127.0.0.1:18088/v1") + "/embeddings",
                json.dumps({"input": q, "model": "bge-m3"}).encode(),
                {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                qv = np.asarray(json.loads(r.read())["data"][0]["embedding"], dtype=np.float32)
            qv /= np.linalg.norm(qv) + 1e-9
            ids = [a.id for a in self.fld.atoms.values() if a.vec is not None]
            rows = [self.fld.atoms[i].vec for i in ids]
            V = np.asarray(_EmbedStore._vecs)[rows]
            sims = V @ qv / (np.linalg.norm(V, axis=1) + 1e-9)
            for i in np.argsort(-sims)[:JUDGE_CAND]:
                if ids[i] not in seen:
                    seen.add(ids[i])
                    pool.append({"id": ids[i], "t": float(sims[i]), **self.fld.atoms[ids[i]].slots})
        if not pool:
            return
        cands = [(it["id"], str(it.get("who", "")), str(it.get("what", "")))
                 for it in pool[:JUDGE_CAND]]
        picks = _jpick(q, cands)
        if not picks:
            return
        wgt = {cands[i - 1][0]: JUDGE_W * JUDGE_DECAY ** n
               for n, i in enumerate(picks[:JUDGE_K], 1) if 0 < i <= len(cands)}
        if JUDGE_X:
            # 点名锚同 where 邻域 ±XR 组 chrono 表再判：锚后数轮常藏答案轮（QQ 5/6/14/17/21 轮实证）
            bywhere: dict[str, list[int]] = {}
            for a in self.fld.atoms.values():
                bywhere.setdefault(str(a.slots.get("where", "")), []).append(a.id)
            wset: list[int] = []
            wseen = set(seen)
            for aid in [cands[i - 1][0] for i in picks[:JUDGE_XP] if 0 < i <= len(cands)]:
                seq = bywhere.get(str(self.fld.atoms[aid].slots.get("where", ""))) or []
                j = seq.index(aid)
                for nd in seq[max(0, j - JUDGE_XR): j + JUDGE_XR + 1]:
                    if nd not in wseen and len(wset) < 110:
                        wseen.add(nd)
                        wset.append(nd)
            if wset:
                wcands = [(d, str(self.fld.atoms[d].slots.get("who", "")),
                           str(self.fld.atoms[d].slots.get("what", ""))) for d in wset]
                xpk = _jpick(q, wcands, JUDGE_XN)
                for n, i in enumerate(xpk[:JUDGE_XN], 1):
                    wgt[wset[i - 1]] = JUDGE_W * JUDGE_DECAY ** n
        for it in pool:
            if it["id"] in wgt:
                it["t"] = it.get("t", 1.0) + wgt[it["id"]]
        for d, w in wgt.items():
            if d not in seen:  # XCTX 窗口新条目（不在原池）：直接入池
                a = self.fld.atoms[d]
                pool.append({"id": d, "t": w, **a.slots})
        pool.sort(key=lambda it: -it.get("t", 0))
        nv = len(bundle.verbatim) or 20
        bundle.verbatim[:] = pool[:nv]
        bundle.gist[:] = pool[nv:][:50]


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
    if not Handler.fld.traits:  # 特质账本冷启动播种（1108 人格线）：种子只定初值不锁演化
        from ops import TRAIT_SEEDS
        Handler.fld.traits = {d: {"s": 1.0, "n": 0} for d in TRAIT_SEEDS}
    threading.Thread(target=_mind_loop, daemon=True).start()
    print(f"fieldd :{port} atoms={len(Handler.fld.atoms)} "
          f"restored={restored}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
