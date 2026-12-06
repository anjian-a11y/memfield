"""LongMemEval-S 规则版基线：turn 粒度入库 → recall → any-hit@k 五题型分桶

数据: data/longmemeval_s_cleaned.json（cleaned 版，gold=answer_session_ids，session 级）
指标: recall_any@5/@10/@20（bge-m3 纯向量对照天花板 R@10≈95%）
abstention 题跳过（规则版无弃答通道，报分注明分母）。
嵌入: 批量预嵌入 + SQLite 增量缓存（重跑免嵌入；1109 根修替 JSON 全量档）。
用法: python3 eval_lme.py [n_questions]
"""
from __future__ import annotations
import os

import hashlib
import json
import sqlite3
import sys
import time as _time
import urllib.request
from array import array
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

# ── 口径闸（1108 用户令）：profile 单入口收口，替 env 散拼——散拼两次丢口径实证
# （fc079fb 参数化丢失重打 / QINSTR 漏带 0.968 换挡），成套口径拆开即换挡。
# 展开必须在 import ops 前（SEED_COS/QINSTR 在 import 时读 env）；setdefault 保显式 env 可覆盖（扫档单变量实验）
PROFILES = {
    "bge": {},  # 历史默认：SEED_COS 0.70 / MAXLEN 6000 / cache lme / 18088，全走各自默认
    "qwen030": {  # 1108 换芯定案档（.984/.992/1.000，cache 500 条 Instruct 前缀键铁证）
        "MEMFIELD_RULE": "1", "MEMFIELD_SEED_COS": "0.30", "LME_MAXLEN": "3800",
        "MEMFIELD_QINSTR": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "LME_CACHE": "data/embed_cache_qwen030.sqlite3", "BGE_PORTS": "18091",
    },
}
PROFILE = os.environ.get("LME_PROFILE", "bge")
for _k, _v in PROFILES[PROFILE].items():
    os.environ.setdefault(_k, _v)

from core import Field
from ops import OutOp, PutOp, _EmbedStore

K_LIST = (5, 10, 20)
SKIP_TYPES = {"abstention"}
DATA = os.environ.get("LME_DATA", "data/longmemeval_s_cleaned.json")
# LME_DATA/LME_CKPT（1108 M 档）：默认零变化；M 档跑法 LME_DATA=data/longmemeval_m.json LME_CKPT=data/lme_rows_m_rule.jsonl
CKPT = os.environ.get("LME_CKPT") or ("data/lme_rows_"
                                      + ("rule" if os.environ.get("MEMFIELD_RULE") else "head") + ".jsonl")
# 断点档（1106：53 题后 400 一炸全丢实证）；rule/head 两档分档存防串

CACHE_PATH = os.path.realpath(os.environ.get("LME_CACHE", "data/embed_cache_lme.sqlite3"))  # SQLite 增量档（1109 根修：M 档 JSON 全量 load dict ~20GB 爆 RAM / 全 500 题 cache ~30GB 永远 load 不动）；realpath 解软链（cache 大档迁 bigdata，防写覆盖软链本体）
BATCH = 256  # 单请求大 batch（1106 实测 llama-server embeddings 实际单 slot 串行消费——/slots busy恒1，
#  8并发排队负优化 6条/s；吞吐随 batch 涨：32条 10→256条 20 条/s）；并发只填批间 RTT 空隙
MAXLEN = int(os.environ.get("LME_MAXLEN", "6000"))  # bge 8192 用默认 6000；qemb ctx 4096 装不下 → LME_MAXLEN=3800（早上 cache 24万 doc 的 key 口径，口径错=miss 全量重嵌）


BGE_PORTS = [p for p in os.environ.get("BGE_PORTS", "18088").split(",") if p]
# 多 serve 轮询（1106 实测双 serve 5.6x：单 server embedding busy恒1 串行，空闲实例 272 条/s；
#  显存 1.2G/实例，起法：llama-server … --port 18098 同参数）

class CachedEmbedder:
    """text → vec_ref（_EmbedStore 进程内全局仓）；SQLite 增量缓存（1109 根修替 JSON dict：
    key=sha256(text[:MAXLEN])，value=float64 BLOB 8KB——RAM 恒 ~百 MB 不随 cache 涨，
    嵌入完即落盘，崩=丢当前批；旧 JSON 档迁移走 tools/json2sqlite.py）"""

    def __init__(self):
        self._pi = 0
        d_ = os.path.dirname(CACHE_PATH)
        os.makedirs(d_, exist_ok=True)
        self.con = sqlite3.connect(CACHE_PATH)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("CREATE TABLE IF NOT EXISTS emb(k TEXT PRIMARY KEY, v BLOB) WITHOUT ROWID")
        self.refs: dict[str, int] = {}
        self._known: set[str] = set()  # 已确认在库的 hash——挡同跑内重复点查

    def _http(self, texts: list[str]) -> list[list[float]]:
        # 1107 夜班：大批发 4 并发偶发 120s 超时（500 复跑两连死实证）——3 次重试+退避护住
        for att in range(3):
            port = BGE_PORTS[self._pi % len(BGE_PORTS)]
            self._pi += 1
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/embeddings",
                json.dumps({"input": texts, "model": "bge-m3"}).encode(),
                {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    d = json.loads(r.read())
                return [e["embedding"] for e in sorted(d["data"], key=lambda e: e["index"])]
            except (TimeoutError, OSError):
                if att == 2:
                    raise
                _time.sleep(10)

    @staticmethod
    def _k(t: str) -> str:
        return t[:MAXLEN]

    @staticmethod
    def _hk(t: str) -> str:
        return hashlib.sha256(t[:MAXLEN].encode("utf-8", "surrogatepass")).hexdigest()

    def _get(self, hk: str) -> list[float]:
        a = array("d")
        a.frombytes(self.con.execute("SELECT v FROM emb WHERE k=?", (hk,)).fetchone()[0])
        return a.tolist()

    def prefetch(self, texts: list[str]) -> None:
        """批量嵌入未缓存文本并增量落库；全命中零 IO 零网络"""
        hks = list(dict.fromkeys(self._hk(t) for t in texts))
        miss = []
        for hk in hks:
            if hk in self._known:
                continue
            if self.con.execute("SELECT 1 FROM emb WHERE k=?", (hk,)).fetchone():
                self._known.add(hk)
            else:
                miss.append(hk)
        if not miss:
            return  # 全命中早退：原版每题全量 dump（957MB/题=IO 瓶颈主因，1106 实证）
        # 并发 4（1106 实测 4.2x：bge 无 -np 单 slot 串行，并发只填批间 RTT 空隙；
        # 8+ 负优化排队劣化 6 条/s<串行 10 条/s）
        # 1109 崩片根修：送嵌必须与 _hk 同口径截断——旧版送全文，>8192-token 文本 tokenize 超槽
        # → serve 端任一 task 失败整批 400（6 片崩实证，repro 手动截断故永不复现）
        texts_by_hk = {self._hk(t): t[:MAXLEN] for t in texts}
        batches = [miss[i:i + BATCH] for i in range(0, len(miss), BATCH)]
        with ThreadPoolExecutor(4) as ex:
            for b, vs in zip(batches, ex.map(self._http, [[texts_by_hk[h] for h in b] for b in batches])):
                self.con.executemany("INSERT OR REPLACE INTO emb VALUES(?,?)",
                                     ((hk, array("d", v).tobytes()) for hk, v in zip(b, vs)))
        self.con.commit()
        self._known.update(miss)
        # SQLite 增量写即落盘（替 JSON 收官全量 dump；断点档每题 append 已护题目进度）

    def __call__(self, text: str) -> int:
        k = self._k(text)
        if k not in self.refs:
            hk = self._hk(text)
            if hk not in self._known and \
                    not self.con.execute("SELECT 1 FROM emb WHERE k=?", (hk,)).fetchone():
                self.prefetch([text])  # 概念盒任意切词（ops._concepts 1107 线）不在题集预填内 → 现场嵌
            self.refs[k] = _EmbedStore.put(self._get(hk))
        return self.refs[k]


def parse_dt(s: str) -> float:
    s = s.split(" (")[0]
    fmt = "%Y/%m/%d %H:%M" if ":" in s else "%Y/%m/%d"
    return datetime.strptime(s, fmt).replace(tzinfo=UTC).timestamp()


def q_texts(item: dict) -> list[str]:
    out = [item["question"]]
    for turns in item["haystack_sessions"]:
        for t in turns:
            txt = (t.get("content") or "").strip()
            if txt:
                out.append(txt)
    return out


def eval_q(item: dict, emb: CachedEmbedder) -> dict:
    emb.prefetch(q_texts(item))
    fld = Field()
    put = PutOp(fld, embed=emb)
    sid2atoms: dict[str, list[int]] = {}
    for sid, dt, turns in zip(item["haystack_session_ids"], item["haystack_dates"],
                              item["haystack_sessions"]):
        when = parse_dt(dt)
        for t in turns:
            txt = (t.get("content") or "").strip()
            if not txt:
                continue
            ids = put.ingest({"who": t["role"], "what": txt, "when": when, "where": sid})
            sid2atoms.setdefault(sid, []).extend(ids)

    out_op = OutOp(fld, embed=emb)
    b = out_op.recall({"what": item["question"]}, now=parse_dt(item["question_date"]), dbg=True)
    ranked = sorted(b.verbatim + b.gist + b.ambient, key=lambda d: -d["t"])
    atom2sid = {aid: sid for sid, aids in sid2atoms.items() for aid in aids}
    gold = set(item["answer_session_ids"])
    hit_rank = next((i + 1 for i, d in enumerate(ranked)
                     if atom2sid.get(d["id"]) in gold), None)
    # 1107 dbg：候选明细 dump（aid/cos/p/w）——离线重放 th/种子策略免重跑（纯 put 场 spread=种子直通）
    cand = [{"aid": aid, "sid": atom2sid.get(aid), "cos": float(c), "p": float(p),
             "w_s": float(fld.atoms[aid].w.get("strength", 1.0)),
             "w_sp": float(fld.atoms[aid].w.get("specificity", 1.0))}
            for aid, (c, p) in out_op.dbg_cand.items()] if out_op.dbg_cand else None
    return {"qid": item["question_id"], "qtype": item["question_type"],
            "hit_rank": hit_rank, "n_atoms": len(fld.atoms), "n_ranked": len(ranked),
            "cand": cand}


def main() -> None:
    n_q = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    with open(DATA, encoding="utf-8") as f:
        data = json.load(f)
    # 口径指纹闸（1108 用户令）：每跑 append 一条 meta 行——两次跑分对拍先 diff 此行，
    # QINSTR 换挡类案件 30 秒现形（qid=__meta__ 与题目行同构，读取端零改动兼容）
    meta = {"qid": "__meta__", "profile": PROFILE, "ts": datetime.now(UTC).isoformat(),
            "argv": sys.argv[1:], "env": {k: os.environ.get(k, "")
                                          for k in ("MEMFIELD_RULE", "MEMFIELD_SEED_COS",
                                                    "MEMFIELD_QINSTR", "LME_MAXLEN",
                                                    "LME_CACHE", "BGE_PORTS",
                                                    "LME_DATA", "LME_CKPT")}}
    with open(CKPT, "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"[meta] profile={PROFILE} env={meta['env']}", flush=True)
    emb = CachedEmbedder()
    done: dict[str, dict] = {}
    try:
        with open(CKPT, encoding="utf-8") as f:
            for ln in f:
                r_ = json.loads(ln)
                done[r_["qid"]] = r_
    except FileNotFoundError:
        pass
    if done:
        print(f"[ckpt] {CKPT} 命中 {len(done)} 题断点续跑", flush=True)
    rows, skipped = [], 0
    for item in data:
        if len(rows) >= n_q:
            break
        if item["question_type"] in SKIP_TYPES:
            skipped += 1
            continue
        if item["question_id"] in done:
            rows.append(done[item["question_id"]])
            continue
        t0 = _time.time()
        rows.append(eval_q(item, emb))
        with open(CKPT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        r = rows[-1]
        print(f"[{len(rows)}/{n_q}] {r['qid']} {r['qtype']:<28} "
              f"rank={r['hit_rank']} atoms={r['n_atoms']} "
              f"({_time.time() - t0:.1f}s)", flush=True)

    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(r["qtype"], []).append(r)

    def recall_at(rs: list[dict], k: int) -> float:
        return sum(1 for r in rs if r["hit_rank"] is not None and r["hit_rank"] <= k) / len(rs)

    print(f"\n=== 规则版基线 n={len(rows)}（跳过 abstention {skipped}）===")
    print(f"{'qtype':<28} {'n':>4} {'R@5':>6} {'R@10':>6} {'R@20':>6}")
    for qt, rs in sorted(by_type.items()):
        print(f"{qt:<28} {len(rs):>4} "
              + " ".join(f"{recall_at(rs, k):6.3f}" for k in K_LIST))
    print(f"{'ALL':<28} {len(rows):>4} "
          + " ".join(f"{recall_at(rows, k):6.3f}" for k in K_LIST))
    with open("results_lme.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    # cache 已 SQLite 增量落盘，无收官 dump（1109 根修）


if __name__ == "__main__":
    main()
