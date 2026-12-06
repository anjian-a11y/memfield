"""LongMemEval-S 规则版基线：turn 粒度入库 → recall → any-hit@k 五题型分桶

数据: data/longmemeval_s_cleaned.json（cleaned 版，gold=answer_session_ids，session 级）
指标: recall_any@5/@10/@20（bge-m3 纯向量对照天花板 R@10≈95%）
abstention 题跳过（规则版无弃答通道，报分注明分母）。
嵌入: 批量预嵌入 + SQLite 增量缓存（重跑免嵌入；1109 根修替 JSON 全量档）。
1111 M 档 500 题定档（会话级 + LEX0.2 + 精排 K20/WB1）：R@5 .948 / R@10 .978 / R@20 .988；
   旧原子级无强化基线 .886/.938/.970。R@20 余 6 miss 均为语义鸿沟题（见桌面战报）。
用法: python3 eval_lme.py [n_questions]
"""
from __future__ import annotations
import os

import hashlib
import json
import math
import re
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
from ops import OutOp, PutOp, _EmbedStore, toks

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


def _sid(s: str) -> str:
    """会话 id 归一：M 档 gold 偶写作 answer_X 而 haystack 只有 X（89527b6b 实证）。"""
    return s.removeprefix("answer_")


# ── 1110 强化线（开关默认关，零变化；各自独立便于归因）──
TEMPORAL = os.environ.get("LME_TEMPORAL") == "1"         # temporal：查询时间窗降权
SESS_DIV = int(os.environ.get("LME_SESSDIV", "0"))       # multi-session：session 多样性
# 1110 词面强化：query 稀有词命中率线性加权（138 题实测 R@5 .877→.899、R@10 .949→.957、
# R@20 无损；user 类 R@5 直上 1.000）。rare 闸屏蔽泛词题（preference）的噪声命中。
LEX = float(os.environ.get("LME_LEX", "0.2"))
LEX_RARE = float(os.environ.get("LME_LEX_RARE", "0.05"))
# 1110 两阶段检索：bi-encoder 召回池 → cross-encoder 会话级精排（实测 R@5 +4pt，76 题）
# 1120 转默认开（308 题实证 R@5 .925→.931、R@10 .971、R@20 .984）；LME_RERANK=0 可关
RERANK = os.environ.get("LME_RERANK", "1") != "0"
RERANK_URL = os.environ.get("LME_RERANK_URL", "http://127.0.0.1:18099/v1/rerank")
RERANK_TOPK = int(os.environ.get("LME_RERANK_TOPK", "20"))
RERANK_WB = 1.0   # RRF 基序权重（308 题：WB1 比 WB2 的 R@5 高 0.7pt，R@10/R@20 持平；
                  # 138 题小样本曾选 2.0，样本扩大后改判）
RR_CACHE = os.environ.get("LME_RERANK_CACHE", "")   # 分数对缓存（query×doc 哈希）——离线网格重放免重排队精排
ONLY_TYPES = {t.strip() for t in os.environ.get("LME_ONLY_TYPES", "").split(",") if t.strip()}
_DAY = 86400.0


def _time_window(q: str, now: float):
    """查询时间表达式 → (t0,t1)；解析不到返回 None（宁可不加权，防误伤）。
    覆盖 LongMemEval 常见：last/this week|month|year、yesterday、recently、
    N days/weeks/months ago（单点事件给 ±3 天宽容窗）。"""
    ql = q.lower()
    if re.search(r"\byesterday\b", ql):
        return (now - _DAY, now)
    if re.search(r"\b(last|this) week\b", ql):
        return (now - 7 * _DAY, now)
    if re.search(r"\b(last|this) month\b", ql):
        return (now - 31 * _DAY, now)
    if re.search(r"\b(last|this) year\b", ql):
        return (now - 366 * _DAY, now)
    if re.search(r"\brecently\b|\bin recent\b", ql):
        return (now - 60 * _DAY, now)
    m = re.search(r"(\d+)\s*(day|week|month|year)s?\s+ago", ql)
    if m:
        n = int(m.group(1))
        mult = {"day": _DAY, "week": 7 * _DAY, "month": 31 * _DAY, "year": 366 * _DAY}[m.group(2)]
        center = now - n * mult
        return (center - 3 * _DAY, center + 3 * _DAY)
    return None


def q_texts(item: dict) -> list[str]:
    out = [item["question"]]
    for turns in item["haystack_sessions"]:
        for t in turns:
            txt = (t.get("content") or "").strip()
            if txt:
                out.append(txt)
    return out


_RR_DOWN = False
_RR_SC: dict[str, float] = {}
_RR_SC_LOADED = False


def _rr_key(q: str, doc: str) -> str:
    return hashlib.sha1(f"{q}\x00{doc}".encode()).hexdigest()[:20]


def _rr_sc_load() -> None:
    global _RR_SC_LOADED
    if _RR_SC_LOADED:
        return
    _RR_SC_LOADED = True
    if RR_CACHE and os.path.exists(RR_CACHE):
        with open(RR_CACHE, encoding="utf-8") as fp:
            for ln in fp:
                k, _, v = ln.rstrip("\n").partition("\t")
                if k and v:
                    _RR_SC[k] = float(v)


def _rr_sc_save(keys: list[str], sc: list[float]) -> None:
    new = [(k, v) for k, v in zip(keys, sc) if k not in _RR_SC]
    if not new:
        return
    d_ = os.path.dirname(RR_CACHE)
    if d_:
        os.makedirs(d_, exist_ok=True)
    with open(RR_CACHE, "a", encoding="utf-8") as fp:
        for k, v in new:
            fp.write(f"{k}\t{v:.6f}\n")
            _RR_SC[k] = v


def _rr_merge(head: list[str], tail: list[str], sc: list[float], wb: float = 0) -> list[str]:
    wb = wb or RERANK_WB
    rp = {i: n for n, i in enumerate(sorted(range(len(head)), key=lambda i: -sc[i]))}
    new = sorted(range(len(head)),
                 key=lambda i: -(wb / (60 + i) + 1.0 / (60 + rp[i])))
    return [head[i] for i in new] + tail


def _rerank_score(q: str, dlist: list[str]) -> list[float] | None:
    """cross-encoder 原始分（带分数对缓存）；服务不可用返回 None。
    1111 增量口径：只把缓存缺失的文档发服务（原全量重发——热缓存重放白烧 3~6 倍算力）。"""
    global _RR_DOWN
    keys = [_rr_key(q, d) for d in dlist]
    sc = [0.0] * len(dlist)
    miss = list(range(len(dlist)))
    if RR_CACHE:
        _rr_sc_load()
        miss = []
        for i, k_ in enumerate(keys):
            if k_ in _RR_SC:
                sc[i] = _RR_SC[k_]
            else:
                miss.append(i)
        if not miss:
            return sc
    body = json.dumps({"model": "bge-reranker", "query": q,
                       "documents": [dlist[i] for i in miss]}).encode()
    req = urllib.request.Request(RERANK_URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.loads(r.read())["results"]
    except OSError:
        _RR_DOWN = True
        print(f"[warn] 精排服务 {RERANK_URL} 不可用，后续题跳过精排（原序）", file=sys.stderr)
        return None
    for it in res:
        sc[miss[it["index"]]] = it["relevance_score"]
    if RR_CACHE:
        _rr_sc_save([keys[i] for i in miss], [sc[i] for i in miss])
    return sc


def _rerank_sessions(q: str, sess_order: list[str], sess_txt: dict,
                     docs: dict | None = None, topk: int = 0, wb: float = 0) -> list[str]:
    """cross-encoder 会话级精排：top-K 会话（拼接其前 3 原子文本）与基序 RRF 融合。
    只重排前 K，K 之后原序不动——尾部重排实测反伤（噪声压过增益）。
    docs 显式给出会话文档时优先用（LoCoMo：按原始分取前 3 原子 → 文档与 LEX/时间窗无关，
    分数缓存可跨参数组合重放）；不给则按 sess_txt 插入序拼前 3（LME 旧口径不变）。
    topk/wb 显式传入时覆盖模块级默认（各题集独立定档，互不串口径）。
    精排服务不可用时降级为原序（一次告警，不刷屏）。"""
    k = topk or RERANK_TOPK
    head, tail = sess_order[:k], sess_order[k:]
    if _RR_DOWN or len(head) < 2:
        return sess_order
    dlist = [docs[s] if docs else " ".join(sess_txt[s][:3])[:1200] for s in head]
    sc = _rerank_score(q, dlist)
    if sc is None:
        return sess_order
    return _rr_merge(head, tail, sc, wb)


def _lex_boost(ranked: list[dict], fld, q: str, lex: float = 0, rare: float = 0) -> None:
    """词面 IDF 加权原地重排：t' = t*(1+LEX*s)，s=命中 query 稀有词的 idf 占比。
    只计 df/N<LEX_RARE 的稀有词——泛词题（"recommend some publications"）不受噪声词拖累。
    lex/rare 显式传入时覆盖模块级默认（各题集独立定档）。"""
    lex = lex or LEX
    rare = rare or LEX_RARE
    n = len(ranked)
    ats = [toks(str(fld.atoms[d["id"]].slots.get("what", ""))) for d in ranked]
    df: dict[str, int] = {}
    for at in ats:
        for w in at:
            df[w] = df.get(w, 0) + 1
    qt = {w for w in toks(q) if w in df and df[w] / n < rare}
    if not qt:
        return
    idf = {w: math.log((n + 1) / (1 + df[w])) for w in qt}
    z = sum(idf.values())
    for d, at in zip(ranked, ats):
        d["t"] *= 1 + lex * sum(idf[w] for w in qt if w in at) / z
    ranked.sort(key=lambda d: -d["t"])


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
    q_now = parse_dt(item["question_date"])
    t_win = _time_window(item["question"], q_now) if TEMPORAL else None
    b = out_op.recall({"what": item["question"]}, now=q_now, dbg=True,
                      t_window=t_win, sess_div=SESS_DIV)
    ranked = sorted(b.verbatim + b.gist + b.ambient, key=lambda d: -d["t"])
    if LEX > 0:
        _lex_boost(ranked, fld, item["question"])
    atom2sid = {aid: sid for sid, aids in sid2atoms.items() for aid in aids}
    # gold 会话 id 归一：M 档部分题 gold 写作 answer_X 而 haystack 只有 X（89527b6b 实证，
    # 两条内容逐字相同；全 500 题扫描仅此 1 例，无不同内容同源撞车风险）
    gold = {_sid(x) for x in item["answer_session_ids"]}
    # 1110 会话级排名（LME 官方口径：检索单位是 session 而非 atom）——同会话原子去重，
    # 取该会话最好原子所在位置。hit_rank_atom 保留原子级旧口径做回归对照。
    seen_s: set = set()
    sess_order: list = []
    sess_txt: dict = {}
    for d in ranked:
        s = atom2sid.get(d["id"])
        if s is None:
            continue
        sess_txt.setdefault(s, []).append(str(fld.atoms[d["id"]].slots.get("what", "")))
        if s not in seen_s:
            seen_s.add(s)
            sess_order.append(s)       # 插入序=首次出现序=按 t 降序
    hit_rank_sess = next((i + 1 for i, s in enumerate(sess_order) if _sid(s) in gold), None)
    if RERANK:
        sess_order = _rerank_sessions(item["question"], sess_order, sess_txt)
    hit_rank = next((i + 1 for i, s in enumerate(sess_order) if _sid(s) in gold), None)
    hit_rank_atom = next((i + 1 for i, d in enumerate(ranked)
                          if _sid(atom2sid.get(d["id"], "")) in gold), None)
    # 1107 dbg：候选明细 dump（aid/cos/p/w）——离线重放 th/种子策略免重跑（纯 put 场 spread=种子直通）
    cand = [{"aid": aid, "sid": atom2sid.get(aid), "cos": float(c), "p": float(p),
             "w_s": float(fld.atoms[aid].w.get("strength", 1.0)),
             "w_sp": float(fld.atoms[aid].w.get("specificity", 1.0))}
            for aid, (c, p) in out_op.dbg_cand.items()] if out_op.dbg_cand else None
    return {"qid": item["question_id"], "qtype": item["question_type"],
            "hit_rank": hit_rank, "hit_rank_sess": hit_rank_sess,
            "hit_rank_atom": hit_rank_atom,
            "n_atoms": len(fld.atoms), "n_ranked": len(ranked),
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
                                                    "LME_DATA", "LME_CKPT",
                                                    "LME_LEX", "LME_LEX_RARE", "LME_RERANK",
                                                    "LME_TEMPORAL", "LME_SESSDIV")}}
    with open(CKPT, "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"[meta] profile={PROFILE} env={meta['env']}", flush=True)
    emb = CachedEmbedder()
    done: dict[str, dict] = {}
    bad = 0
    try:
        with open(CKPT, encoding="utf-8") as f:
            lines = f.readlines()
        good = []
        for ln in lines:
            try:
                r_ = json.loads(ln)
            except json.JSONDecodeError:  # 1109 磁盘满实证：末尾半写行原本整档 load 崩，剔除自愈
                bad += 1
                continue
            done[r_["qid"]] = r_
            good.append(ln)
        if bad:
            with open(CKPT + ".tmp", "w", encoding="utf-8") as f:
                f.writelines(good)
            os.replace(CKPT + ".tmp", CKPT)
            print(f"[ckpt] 剔除坏行 {bad} 条并原子重写（该题将重跑）", flush=True)
    except FileNotFoundError:
        pass
    if done:
        print(f"[ckpt] {CKPT} 命中 {len(done)} 条断点（含 meta）", flush=True)
    rows, skipped = [], 0
    for item in data:
        if len(rows) >= n_q:
            break
        if item["question_type"] in SKIP_TYPES:
            skipped += 1
            continue
        if ONLY_TYPES and item["question_type"] not in ONLY_TYPES:
            continue
        if item["question_id"] in done:
            rows.append(done[item["question_id"]])
            continue
        t0 = _time.time()
        rows.append(eval_q(item, emb))
        done[rows[-1]["qid"]] = rows[-1]   # 累计报表含本次新跑题（旧版只报断点前，末尾报 0 题）
        with open(CKPT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        r = rows[-1]
        print(f"[{len(rows)}/{n_q}] {r['qid']} {r['qtype']:<28} "
              f"rank={r['hit_rank']} atoms={r['n_atoms']} "
              f"({_time.time() - t0:.1f}s)", flush=True)

    by_type: dict[str, list[dict]] = {}
    all_rows = [r for q, r in done.items() if q != "__meta__"]
    for r in all_rows:
        by_type.setdefault(r["qtype"], []).append(r)

    def recall_at(rs: list[dict], k: int, fld: str = "hit_rank") -> float:
        rs2 = [r for r in rs if fld in r]
        if not rs2:
            return 0.0
        return sum(1 for r in rs2 if r[fld] is not None and r[fld] <= k) / len(rs2)

    print(f"\n=== 规则版累计 n={len(all_rows)}（本次 {len(rows)} 题，跳过 abstention {skipped}）===")
    print(f"{'qtype':<28} {'n':>4} {'R@5':>6} {'R@10':>6} {'R@20':>6}")
    for qt, rs in sorted(by_type.items()):
        print(f"{qt:<28} {len(rs):>4} "
              + " ".join(f"{recall_at(rs, k):6.3f}" for k in K_LIST))
    print(f"{'ALL':<28} {len(all_rows):>4} "
          + " ".join(f"{recall_at(all_rows, k):6.3f}" for k in K_LIST))
    print(f"{'ALL(atom 旧口径)':<28} {len(all_rows):>4} "
          + " ".join(f"{recall_at(all_rows, k, 'hit_rank_atom'):6.3f}" for k in K_LIST))
    with open("results_lme.json", "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=1)
    # cache 已 SQLite 增量落盘，无收官 dump（1109 根修）


if __name__ == "__main__":
    main()
