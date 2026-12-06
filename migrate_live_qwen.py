"""一次性：fieldd 存档 bge→qwen 向量迁移（1108 换芯接入 agent 前置）
读 data/field_live.json 源事件流（562 颗全 (who,where,what) 同构，无派生层混入）→ 按 t_event 序
qwen 源重放 ingest → 备份旧档 → 写新档。丢：superseded 128/n_reinforced（mind 巩固重算近似恢复）。
前置: curl -s :18095/save 先落盘最新态
用法: MEMFIELD_EMBED_URL=http://127.0.0.1:18091/v1 MEMFIELD_SEED_COS=0.30 \
      MEMFIELD_QINSTR=$'Instruct: ...\nQuery: ' python3 migrate_live_qwen.py
"""
import json
import os
import shutil

os.environ.setdefault("MEMFIELD_RULE", "1")

from core import Field
from ops import PutOp, bge_embed
import fieldd

st = json.load(open("data/field_live.json"))
evs = [{"who": a["slots"]["who"], "what": a["slots"]["what"],
        "where": a["slots"]["where"], "when": a["t_event"]}
       for a in sorted(st["atoms"], key=lambda x: x["t_event"])]
print(f"重放 {len(evs)} 事件", flush=True)

fld = Field()
put = PutOp(fld, embed=bge_embed)
for i, ev in enumerate(evs):
    put.ingest(ev)
    if i % 50 == 0:
        print(i, flush=True)

shutil.copy("data/field_live.json", "data/field_live.bge.bak.json")
shutil.copy("data/field_live_vecs.npz", "data/field_live_vecs.bge.bak.npz")
print("迁移落盘:", fieldd.save(fld))
