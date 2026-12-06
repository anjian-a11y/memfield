import os
"""LoRA 塔 zero-shot 探针：12 视野外题喂双塔看金标名次（双塔保送立项判据）。

对照 base(Qwen3-Emb-0.6B 原版) / lora(lora_emb_merged，LoCoMo 训练 QQ 零泄漏)。
嵌入形态与 train_lora_emb.py 完全一致：Instruct+Query 前缀 / last token / L2。
判据：≥3 题金标进前 20 → 双塔保送立项；全零 → 域不匹配证伪。
用法: nohup ~/lrn/comfyui_venv/bin/python probe_lora_zeroshot.py > /tmp/probe_lora.log 2>&1 &
（GPU 被 bonsai/bge/qemb 占满，一律 CPU）
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

BASE = os.path.expanduser("~/bigdata2/models/Qwen3-Embedding-0.6B-HF")  # 1122 重下恢复（0dcloud 110s）；base 对照补测用
LORA = "lora_emb_merged"
QQ = "data/qq_locomo_q2.json"
MISS = os.path.expanduser("~/Desktop/logs/夜班miss解剖-20261121.log")
TASK = "Given a question about a long multi-session chat history, retrieve the dialogue turn that contains the answer"
MAXLEN = 192
BS = 16
DEV = "cpu"
torch.set_num_threads(16)


def embed(model, tok, texts: list[str]) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for s in range(0, len(texts), BS):
        batch = tok(texts[s:s + BS], padding=True, truncation=True,
                    max_length=MAXLEN, return_tensors="pt").to(DEV)
        with torch.no_grad():
            h = model(**batch).last_hidden_state
        idx = batch["attention_mask"].sum(1).long() - 1
        out.append(F.normalize(h[torch.arange(len(h)), idx].float(), dim=-1))
    return torch.cat(out)


def main():
    miss = [json.loads(l) for l in Path(MISS).read_text().splitlines() if '"vpos": 0' in l]
    d = json.loads(Path(QQ).read_text())[0]
    dias: list[tuple[str, str]] = []
    for sk in sorted(d["conversation"]):
        if sk.endswith("_date_time"):
            continue
        for t in d["conversation"][sk]:
            doc = f"{t['speaker']}: {t['text']}" if t.get("speaker") else t["text"]
            dias.append((t["dia_id"], doc))
    dia_pos = {did: i for i, (did, _) in enumerate(dias)}
    docs = [x[1] for x in dias]
    print(f"miss={len(miss)} dias={len(dias)}", flush=True)

    qs, evs, cats = [], [], []
    for m in miss:
        qa = next(q for q in d["qa"] if q["question"][:70] == m["q"])
        qs.append(f"Instruct: {TASK}\nQuery: {qa['question']}")
        evs.append([dia_pos[e] for e in qa["evidence"] if e in dia_pos])
        cats.append(m["cat"])

    for name, path in (("base", BASE),):
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModel.from_pretrained(path, torch_dtype=torch.float32).to(DEV).eval()
        de = embed(model, tok, docs)
        qe = embed(model, tok, qs)
        sims = qe @ de.T
        for j, ev in enumerate(evs):
            ranks = sorted(int((sims[j] > sims[j][e]).sum()) + 1 for e in ev)
            print(f"{name}\t{cats[j]}\tbest={ranks[0]}\tall={ranks}\t{miss[j]['q'][:40]}", flush=True)
        print(f"{name} done in {time.time() - t0:.0f}s", flush=True)
        del model, de, qe, sims


if __name__ == "__main__":
    main()
