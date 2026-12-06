"""Qwen3-Embedding-0.6B LoRA 微调：LoCoMo 问题→轮次检索对（治语义壁，QQ 组件底座预演）。

数据 data/loco_pairs.json（mkpairs_loco.py 产物；fold 0 = held-out，绝不进训练）。
损失 MNRL（in-batch negatives + 显式 hard negatives 共享负例池）。
嵌入形态与 Qwen3-Embedding 官方一致：last valid token hidden + L2 norm。

用法: ~/lrn/comfyui_venv/bin/python train_lora_emb.py [epochs] [--cpu]
产物: lora_emb_adapter/（peft adapter，测试指标打 stdout）
"""
from __future__ import annotations
import os

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoTokenizer

BASE = os.path.expanduser("~/bigdata2/models/Qwen3-Embedding-0.6B-HF")
DATA = "data/loco_pairs.json"
TASK = "Given a question about a long multi-session chat history, retrieve the dialogue turn that contains the answer"
TAU = 0.02
LR = 1e-4
BS = 8
N_NEG = 4
torch.manual_seed(42)   # 复现首轮配方（e3/neg4 首轮 +8.3pt，二轮 e8/neg8 过拟合证伪）
MAXLEN = 192
DEV = "cpu" if "--cpu" in sys.argv else "cuda"


def pool_last(hid: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    idx = mask.sum(1).long() - 1
    return F.normalize(hid[torch.arange(len(hid)), idx], dim=-1)


def embed(model, tok, texts: list[str]) -> torch.Tensor:
    out = tok(texts, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(DEV)
    with torch.autocast(DEV.split(":")[0], dtype=torch.bfloat16):
        h = model(**out).last_hidden_state
    return pool_last(h.float(), out["attention_mask"])


def collate(batch: list[dict]) -> list[str]:
    cols = [f"Instruct: {TASK}\nQuery: {b['q']}" for b in batch]
    for b in batch:
        cols.append(b["pos"])
        cols += [b["neg"][i % len(b["neg"])] for i in range(N_NEG)]   # 负例不足时循环采样补齐
    return cols


def run_batch(model, tok, batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    cols = collate(batch)
    e = embed(model, tok, cols).view(len(batch), 2 + N_NEG, -1)   # [B, 1q+1pos+4neg, d]
    q, pos = e[:, 0], e[:, 1]
    # 负例池：本批全部 pos+neg 展平（in-batch + hard negatives 共享）
    pool = e[:, 1:].flatten(0, 1)
    sims = q @ pool.T / TAU                                       # gold = 每样本 pos 的展平位
    labels = torch.arange(len(batch), device=sims.device) * (1 + N_NEG)
    return F.cross_entropy(sims, labels), e


def evaluate(model, tok, tests: list[dict]) -> float:
    model.eval()
    hit = 0
    with torch.no_grad():
        for i in range(0, len(tests), 16):
            chunk = tests[i:i + 16]
            e = embed(model, tok, collate(chunk)).view(len(chunk), 2 + N_NEG, -1)
            pool = e[:, 1:].flatten(0, 1)
            for j in range(len(chunk)):   # 每 q：pos 必须排过池内全部（含同伴 pos/neg）
                hit += int((pool @ e[j, 0]).argmax().item() == j * (1 + N_NEG))
    model.train()
    return hit / max(1, len(tests))


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3
    d = json.loads(Path(DATA).read_text())
    tr, te = d["train"], d["test"]
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModel.from_pretrained(BASE, torch_dtype=torch.bfloat16).to(DEV)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()   # grad ckpt + LoRA 必开（否则计算图自输入断开，loss 无 grad_fn）
    model.print_trainable_parameters()
    print(f"train={len(tr)} test={len(te)} dev={DEV} base_acc={evaluate(model, tok, te):.4f}", flush=True)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR)
    g = torch.Generator().manual_seed(7)
    for ep in range(epochs):
        order = torch.randperm(len(tr), generator=g).tolist()
        tot = 0.0
        for s in range(0, len(order), BS):
            batch = [tr[i] for i in order[s:s + BS]]
            loss, _ = run_batch(model, tok, batch)
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            tot += loss.item() * len(batch)
        print(f"epoch {ep} loss={tot / len(order):.4f} test_acc={evaluate(model, tok, te):.4f}", flush=True)
    model.save_pretrained("lora_emb_adapter")
    print("saved lora_emb_adapter/", flush=True)


if __name__ == "__main__":
    main()
