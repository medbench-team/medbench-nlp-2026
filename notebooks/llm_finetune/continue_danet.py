"""One more epoch on NLI train plus DaNet train, starting from the NLI adapter.

Dev only. The public test is not read.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

from train_qwen_nli import build_danet, build_user, collate, encode_train, load_jsonl, train_one_epoch
from score_label_logprob import best_label


class Encoded(Dataset):
    def __init__(self, rows: list[dict], accum: int):
        self.rows = rows
        self.accum = accum

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--nli-train", required=True)
    parser.add_argument("--danet-train", required=True)
    parser.add_argument("--nli-dev", required=True)
    parser.add_argument("--danet-dev", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=128)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.adapter).to(device)
    model.config.use_cache = False
    encoded = []
    for row in load_jsonl(Path(args.nli_train)):
        encoded.append(encode_train(tokenizer, build_user(row["premise"], row["hypothesis"]), row["label"], 384))
    for row in load_jsonl(Path(args.danet_train)):
        encoded.append(encode_train(tokenizer, build_danet(row["context"], row["question"]), row["label"], 512))
    random.shuffle(encoded)
    dataset = Encoded(encoded, args.grad_accum)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.0)
    loss = train_one_epoch(model, loader, optimizer, device)
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    nli = load_jsonl(Path(args.nli_dev))
    danet = load_jsonl(Path(args.danet_dev))
    nli_pred = best_label(model, tokenizer, [build_user(r["premise"], r["hypothesis"]) for r in nli], ("entailment", "contradiction", "neutral"), device)
    hyp_pred = best_label(model, tokenizer, [build_user(None, r["hypothesis"]) for r in nli], ("entailment", "contradiction", "neutral"), device)
    danet_pred = best_label(model, tokenizer, [build_danet(r["context"], r["question"]) for r in danet], ("да", "нет"), device)
    report = {
        "train_loss": round(loss, 4),
        "nli_dev_accuracy": round(sum(p == r["label"] for p, r in zip(nli_pred, nli)) / len(nli) * 100, 2),
        "hypothesis_only_accuracy": round(sum(p == r["label"] for p, r in zip(hyp_pred, nli)) / len(nli) * 100, 2),
        "danet_dev_accuracy": round(sum(p == r["label"] for p, r in zip(danet_pred, danet)) / len(danet) * 100, 2),
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
