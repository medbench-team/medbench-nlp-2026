"""Three frozen NLI protocols.

1. lora-generate: LoRA adapter, free generation, same decoder as the tune run.
2. base-structured: Qwen3.5-4B without training, label = argmax log-probability.
3. lora-structured: the same adapter, label = argmax log-probability.

The public test is scored only when --final is passed. Nothing in this script
trains or picks a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_qwen_nli import LABELS, build_user, load_jsonl, predict, render, write_preds


def logprob_labels(model, tokenizer, rows, batch_size, device) -> list[dict]:
    users = [build_user(row["premise"], row["hypothesis"]) for row in rows]
    totals = [[0.0 for _ in rows] for _ in LABELS]
    pad_id = tokenizer.pad_token_id
    for label_index, label in enumerate(LABELS):
        encoded = []
        for user in users:
            prompt, full = render(tokenizer, user, label)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            full_ids = tokenizer(full, add_special_tokens=False).input_ids
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise RuntimeError("prompt is not a prefix of the labeled chat")
            encoded.append((prompt_ids, full_ids))
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            width = max(len(full) for _, full in chunk)
            input_ids, attention, spans = [], [], []
            for prompt_ids, full_ids in chunk:
                pad = width - len(full_ids)
                input_ids.append(full_ids + [pad_id] * pad)
                attention.append([1] * len(full_ids) + [0] * pad)
                spans.append((len(prompt_ids), len(full_ids)))
            tokens = torch.tensor(input_ids, device=device)
            mask = torch.tensor(attention, device=device)
            logits = model(input_ids=tokens, attention_mask=mask).logits
            logprobs = F.log_softmax(logits, dim=-1)
            for row_index, (answer_start, answer_end) in enumerate(spans):
                token_logprobs = logprobs[row_index, answer_start - 1 : answer_end - 1]
                target = tokens[row_index, answer_start:answer_end]
                totals[label_index][start + row_index] = token_logprobs.gather(1, target.unsqueeze(1)).sum().item()
    chosen = []
    for row_index, row in enumerate(rows):
        label = LABELS[max(range(len(LABELS)), key=lambda i: totals[i][row_index])]
        chosen.append({"id": row["id"], "prediction": label, "gold": row["label"]})
    return chosen


def accuracy(rows: list[dict]) -> float:
    return sum(row["prediction"] == row["gold"] for row in rows) / len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--methods", nargs="+", default=["lora-generate", "base-structured", "lora-structured"])
    args = parser.parse_args()
    device = torch.device("cuda")
    rows = load_jsonl(Path(args.jsonl))
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    base.eval()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"tag": args.tag, "n": len(rows), "methods": {}}

    if "base-structured" in args.methods:
        predicted = logprob_labels(base, tokenizer, rows, args.batch_size, device)
        write_preds(output_dir / f"{args.tag}.base-structured.jsonl", predicted)
        report["methods"]["base-structured"] = round(accuracy(predicted) * 100, 2)

    if "lora-generate" in args.methods or "lora-structured" in args.methods:
        model = PeftModel.from_pretrained(base, args.adapter).eval()
        if "lora-structured" in args.methods:
            predicted = logprob_labels(model, tokenizer, rows, args.batch_size, device)
            write_preds(output_dir / f"{args.tag}.lora-structured.jsonl", predicted)
            report["methods"]["lora-structured"] = round(accuracy(predicted) * 100, 2)
        if "lora-generate" in args.methods:
            predicted = predict(model, tokenizer, rows, False, args.batch_size, device)
            write_preds(output_dir / f"{args.tag}.lora-generate.jsonl", predicted)
            report["methods"]["lora-generate"] = round(accuracy(predicted) * 100, 2)

    print(json.dumps(report, ensure_ascii=False), flush=True)
    (output_dir / f"{args.tag}.summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
