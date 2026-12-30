"""Pick the label with the highest teacher-forced log-probability."""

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
from train_qwen_nli import LABELS, build_danet, build_user, load_jsonl, render


@torch.inference_mode()
def best_label(model, tokenizer, users: list[str], labels: tuple[str, ...], device) -> list[str]:
    chosen = []
    for user in users:
        scores = []
        for label in labels:
            prompt, full = render(tokenizer, user, label)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            full_ids = tokenizer(full, add_special_tokens=False).input_ids
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise RuntimeError("prompt is not a prefix of the labeled chat")
            tokens = torch.tensor([full_ids], device=device)
            logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits
            start = len(prompt_ids) - 1
            logprobs = F.log_softmax(logits[0, start:-1], dim=-1)
            target = tokens[0, start + 1 :]
            scores.append(logprobs.gather(1, target.unsqueeze(1)).sum().item())
        chosen.append(labels[max(range(len(labels)), key=lambda i: scores[i])])
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--nli-dev-jsonl", required=True)
    parser.add_argument("--danet-dev-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.adapter).to(device).eval()
    nli = load_jsonl(Path(args.nli_dev_jsonl))
    danet = load_jsonl(Path(args.danet_dev_jsonl))
    nli_users = [build_user(row["premise"], row["hypothesis"]) for row in nli]
    hyp_users = [build_user(None, row["hypothesis"]) for row in nli]
    danet_users = [build_danet(row["context"], row["question"]) for row in danet]
    nli_pred = best_label(model, tokenizer, nli_users, LABELS, device)
    hyp_pred = best_label(model, tokenizer, hyp_users, LABELS, device)
    danet_pred = best_label(model, tokenizer, danet_users, ("да", "нет"), device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def dump(path, rows, preds):
        with path.open("w", encoding="utf-8") as handle:
            for row, pred in zip(rows, preds):
                handle.write(json.dumps({"id": row["id"], "prediction": pred}, ensure_ascii=False) + "\n")
        return sum(pred == row["label"] for pred, row in zip(preds, rows)) / len(rows)

    report = {
        "decode": "label-logprob",
        "nli_dev_accuracy": round(dump(out / "logprob.nli.jsonl", nli, nli_pred) * 100, 2),
        "hypothesis_only_accuracy": round(sum(p == r["label"] for p, r in zip(hyp_pred, nli)) / len(nli) * 100, 2),
        "danet_dev_accuracy": round(dump(out / "logprob.danet.jsonl", danet, danet_pred) * 100, 2),
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    (out / "logprob_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
