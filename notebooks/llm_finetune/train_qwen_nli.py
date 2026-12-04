"""LoRA SFT of Qwen3.5 on RuMedNLI.

Selection uses the tune role (open dev) only. The public test is never loaded.
Loss is computed only on the label tokens and the end-of-turn token.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

LABELS = ("entailment", "contradiction", "neutral")
LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def build_danet(context: str, question: str) -> str:
    return (
        f"Контекст: {context}\n"
        f"Вопрос: {question}\n\n"
        "Ответь на вопрос по контексту одним словом: да или нет."
    )


def build_user(premise: str | None, hypothesis: str) -> str:
    body = f"Гипотеза: {hypothesis}"
    if premise is not None:
        body = f"Посылка: {premise}\n{body}"
    return (
        f"{body}\n\n"
        "Определи отношение гипотезы к посылке.\n"
        "entailment — гипотеза следует из посылки.\n"
        "contradiction — гипотеза противоречит посылке.\n"
        "neutral — гипотеза может быть верна, но из посылки не следует.\n"
        "Ответь одним словом: entailment, contradiction или neutral."
    )


def render(tokenizer, user: str, label: str | None) -> tuple[str, str | None]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if label is None:
        return prompt, None
    full = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": label}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    return prompt, full


def encode_train(tokenizer, user: str, label: str, max_length: int) -> dict:
    prompt, full = render(tokenizer, user, label)
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    full_ids = tokenizer(full, add_special_tokens=False, truncation=True, max_length=max_length).input_ids
    labels = full_ids.copy()
    cutoff = min(len(prompt_ids), len(labels))
    if full_ids[:cutoff] != prompt_ids[:cutoff]:
        raise RuntimeError("prompt is not a prefix of the full chat")
    for index in range(cutoff):
        labels[index] = -100
    return {"input_ids": full_ids, "labels": labels}


def parse_label(text: str, labels: tuple[str, ...]) -> str | None:
    lowered = text.lower()
    found = []
    for label in labels:
        match = re.search(rf"(?<!\w){re.escape(label)}(?!\w)", lowered)
        if match:
            found.append((match.start(), label))
    if not found:
        return None
    return min(found)[1]


class NLIDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int, hypothesis_only: bool = False):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.hypothesis_only = hypothesis_only

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        premise = None if self.hypothesis_only else row["premise"]
        encoded = encode_train(
            self.tokenizer, build_user(premise, row["hypothesis"]), row["label"], self.max_length
        )
        encoded["id"] = row["id"]
        return encoded


def collate(batch: list[dict], pad_id: int) -> dict:
    width = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attention = [], [], []
    for item in batch:
        pad = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad)
        labels.append(item["labels"] + [-100] * pad)
        attention.append([1] * len(item["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention),
    }


@torch.inference_mode()
def predict_texts(model, tokenizer, rows, texts, labels, batch_size, device) -> list[dict]:
    model.eval()
    outputs = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = [render(tokenizer, text, None)[0] for text in texts[start : start + batch_size]]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        generated = model.generate(
            **encoded,
            max_new_tokens=12,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        for row, tokens in zip(chunk, new_tokens):
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            label = parse_label(text, labels)
            item = {"id": row["id"], "prediction": label or labels[-1], "gold": row.get("label")}
            if label is None:
                item["invalid"] = True
                item["raw"] = text[:200]
            outputs.append(item)
    return outputs


@torch.inference_mode()
def predict(model, tokenizer, rows: list[dict], hypothesis_only: bool, batch_size: int, device) -> list[dict]:
    texts = [build_user(None if hypothesis_only else row["premise"], row["hypothesis"]) for row in rows]
    return predict_texts(model, tokenizer, rows, texts, LABELS, batch_size, device)


@torch.inference_mode()
def predict_danet(model, tokenizer, rows: list[dict], batch_size: int, device) -> list[dict]:
    texts = [build_danet(row["context"], row["question"]) for row in rows]
    return predict_texts(model, tokenizer, rows, texts, ("да", "нет"), batch_size, device)


def accuracy(rows: list[dict]) -> tuple[float, float, dict]:
    correct = sum(row["prediction"] == row["gold"] for row in rows)
    invalid = sum(bool(row.get("invalid")) for row in rows)
    matrix = Counter((row["gold"], row["prediction"]) for row in rows)
    return correct / len(rows), invalid / len(rows), matrix


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_preds(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            item = {"id": row["id"], "prediction": row["prediction"]}
            if row.get("invalid"):
                item["invalid"] = True
                if row.get("raw"):
                    item["raw"] = row["raw"]
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total, steps = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, start=1):
        batch = {key: value.to(device) for key, value in batch.items()}
        loss = model(**batch).loss / loader.dataset.accum
        loss.backward()
        if step % loader.dataset.accum == 0 or step == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total += loss.item() * loader.dataset.accum
        steps += 1
    return total / steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--nli-dev-jsonl", required=True)
    parser.add_argument("--danet-dev-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=list(LORA_TARGETS),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    train_rows = load_jsonl(Path(args.train_jsonl))
    nli_dev = load_jsonl(Path(args.nli_dev_jsonl))
    danet_dev = load_jsonl(Path(args.danet_dev_jsonl))
    report = {"model": args.model, "seed": args.seed, "epochs": []}

    def evaluate(tag: str) -> dict:
        nli = predict(model, tokenizer, nli_dev, False, args.batch_size, device)
        hypothesis = predict(model, tokenizer, nli_dev, True, args.batch_size, device)
        danet = predict_danet(model, tokenizer, danet_dev, args.batch_size, device)
        nli_acc, nli_invalid, matrix = accuracy(nli)
        hyp_acc, _, _ = accuracy(hypothesis)
        # DaNet rows use label да/нет; accuracy() compares prediction to gold, so reuse after mapping.
        danet_acc = sum(row["prediction"] == row["gold"] for row in danet) / len(danet)
        danet_invalid = sum(bool(row.get("invalid")) for row in danet) / len(danet)
        stats = {
            "tag": tag,
            "nli_dev_accuracy": round(nli_acc * 100, 2),
            "nli_invalid_rate": round(nli_invalid, 4),
            "hypothesis_only_accuracy": round(hyp_acc * 100, 2),
            "danet_dev_accuracy": round(danet_acc * 100, 2),
            "danet_invalid_rate": round(danet_invalid, 4),
            "confusion": {f"{gold}|{pred}": count for (gold, pred), count in sorted(matrix.items())},
        }
        write_preds(output_dir / f"{tag}.nli.jsonl", nli)
        write_preds(output_dir / f"{tag}.danet.jsonl", danet)
        print(json.dumps({k: stats[k] for k in stats if k != "confusion"}, ensure_ascii=False), flush=True)
        return stats

    report["epochs"].append(evaluate("zeroshot"))
    if args.skip_train:
        (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    dataset = NLIDataset(train_rows, tokenizer, args.max_length)
    dataset.accum = args.grad_accum
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.0)
    best_acc = -1.0
    best_dir = output_dir / "adapter"
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, loader, optimizer, device)
        stats = evaluate(f"epoch{epoch}")
        stats["train_loss"] = round(loss, 4)
        report["epochs"].append(stats)
        if stats["nli_dev_accuracy"] > best_acc:
            best_acc = stats["nli_dev_accuracy"]
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            report["best_epoch"] = epoch
            report["best_nli_dev_accuracy"] = best_acc
        elif epoch > 1:
            break
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
