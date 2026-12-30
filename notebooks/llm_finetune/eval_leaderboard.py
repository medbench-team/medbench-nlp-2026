"""One-shot open-test evaluation of the three frozen Qwen3.5-4B protocols.

NLI is intentionally absent: its public test was already scored.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_qwen_nli import build_danet, load_jsonl, parse_label, predict_danet, render, write_preds

NER_TAGS = (
    "O",
    "B-ADR",
    "I-ADR",
    "B-DI",
    "I-DI",
    "B-Drugclass",
    "I-Drugclass",
    "B-Drugform",
    "I-Drugform",
    "B-Drugname",
    "I-Drugname",
    "B-Finding",
    "I-Finding",
)


def logprob_table(model, tokenizer, users: list[str], labels: list[str], batch_size: int, device) -> list[list[float]]:
    totals = [[0.0 for _ in users] for _ in labels]
    pad_id = tokenizer.pad_token_id
    for label_index, label in enumerate(labels):
        encoded = []
        for user in users:
            prompt, full = render(tokenizer, user, label)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            full_ids = tokenizer(full, add_special_tokens=False).input_ids
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise RuntimeError("prompt is not a prefix of the labeled chat")
            encoded.append((len(prompt_ids), full_ids))
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            width = max(len(full) for _, full in chunk)
            input_ids, attention, spans = [], [], []
            for answer_start, full_ids in chunk:
                pad = width - len(full_ids)
                input_ids.append(full_ids + [pad_id] * pad)
                attention.append([1] * len(full_ids) + [0] * pad)
                spans.append((answer_start, len(full_ids)))
            tokens = torch.tensor(input_ids, device=device)
            mask = torch.tensor(attention, device=device)
            logits = model(input_ids=tokens, attention_mask=mask).logits
            logprobs = F.log_softmax(logits, dim=-1)
            for row_index, (answer_start, answer_end) in enumerate(spans):
                token_logprobs = logprobs[row_index, answer_start - 1 : answer_end - 1]
                target = tokens[row_index, answer_start:answer_end]
                totals[label_index][start + row_index] = token_logprobs.gather(1, target.unsqueeze(1)).sum().item()
            print(f"  label {label_index + 1}/{len(labels)} rows {start + len(chunk)}/{len(users)}", flush=True)
    return totals


def rank_labels(totals: list[list[float]], labels: list[str], topk: int) -> list[list[str]]:
    ranked = []
    for row_index in range(len(totals[0])):
        order = sorted(range(len(labels)), key=lambda i: totals[i][row_index], reverse=True)
        picked = []
        for index in order:
            if labels[index] not in picked:
                picked.append(labels[index])
            if len(picked) == topk:
                break
        ranked.append(picked)
    return ranked


def class_prompt(text: str, labels: list[str], many: bool) -> str:
    shown = ", ".join(labels)
    if many:
        ask = "Напиши ровно 3 разные метки из списка через пробел, от лучшей к худшей."
    else:
        ask = "Ответь только одной меткой из списка."
    return f"Текст: {text}\n\n{ask}\nСписок: {shown}"


def parse_many(text: str, labels: list[str]) -> tuple[list[str], bool]:
    found = []
    lowered = text.lower()
    cursor = 0
    by_length = sorted(labels, key=len, reverse=True)
    while len(found) < 3 and cursor < len(lowered):
        hit = None
        for label in by_length:
            position = lowered.find(label.lower(), cursor)
            if position == cursor or (position > cursor and lowered[cursor:position].strip(" ,;|") == ""):
                if label not in found and (hit is None or position < hit[0]):
                    hit = (position, label)
        if hit is None:
            break
        found.append(hit[1])
        cursor = hit[0] + len(hit[1])
    invalid = len(found) < 3
    for label in labels:
        if len(found) == 3:
            break
        if label not in found:
            found.append(label)
    return found[:3], invalid


def generate_many(model, tokenizer, rows, labels, batch_size, device) -> list[dict]:
    texts = [class_prompt(row["text"], labels, many=True) for row in rows]
    outputs = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = [render(tokenizer, text, None)[0] for text in texts[start : start + batch_size]]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        generated = model.generate(
            **encoded, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        for row, tokens in zip(chunk, new_tokens):
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            picked, invalid = parse_many(text, labels)
            item = {"id": row["id"], "prediction": picked}
            if invalid:
                item["invalid"] = True
                item["raw"] = text[:200]
            outputs.append(item)
    return outputs


def ner_prompt(tokens: list[str]) -> str:
    shown = " | ".join(tokens)
    return (
        f"Допустимые теги: {', '.join(NER_TAGS)}\n"
        f"Токены: {shown}\n"
        f"Выведи ровно {len(tokens)} тегов через пробел, в том же порядке."
    )


def generate_ner(model, tokenizer, rows, batch_size, device) -> list[dict]:
    outputs = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = [render(tokenizer, ner_prompt(row["tokens"]), None)[0] for row in chunk]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        generated = model.generate(
            **encoded, max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        for row, tokens in zip(chunk, new_tokens):
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            tags = text.split()
            invalid = len(tags) != len(row["tokens"]) or any(tag not in NER_TAGS for tag in tags)
            if invalid:
                fixed = [tag if tag in NER_TAGS else "O" for tag in tags[: len(row["tokens"])]]
                fixed += ["O"] * (len(row["tokens"]) - len(fixed))
                tags = fixed
            item = {"id": row["id"], "prediction": tags}
            if invalid:
                item["invalid"] = True
                item["raw"] = text[:200]
            outputs.append(item)
    return outputs


def _chunk_logprobs(model, tokenizer, encoded, batch_size, device) -> list[float]:
    scores = []
    pad_id = tokenizer.pad_token_id
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        width = max(len(full) for _, full in chunk)
        input_ids, attention, spans = [], [], []
        for answer_start, full_ids in chunk:
            pad = width - len(full_ids)
            input_ids.append(full_ids + [pad_id] * pad)
            attention.append([1] * len(full_ids) + [0] * pad)
            spans.append((answer_start, len(full_ids)))
        tokens = torch.tensor(input_ids, device=device)
        mask = torch.tensor(attention, device=device)
        logits = model(input_ids=tokens, attention_mask=mask).logits
        logprobs = F.log_softmax(logits, dim=-1)
        for row_index, (answer_start, answer_end) in enumerate(spans):
            target = tokens[row_index, answer_start:answer_end]
            token_logprobs = logprobs[row_index, answer_start - 1 : answer_end - 1]
            scores.append(token_logprobs.gather(1, target.unsqueeze(1)).sum().item())
    return scores


def structured_ner(model, tokenizer, rows, batch_size, device) -> list[dict]:
    chosen = [[] for _ in rows]
    step = 0
    while any(step < len(row["tokens"]) for row in rows):
        alive = [index for index, row in enumerate(rows) if step < len(row["tokens"])]
        best = {}
        best_score = {}
        for tag in NER_TAGS:
            encoded = []
            for index in alive:
                prefix = " ".join(chosen[index] + [tag])
                prompt, full = render(tokenizer, ner_prompt(rows[index]["tokens"]), prefix)
                prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
                full_ids = tokenizer(full, add_special_tokens=False).input_ids
                encoded.append((len(prompt_ids), full_ids))
            for index, score in zip(alive, _chunk_logprobs(model, tokenizer, encoded, batch_size, device)):
                if index not in best or score > best_score[index]:
                    best[index] = tag
                    best_score[index] = score
        for index in alive:
            chosen[index].append(best[index])
        step += 1
        print(f"  ner step {step}, alive {len(alive)}", flush=True)
    return [{"id": row["id"], "prediction": tags} for row, tags in zip(rows, chosen)]


def save_run(preds: Path, task: str, approach: str, params: str, notes: str) -> None:
    subprocess.check_call(
        [
            "uv", "run", "medbench", "eval", "save", str(preds),
            "--task", task, "--role", "final", "--approach", approach,
            "--model", "Qwen/Qwen3.5-4B", "--params", params, "--notes", notes,
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--prepared", default="data/prepared")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tasks", nargs="+", default=["danet", "top3", "symptom", "ner"])
    args = parser.parse_args()
    device = torch.device("cuda")
    prepared = Path(args.prepared)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()

    model = PeftModel.from_pretrained(base, args.adapter).eval()

    if "danet" in args.tasks:
        rows = load_jsonl(prepared / "danet_final.jsonl")
        users = [build_danet(row["context"], row["question"]) for row in rows]
        for name, net in (("base-structured", base), ("lora-structured", model)):
            table = logprob_table(net, tokenizer, users, ["да", "нет"], args.batch_size, device)
            ranked = rank_labels(table, ["да", "нет"], 1)
            preds = [{"id": row["id"], "prediction": picked[0]} for row, picked in zip(rows, ranked)]
            path = output_dir / f"danet.{name}.jsonl"
            write_preds(path, preds)
            print(f"danet {name} written {len(preds)}", flush=True)
        generated = predict_danet(model, tokenizer, rows, args.batch_size, device)
        write_preds(output_dir / "danet.lora-generate.jsonl", generated)
        print("danet lora-generate written", flush=True)

    for task, filename, label_file, many in (
        ("top3", "top3_final.jsonl", "top3_labels.json", True),
        ("symptom", "symptom_final.jsonl", "symptom_labels.json", True),
    ):
        if task not in args.tasks:
            continue
        rows = load_jsonl(prepared / filename)
        labels = json.loads((prepared / label_file).read_text(encoding="utf-8"))
        users = [class_prompt(row["text"], labels, many=False) for row in rows]
        for name, net in (("base-structured", base), ("lora-structured", model)):
            table = logprob_table(net, tokenizer, users, labels, args.batch_size, device)
            ranked = rank_labels(table, labels, 3)
            path = output_dir / f"{task}.{name}.jsonl"
            write_preds(path, [{"id": row["id"], "prediction": picked} for row, picked in zip(rows, ranked)])
            print(f"{task} {name} written", flush=True)
        generated = generate_many(model, tokenizer, rows, labels, args.batch_size, device)
        write_preds(output_dir / f"{task}.lora-generate.jsonl", generated)
        print(f"{task} lora-generate written", flush=True)

    if "ner" in args.tasks:
        rows = load_jsonl(prepared / "ner_final.jsonl")
        for name, net in (("base-structured", base), ("lora-structured", model)):
            preds = structured_ner(net, tokenizer, rows, args.batch_size, device)
            write_preds(output_dir / f"ner.{name}.jsonl", preds)
            print(f"ner {name} written", flush=True)
        generated = generate_ner(model, tokenizer, rows, args.batch_size, device)
        write_preds(output_dir / "ner.lora-generate.jsonl", generated)
        print("ner lora-generate written", flush=True)


if __name__ == "__main__":
    main()
