"""Reproduce the published RuBioRoBERTa DaNet notebook on the official train split.

The notebook (lb_submissions/SAI_junior/RuBioRoBERTa/RuMedDaNet.ipynb) reached
78.5% dev by epoch 6. This script keeps that training loop and does not score
the public test. The notebook's train file had 1308 rows; the released train
split has 1052, and those extra rows are not added here.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, RobertaForSequenceClassification

from rumed.data import load_split

SEED = 128
MAX_LEN = 512
BATCH_SIZE = 10
EPOCHS = 25
LR = 2e-5
MAX_GRAD_NORM = 1.0
MODEL_NAME = "alexyalunin/RuBioRoBERTa"


def copy_encoder(model, path: str) -> int:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu")
    own = model.state_dict()
    copied = 0
    for key, value in state.items():
        if key.startswith("roberta.") and key in own and tuple(own[key].shape) == tuple(value.shape):
            own[key] = value
            copied += 1
    if copied == 0:
        raise SystemExit(f"no encoder tensors copied from {path}")
    model.load_state_dict(own)
    return copied


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_pairs(tokenizer, pairs: list[tuple[str, str]], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    text1_max = int(max_len * 0.75)
    input_ids, attention_masks = [], []
    for context, question in pairs:
        premise = [" "] + tokenizer.tokenize(context)
        premise = premise[:text1_max]
        question_budget = max_len - len(premise)
        question_tokens = ([" "] + tokenizer.tokenize(question) + [" "])[:question_budget]
        ids = tokenizer.convert_tokens_to_ids(premise + question_tokens)
        pad = max_len - len(ids)
        ids = ids + [0] * pad
        mask = [1.0 if token_id > 0 else 0.0 for token_id in ids]
        input_ids.append(ids)
        attention_masks.append(mask)
    return np.asarray(input_ids, dtype=np.int64), np.asarray(attention_masks, dtype=np.float32)


def one_hot(labels: list[str]) -> np.ndarray:
    order = {"нет": 0, "да": 1}
    target = np.zeros((len(labels), 2), dtype=np.float32)
    for row, label in enumerate(labels):
        target[row, order[label]] = 1.0
    return target


def nli_as_yes_no(count: int, seed: int) -> list[dict]:
    mapped = []
    for row in load_split("RuMedNLI", "train"):
        if row["gold_label"] == "entailment":
            answer = "да"
        elif row["gold_label"] == "contradiction":
            answer = "нет"
        else:
            continue
        mapped.append(
            {
                "context": row["ru_sentence1"],
                "question": "Верно ли, что " + row["ru_sentence2"],
                "answer": answer,
            }
        )
    rng = np.random.RandomState(seed)
    chosen = rng.choice(len(mapped), size=count, replace=False)
    return [mapped[int(i)] for i in chosen]


def main() -> None:
    output_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/danet-rubioroberta-s128-official")
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else SEED
    encoder_init = sys.argv[3] if len(sys.argv) > 3 else None
    encoder_lr = None if len(sys.argv) <= 4 or sys.argv[4] == "-" else float(sys.argv[4])
    nli_mix = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    danet_repeat = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = load_split("RuMedDaNet", "train")
    dev_rows = load_split("RuMedDaNet", "dev")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = RobertaForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    copied = copy_encoder(model, encoder_init) if encoder_init else 0
    model.config.problem_type = "multi_label_classification"
    model.to(device)
    if encoder_init:
        print(f"encoder tensors copied: {copied} from {encoder_init}", flush=True)

    def pack(rows):
        pairs = [(row["context"], row["question"]) for row in rows]
        input_ids, mask = encode_pairs(tokenizer, pairs, MAX_LEN)
        labels = one_hot([row["answer"] for row in rows])
        return input_ids, mask, labels

    train_ids, train_mask, train_labels = pack(train_rows)
    if danet_repeat > 1:
        train_ids = np.concatenate([train_ids] * danet_repeat)
        train_mask = np.concatenate([train_mask] * danet_repeat)
        train_labels = np.concatenate([train_labels] * danet_repeat)
    if nli_mix:
        extra_ids, extra_mask, extra_labels = pack(nli_as_yes_no(nli_mix, seed))
        train_ids = np.concatenate([train_ids, extra_ids])
        train_mask = np.concatenate([train_mask, extra_mask])
        train_labels = np.concatenate([train_labels, extra_labels])
    dev_ids, dev_mask, dev_labels = pack(dev_rows)
    kept = float((train_mask.sum(axis=1) < MAX_LEN).mean())
    print(
        f"train {tuple(train_ids.shape)} dev {tuple(dev_ids.shape)} "
        f"share_shorter_than_{MAX_LEN} {kept:.4f}",
        flush=True,
    )

    train_data = TensorDataset(
        torch.tensor(train_ids), torch.tensor(train_mask), torch.tensor(train_labels)
    )
    dev_data = TensorDataset(torch.tensor(dev_ids), torch.tensor(dev_mask), torch.tensor(dev_labels))
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    dev_loader = DataLoader(dev_data, batch_size=BATCH_SIZE, shuffle=False)

    if encoder_lr is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
        max_lr = LR
    else:
        encoder_params, head_params = [], []
        for name, param in model.named_parameters():
            if name.startswith("roberta."):
                encoder_params.append(param)
            else:
                head_params.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": encoder_params, "lr": encoder_lr},
                {"params": head_params, "lr": LR},
            ],
            weight_decay=0.0,
        )
        max_lr = [encoder_lr, LR]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, steps_per_epoch=len(train_loader), epochs=EPOCHS
    )

    best_accuracy = -1.0
    best_epoch = -1
    best_predictions: list[int] = []
    history = []
    id2label = {0: "нет", 1: "да"}

    for epoch in range(EPOCHS):
        model.train()
        running = 0.0
        for batch in train_loader:
            input_ids, attention_mask, labels = (item.to(device) for item in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            running += loss.item()
        train_loss = running / len(train_loader)

        model.eval()
        dev_running = 0.0
        predictions = []
        with torch.no_grad():
            for batch in dev_loader:
                input_ids, attention_mask, labels = (item.to(device) for item in batch)
                output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                dev_running += output.loss.item()
                predictions.append(output.logits.detach().cpu().numpy())
        pred_ids = np.argmax(np.vstack(predictions), axis=1)
        gold_ids = np.argmax(dev_labels, axis=1)
        accuracy = float((pred_ids == gold_ids).mean())
        dev_loss = dev_running / len(dev_loader)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss, "dev_accuracy": accuracy}
        )
        print(
            f"epoch {epoch} train_loss {train_loss:.4f} dev_loss {dev_loss:.4f} "
            f"dev_acc {accuracy * 100:.2f}",
            flush=True,
        )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_predictions = pred_ids.tolist()
            torch.save(model.state_dict(), output_dir / "best.pt")

    dev_jsonl = []
    for row, pred in zip(dev_rows, best_predictions):
        dev_jsonl.append(
            {"pairID": row["pairID"], "answer": row["answer"], "prediction": id2label[int(pred)]}
        )
    with (output_dir / "RuMedDaNet.dev.jsonl").open("w", encoding="utf-8") as handle:
        for row in dev_jsonl:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "task": "RuMedDaNet",
        "model": MODEL_NAME,
        "recipe": "official-notebook",
        "seed": seed,
        "encoder_init": encoder_init,
        "encoder_lr": encoder_lr,
        "nli_mix": nli_mix,
        "danet_repeat": danet_repeat,
        "lr": LR,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "max_length": MAX_LEN,
        "scheduler": "onecycle",
        "loss": "bce",
        "weight_decay": 0.0,
        "n_train": len(train_rows),
        "n_dev": len(dev_rows),
        "best_epoch": best_epoch,
        "dev_accuracy": best_accuracy,
        "dev_accuracy_percent": round(best_accuracy * 100, 2),
        "history": history,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in summary if k != "history"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
