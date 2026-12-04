"""Fine-tune an encoder on one RuMedBench classification task.

Checkpoints are chosen by dev accuracy. The public test split is scored
only when --eval-test is passed, after training has finished.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from rumed.data import TASKS, load_split
from rumed.metrics import accuracy, hit_at_3


def encode_record(tokenizer, texts: list[str], max_length: int, text_mode: str, truncate: bool) -> dict:
    if len(texts) == 1 or text_mode == "concat":
        text = texts[0] if len(texts) == 1 else " ".join(texts)
        if truncate:
            return tokenizer(text, truncation=True, max_length=max_length)
        return tokenizer(text, truncation=False, add_special_tokens=True)
    if truncate:
        return tokenizer(texts[0], texts[1], truncation=True, max_length=max_length)
    return tokenizer(texts[0], texts[1], truncation=False, add_special_tokens=True)


class TextClsDataset(Dataset):
    def __init__(self, records, tokenizer, spec, label2id, max_length: int, text_mode: str):
        self.records = records
        self.tokenizer = tokenizer
        self.spec = spec
        self.label2id = label2id
        self.max_length = max_length
        self.text_mode = text_mode

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        fields = self.spec["text_fields"]
        texts = [str(record[field]) for field in fields]
        encoded = encode_record(self.tokenizer, texts, self.max_length, self.text_mode, truncate=True)
        encoded["labels"] = self.label2id[record[self.spec["label_field"]]]
        return encoded


def truncation_rate(records, tokenizer, spec, max_length: int, text_mode: str) -> float:
    overflow = 0
    fields = spec["text_fields"]
    for record in records:
        texts = [str(record[field]) for field in fields]
        encoded = encode_record(tokenizer, texts, max_length, text_mode, truncate=False)
        overflow += int(len(encoded["input_ids"]) > max_length)
    return overflow / len(records)


def set_encoder_trainable(model, trainable: bool) -> int:
    head_params = 0
    for name, param in model.named_parameters():
        is_head = any(part in {"classifier", "score", "head"} for part in name.split("."))
        param.requires_grad = True if is_head else trainable
        if is_head:
            head_params += param.numel()
    if head_params == 0:
        raise SystemExit("no classifier parameters found to train")
    return head_params


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def predict_records(trainer, dataset, records, spec, id2label) -> tuple[list[str], list[dict]]:
    output = trainer.predict(dataset)
    logits = output.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    order = np.argsort(-logits, axis=-1)
    top1 = [id2label[int(idx)] for idx in order[:, 0]]
    use_top3 = logits.shape[1] > 3
    rows = []
    for record, label, rank in zip(records, top1, order):
        prediction = [id2label[int(idx)] for idx in rank[:3]] if use_top3 else label
        rows.append(
            {
                spec["id_field"]: record[spec["id_field"]],
                spec["label_field"]: record[spec["label_field"]],
                "prediction": prediction,
            }
        )
    return top1, rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--select-by", choices=("accuracy", "loss"), default="accuracy")
    parser.add_argument(
        "--text-mode",
        choices=("pair", "concat"),
        default="pair",
        help="pair encodes the two fields with a separator. concat joins them with a space.",
    )
    parser.add_argument("--head-epochs", type=int, default=0)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Train in bfloat16. RuBioRoBERTa does not learn reliably in bf16 on this task.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    spec = TASKS[args.task]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = {split: load_split(args.task, split) for split in ("train", "dev")}
    if args.eval_test:
        splits["test"] = load_split(args.task, "test")

    if spec["labels"] is None:
        labels = sorted({row[spec["label_field"]] for row in splits["train"]})
    else:
        labels = list(spec["labels"])
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    for split, records in splits.items():
        unknown = sorted({row[spec["label_field"]] for row in records if row[spec["label_field"]] not in label2id})
        if unknown:
            raise SystemExit(f"{split} has labels absent from the training label set: {unknown[:10]}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    trunc = {
        split: truncation_rate(records, tokenizer, spec, args.max_length, args.text_mode)
        for split, records in splits.items()
        if split != "test"
    }

    datasets = {
        split: TextClsDataset(records, tokenizer, spec, label2id, args.max_length, args.text_mode)
        for split, records in splits.items()
        if split != "test"
    }

    use_bf16 = bool(args.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    steps_per_epoch = math.ceil(len(splits["train"]) / args.batch_size)
    warmup_steps = max(1, int(steps_per_epoch * args.epochs * args.warmup_ratio))
    training_args = TrainingArguments(
        output_dir=str(output_dir / "trainer"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy" if args.select_by == "accuracy" else "loss",
        greater_is_better=args.select_by == "accuracy",
        save_total_limit=2,
        bf16=use_bf16,
        fp16=False,
        max_grad_norm=1.0,
        logging_steps=50,
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
    )

    def compute_metrics(eval_pred):
        logits = eval_pred.predictions
        gold = eval_pred.label_ids
        if isinstance(logits, tuple):
            logits = logits[0]
        pred = np.argmax(logits, axis=-1)
        metrics = {"accuracy": float((pred == gold).mean())}
        if logits.shape[1] > 3:
            top3 = np.argsort(-logits, axis=-1)[:, :3]
            metrics["hit_at_3"] = float(np.any(top3 == gold[:, None], axis=1).mean())
        return metrics

    trainer_kwargs = {}
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    head_dev_accuracy = None
    if args.head_epochs > 0:
        set_encoder_trainable(model, False)
        head_args = TrainingArguments(
            output_dir=str(output_dir / "head"),
            learning_rate=args.head_lr,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            num_train_epochs=args.head_epochs,
            weight_decay=0.0,
            warmup_steps=0,
            lr_scheduler_type="constant",
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            save_total_limit=1,
            bf16=use_bf16,
            fp16=False,
            max_grad_norm=1.0,
            logging_steps=50,
            seed=args.seed,
            data_seed=args.seed,
            dataloader_num_workers=0,
            report_to="none",
            remove_unused_columns=False,
        )
        head_trainer = Trainer(
            model=model,
            args=head_args,
            train_dataset=datasets["train"],
            eval_dataset=datasets["dev"],
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics,
            **trainer_kwargs,
        )
        head_trainer.train()
        head_dev_accuracy = None if head_trainer.state.best_metric is None else float(head_trainer.state.best_metric)
        set_encoder_trainable(model, True)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["dev"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
        **trainer_kwargs,
    )
    trainer.train()

    dev_preds, dev_rows = predict_records(trainer, datasets["dev"], splits["dev"], spec, id2label)
    dev_gold = [row[spec["label_field"]] for row in splits["dev"]]
    dev_acc = accuracy(dev_gold, dev_preds)
    write_jsonl(output_dir / f"{args.task}.dev.jsonl", dev_rows)
    dev_hit = None
    if dev_rows and isinstance(dev_rows[0]["prediction"], list):
        dev_hit = hit_at_3(dev_gold, [row["prediction"] for row in dev_rows])

    summary = {
        "task": args.task,
        "model": args.model,
        "seed": args.seed,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "max_length": args.max_length,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "weight_decay": args.weight_decay,
        "bf16": use_bf16,
        "n_train": len(splits["train"]),
        "n_dev": len(splits["dev"]),
        "n_labels": len(labels),
        "labels": labels,
        "truncation_rate": trunc,
        "text_mode": args.text_mode,
        "head_epochs": args.head_epochs,
        "head_lr": args.head_lr,
        "head_dev_accuracy": head_dev_accuracy,
        "select_by": args.select_by,
        "best_metric": None if trainer.state.best_metric is None else float(trainer.state.best_metric),
        "dev_accuracy": dev_acc,
        "dev_accuracy_percent": round(dev_acc * 100, 2),
        "dev_hit_at_3": dev_hit,
        "dev_hit_at_3_percent": None if dev_hit is None else round(dev_hit * 100, 2),
        "best_global_step": trainer.state.best_global_step,
    }

    if args.eval_test:
        test_dataset = TextClsDataset(
            splits["test"], tokenizer, spec, label2id, args.max_length, args.text_mode
        )
        test_preds, test_rows = predict_records(trainer, test_dataset, splits["test"], spec, id2label)
        test_gold = [row[spec["label_field"]] for row in splits["test"]]
        test_acc = accuracy(test_gold, test_preds)
        test_hit = None
        if test_rows and isinstance(test_rows[0]["prediction"], list):
            test_hit = hit_at_3(test_gold, [row["prediction"] for row in test_rows])
        write_jsonl(output_dir / f"{args.task}.jsonl", test_rows)
        summary["n_test"] = len(splits["test"])
        summary["test_accuracy"] = test_acc
        summary["test_accuracy_percent"] = round(test_acc * 100, 2)
        summary["test_hit_at_3"] = test_hit
        summary["test_hit_at_3_percent"] = None if test_hit is None else round(test_hit * 100, 2)
        summary["truncation_rate"]["test"] = truncation_rate(
            splits["test"], tokenizer, spec, args.max_length, args.text_mode
        )

    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "labels"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()


# --- spec 012: classification head on project roles ----------------------------------------
# NLI (pair of texts), Top3 and SymptomRec (one text, top-3 by probability). Called by rumed.run;
# the legacy `main()` above stays to reproduce the PR #7 runs.

NLI_LABELS = ["contradiction", "entailment", "neutral"]


class _Rows(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def _encode_examples(tokenizer, examples, params, label2id=None) -> tuple[list[dict], float]:
    from rumed.data import example_label, example_texts

    rows, overflow = [], 0
    for ex in examples:
        texts = example_texts(ex)
        full = tokenizer(*texts, truncation=False)
        overflow += int(len(full["input_ids"]) > params["max_length"])
        row = dict(tokenizer(*texts, truncation=True, max_length=params["max_length"]))
        if label2id is not None:
            row["labels"] = label2id.get(example_label(ex), -100)  # a dev class unseen in train cannot be hit
        rows.append(row)
    return rows, overflow / max(1, len(examples))


def _labels_for(task: str, train_examples) -> list[str]:
    from rumed.data import example_label

    return list(NLI_LABELS) if task == "RuMedNLI" else sorted({example_label(e) for e in train_examples})


def _outputs(logits, id2label: dict[int, str]) -> list:
    from rumed.heads import top3_labels

    if len(id2label) > 3:
        return [top3_labels(row.tolist(), id2label) for row in logits]
    return [id2label[int(np.argmax(row))] for row in logits]


def train_classifier(task: str, cand, params: dict, train_examples, dev_examples, out_dir: Path) -> dict:
    from rumed import hf
    from rumed.data import example_label
    from rumed.heads import class_weights_inv_sqrt, select_value

    labels = _labels_for(task, train_examples)
    label2id = {label: i for i, label in enumerate(labels)}
    tokenizer = hf.load_tokenizer(cand.checkpoint, cand.revision)
    model = hf.load_model("sequence", cand.checkpoint, cand.revision, labels, params["seed"])
    train_rows, train_trunc = _encode_examples(tokenizer, train_examples, params, label2id)
    dev_rows, dev_trunc = _encode_examples(tokenizer, dev_examples, params, label2id)
    weights = None
    if params.get("class_weights", "none") == "inv-sqrt":
        weights = class_weights_inv_sqrt([example_label(e) for e in train_examples], labels)

    def select_fn(logits, gold):
        order = np.argsort(-logits, axis=-1, kind="stable")
        acc = 100.0 * float((order[:, 0] == gold).mean())
        hit3 = 100.0 * float(np.any(order[:, :3] == gold[:, None], axis=1).mean()) if logits.shape[1] > 3 else None
        return select_value(params["select_metric"], acc=acc, hit3=hit3)

    collator = DataCollatorWithPadding(tokenizer)
    stats = hf.fit(model, tokenizer, _Rows(train_rows), _Rows(dev_rows), collator, params, out_dir, select_fn,
                   class_weights=weights)
    logits = hf.predict_logits(stats["trainer"], _Rows(dev_rows), collator)
    return {**stats, "predictions": _outputs(logits, dict(enumerate(labels))),
            "notes": {"truncated_train": round(train_trunc, 4), "truncated_dev": round(dev_trunc, 4)}}


def predict_classifier(ckpt: Path, params: dict, examples) -> tuple[list, dict]:
    from rumed import hf

    model, tokenizer = hf.load_trained("sequence", ckpt)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    rows, trunc = _encode_examples(tokenizer, examples, params)
    logits = hf.predict_logits(model, _Rows(rows), DataCollatorWithPadding(tokenizer))
    return _outputs(logits, id2label), {"truncated": round(trunc, 4)}
