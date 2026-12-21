"""Load public RuMedBench splits.

private_test files are intentionally not readable through this module.
They have no gold labels and are reserved for a single final submission.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

TASKS = {
    "RuMedNLI": {
        "pair": True,
        "text_fields": ("ru_sentence1", "ru_sentence2"),
        "label_field": "gold_label",
        "id_field": "pairID",
        "labels": ("contradiction", "entailment", "neutral"),
    },
    "RuMedDaNet": {
        "pair": True,
        "text_fields": ("context", "question"),
        "label_field": "answer",
        "id_field": "pairID",
        "labels": ("нет", "да"),
    },
    "RuMedTop3": {
        "pair": False,
        "text_fields": ("symptoms",),
        "label_field": "code",
        "id_field": "idx",
        "labels": None,
    },
    "RuMedSymptomRec": {
        "pair": False,
        "text_fields": ("symptoms",),
        "label_field": "code",
        "id_field": "idx",
        "labels": None,
    },
}

SPLITS = ("train", "dev", "test")


def benchmark_root() -> Path:
    override = os.environ.get("MEDBENCH_ROOT")
    if not override:
        raise RuntimeError(
            "Set MEDBENCH_ROOT to a MedBench checkout with data/<task>/{train,dev,test}_v1.jsonl"
        )
    return Path(override)


def split_path(task: str, split: str) -> Path:
    if task not in TASKS:
        raise KeyError(f"unknown task {task}")
    if split not in SPLITS:
        raise KeyError(f"split must be one of {SPLITS}, got {split}")
    return benchmark_root() / "data" / task / f"{split}_v1.jsonl"


def load_split(task: str, split: str) -> list[dict]:
    path = split_path(task, split)
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            spec = TASKS[task]
            missing = [key for key in (*spec["text_fields"], spec["label_field"], spec["id_field"]) if key not in record]
            if missing:
                raise KeyError(f"{path}:{line_no} missing {missing}")
            records.append(record)
    if not records:
        raise ValueError(f"{path} is empty")
    return records


def label_list(task: str, records: list[dict]) -> list[str]:
    spec = TASKS[task]
    if spec["labels"] is not None:
        return list(spec["labels"])
    found = sorted({record[spec["label_field"]] for record in records})
    return found


def summarize(task: str) -> dict:
    spec = TASKS[task]
    splits = {}
    for split in SPLITS:
        records = load_split(task, split)
        labels = [record[spec["label_field"]] for record in records]
        lengths = []
        for record in records:
            text = " ".join(str(record[field]) for field in spec["text_fields"])
            lengths.append(len(text.split()))
        lengths.sort()
        def percentile(q: float) -> int:
            idx = min(len(lengths) - 1, max(0, round(q * (len(lengths) - 1))))
            return lengths[idx]
        splits[split] = {
            "n": len(records),
            "n_labels": len(set(labels)),
            "top_labels": Counter(labels).most_common(5),
            "whitespace_tokens": {
                "p50": percentile(0.50),
                "p90": percentile(0.90),
                "p95": percentile(0.95),
                "p99": percentile(0.99),
                "max": lengths[-1],
            },
        }
    return {"task": task, "splits": splits}
