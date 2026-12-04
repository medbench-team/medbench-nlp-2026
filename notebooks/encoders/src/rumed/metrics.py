"""Metrics aligned with sb-ai-lab/MedBench code/eval.py.

Accuracy is exact match. Hit@3 is 1 when the gold label is among the
predicted labels, compared as a set, then averaged. Reported values are
fractions in [0, 1]; multiply by 100 to match the paper tables.
"""

from __future__ import annotations


def accuracy(gold: list, pred: list) -> float:
    if len(gold) != len(pred):
        raise ValueError(f"length mismatch: {len(gold)} gold vs {len(pred)} pred")
    if not gold:
        raise ValueError("empty prediction list")
    hits = sum(g == p for g, p in zip(gold, pred))
    return hits / len(gold)


def hit_at_3(gold: list, pred_rows: list[list]) -> float:
    if len(gold) != len(pred_rows):
        raise ValueError(f"length mismatch: {len(gold)} gold vs {len(pred_rows)} pred")
    if not gold:
        raise ValueError("empty prediction list")
    hits = sum(label in set(row) for label, row in zip(gold, pred_rows))
    return hits / len(gold)
