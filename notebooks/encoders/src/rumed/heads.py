"""Pure helpers shared by the encoder heads (spec 012): top-3, selection metric, class weights.

No torch here, so the logic is tested on the CPU server.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


def top3_labels(logits: Sequence[float], id2label: dict[int, str]) -> list[str]:
    """Three labels by decreasing logit; a tie goes to the smaller class index."""
    order = sorted(range(len(logits)), key=lambda i: (-float(logits[i]), i))
    return [id2label[i] for i in order[:3]]


def select_value(metric: str, *, acc: float, hit3: float | None = None, f1: float | None = None) -> float:
    """Value used to choose the epoch: the task score of Overall (research.md R5)."""
    if metric == "acc":
        return acc
    if metric == "acc+hit3":
        if hit3 is None:
            raise ValueError("acc+hit3 needs hit3")
        return (acc + hit3) / 2
    if metric == "acc+f1":
        if f1 is None:
            raise ValueError("acc+f1 needs f1")
        return (acc + f1) / 2
    raise ValueError(f"unknown select_metric {metric!r}: acc | acc+hit3 | acc+f1")


def class_weights_inv_sqrt(train_labels: Sequence[str], labels: Sequence[str]) -> list[float]:
    """1/sqrt(frequency) per class in `labels` order, normalised to mean 1; unseen classes get the max."""
    counts = Counter(train_labels)
    raw = [1 / math.sqrt(counts[c]) if counts[c] else None for c in labels]
    top = max(w for w in raw if w is not None)
    raw = [top if w is None else w for w in raw]
    mean = sum(raw) / len(raw)
    return [w / mean for w in raw]
