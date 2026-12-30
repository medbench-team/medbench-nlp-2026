"""Spec 012 (T020): top-3 from logits and the selection metric. No torch."""

import pytest

from medbench.eval.metrics import TaskMetrics, accuracy, hit_at_3
from rumed.heads import class_weights_inv_sqrt, select_value, top3_labels


def test_top3_order_and_ties():
    id2label = {0: "A", 1: "B", 2: "C", 3: "D"}
    assert top3_labels([0.1, 0.9, 0.5, 0.2], id2label) == ["B", "C", "D"]
    assert top3_labels([1.0, 1.0, 1.0, 0.0], id2label) == ["A", "B", "C"]  # tie → smaller index


def test_select_value_matches_overall_score():
    gold = ["A", "B", "C", "D"]
    top3 = [["A", "x", "y"], ["x", "B", "y"], ["x", "y", "z"], ["D", "x", "y"]]
    acc, hit = accuracy(gold, [t[0] for t in top3]), hit_at_3(gold, top3)
    assert select_value("acc+hit3", acc=acc, hit3=hit) == pytest.approx(TaskMetrics(acc=acc, hit3=hit).score)
    assert select_value("acc", acc=acc) == acc
    assert select_value("acc+f1", acc=80.0, f1=60.0) == 70.0
    with pytest.raises(ValueError):
        select_value("loss", acc=1.0)


def test_inv_sqrt_weights():
    w = class_weights_inv_sqrt(["a", "a", "a", "a", "b"], ["a", "b"])
    assert w[1] == pytest.approx(2 * w[0])
    assert sum(w) / len(w) == pytest.approx(1.0)
