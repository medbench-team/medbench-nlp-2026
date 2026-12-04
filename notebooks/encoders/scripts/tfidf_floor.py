"""Char n-gram logistic regression floor for Top3 and SymptomRec. Dev only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rumed.data import load_split
from rumed.metrics import accuracy, hit_at_3


def run(task: str, output_dir: Path) -> None:
    train_rows = load_split(task, "train")
    dev_rows = load_split(task, "dev")
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    train_text = [row["symptoms"] for row in train_rows]
    dev_text = [row["symptoms"] for row in dev_rows]
    train_x = vectorizer.fit_transform(train_text)
    dev_x = vectorizer.transform(dev_text)
    train_y = [row["code"] for row in train_rows]
    dev_y = [row["code"] for row in dev_rows]
    clf = LogisticRegression(max_iter=200, solver="saga", C=4.0)
    clf.fit(train_x, train_y)
    scores = clf.decision_function(dev_x)
    classes = list(clf.classes_)
    order = np.argsort(-scores, axis=1)[:, :3]
    top1 = [classes[int(i)] for i in order[:, 0]]
    top3 = [[classes[int(i)] for i in row] for row in order]
    acc = accuracy(dev_y, top1)
    hit = hit_at_3(dev_y, top3)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{task}.dev.jsonl").open("w", encoding="utf-8") as handle:
        for row, pred in zip(dev_rows, top3):
            handle.write(
                json.dumps(
                    {"idx": row["idx"], "code": row["code"], "prediction": pred},
                    ensure_ascii=False,
                )
                + "\n"
            )
    summary = {
        "task": task,
        "model": "tfidf-char-3-5-logreg",
        "dev_accuracy": acc,
        "dev_accuracy_percent": round(acc * 100, 2),
        "dev_hit_at_3": hit,
        "dev_hit_at_3_percent": round(hit * 100, 2),
        "n_train": len(train_rows),
        "n_dev": len(dev_rows),
        "n_labels": len(classes),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    for task, name in (("RuMedTop3", "tfidf-top3"), ("RuMedSymptomRec", "tfidf-symptom")):
        run(task, root / name)
