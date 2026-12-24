"""Score the single best DaNet checkpoint on the public test, once."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, RobertaForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rumed.data import load_split
from rumed.metrics import accuracy
from train_danet_official import MODEL_NAME, encode_pairs


def best_checkpoint(runs: Path) -> tuple[Path, dict]:
    chosen = None
    chosen_summary = None
    for summary_path in runs.glob("danet-*/summary.json"):
        summary = json.loads(summary_path.read_text())
        if summary.get("task") != "RuMedDaNet":
            continue
        if "test_accuracy" in summary:
            continue
        score = summary.get("dev_accuracy")
        if score is None:
            continue
        weights = summary_path.parent / "best.pt"
        if not weights.exists():
            continue
        if chosen is None or score > chosen_summary["dev_accuracy"]:
            chosen = weights
            chosen_summary = summary
            chosen_summary["_dir"] = str(summary_path.parent)
    if chosen is None:
        raise SystemExit("no DaNet checkpoint with dev accuracy")
    return chosen, chosen_summary


def main() -> None:
    runs = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    output_dir = runs / "danet-best-public-test"
    if (output_dir / "summary.json").exists():
        raise SystemExit(f"public test already scored: {output_dir}")
    weights, summary = best_checkpoint(runs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_split("RuMedDaNet", "test")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    input_ids, mask = encode_pairs(tokenizer, [(row["context"], row["question"]) for row in rows], 512)
    model = RobertaForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.to(device)
    model.eval()
    loader = DataLoader(TensorDataset(torch.tensor(input_ids), torch.tensor(mask)), batch_size=16)
    chunks = []
    with torch.no_grad():
        for batch in loader:
            ids, attention = (item.to(device) for item in batch)
            chunks.append(model(input_ids=ids, attention_mask=attention).logits.cpu().numpy())
    pred_ids = np.vstack(chunks).argmax(axis=1)
    id2label = {0: "нет", 1: "да"}
    preds = [id2label[int(i)] for i in pred_ids]
    gold = [row["answer"] for row in rows]
    acc = accuracy(gold, preds)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "RuMedDaNet.jsonl").open("w", encoding="utf-8") as handle:
        for row, pred in zip(rows, preds):
            handle.write(
                json.dumps({"pairID": row["pairID"], "answer": row["answer"], "prediction": pred}, ensure_ascii=False)
                + "\n"
            )
    report = {
        "task": "RuMedDaNet",
        "split": "public_test",
        "checkpoint": str(weights),
        "source_dev_accuracy_percent": summary.get("dev_accuracy_percent"),
        "source_dir": summary.get("_dir"),
        "test_accuracy": acc,
        "test_accuracy_percent": round(acc * 100, 2),
        "n_test": len(rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
