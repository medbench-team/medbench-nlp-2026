"""Average logits of saved DaNet checkpoints on the official dev split."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, RobertaForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rumed.data import load_split
from train_danet_official import MODEL_NAME, encode_pairs


def logits_of(path: Path, input_ids, mask, device) -> np.ndarray:
    model = RobertaForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    loader = DataLoader(TensorDataset(torch.tensor(input_ids), torch.tensor(mask)), batch_size=16)
    chunks = []
    with torch.no_grad():
        for batch in loader:
            ids, attention = (item.to(device) for item in batch)
            chunks.append(model(input_ids=ids, attention_mask=attention).logits.cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.vstack(chunks)


def main() -> None:
    paths = [Path(arg) for arg in sys.argv[1:]]
    if len(paths) < 2:
        raise SystemExit("pass at least two best.pt files")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_split("RuMedDaNet", "dev")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    input_ids, mask = encode_pairs(tokenizer, [(row["context"], row["question"]) for row in rows], 512)
    gold = np.array([0 if row["answer"] == "нет" else 1 for row in rows])
    collected = []
    for path in paths:
        scores = logits_of(path, input_ids, mask, device)
        acc = float((scores.argmax(axis=1) == gold).mean())
        print(f"{path} {acc * 100:.2f}", flush=True)
        collected.append(scores)
    mean = np.mean(collected, axis=0)
    print(f"ensemble {float((mean.argmax(axis=1) == gold).mean()) * 100:.2f}", flush=True)


if __name__ == "__main__":
    main()
