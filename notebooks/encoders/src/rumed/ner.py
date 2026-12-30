"""RuMedNER head: token classification with IOB tags (spec 012, research.md R4).

The label goes to the first subtoken of each word, the other subtokens get -100. A sentence longer
than the window is cut by words into overlapping windows; each word takes its label from the window
where it is farthest from an edge. Pure functions first (tested on CPU), torch below, imported lazily.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

IGNORE = -100


# --- pure functions --------------------------------------------------------------------------

def align_labels(word_ids: list[int | None], word_labels: list[int]) -> list[int]:
    out, prev = [], None
    for wid in word_ids:
        out.append(IGNORE if wid is None or wid == prev else word_labels[wid])
        prev = wid
    return out


def decode_words(word_ids: list[int | None], token_preds: list[int], n_words: int) -> list[int | None]:
    """Prediction of each word = prediction of its first subtoken; None if the word has no subtoken."""
    out: list[int | None] = [None] * n_words
    prev = None
    for wid, pred in zip(word_ids, token_preds):
        if wid is not None and wid != prev and out[wid] is None:
            out[wid] = int(pred)
        prev = wid
    return out


def split_windows(word_token_lens: list[int], max_tokens: int, stride_words: int) -> list[tuple[int, int]]:
    """Word windows [start, end) of at most max_tokens - 2 subtokens, overlapping by stride_words."""
    budget = max_tokens - 2
    n = len(word_token_lens)
    windows, start = [], 0
    while True:
        end, used = start, 0
        while end < n and (end == start or used + word_token_lens[end] <= budget):
            used += word_token_lens[end]
            end += 1
        windows.append((start, end))
        if end >= n:
            return windows
        start = max(start + 1, end - stride_words)


def merge_windows(n_words: int, windows: list[tuple[int, int]], preds: list[list]) -> list:
    out, best = [None] * n_words, [-1] * n_words
    for (start, end), window_preds in zip(windows, preds):
        for offset, value in enumerate(window_preds):
            w = start + offset
            margin = min(w - start, end - 1 - w)
            if margin > best[w]:
                out[w], best[w] = value, margin
    return out


# --- torch -----------------------------------------------------------------------------------

def _encode(tokenizer, examples, label2id: dict[str, int] | None, params: dict[str, Any]):
    """Windows of every example: list of (example_index, (start, end), encoding, word_ids)."""
    items = []
    for idx, ex in enumerate(examples):
        words = list(ex.tokens)
        lens = [max(1, len(tokenizer(w, add_special_tokens=False)["input_ids"])) for w in words]
        for start, end in split_windows(lens, params["max_length"], params["ner_stride_words"]):
            enc = tokenizer(words[start:end], is_split_into_words=True, truncation=True,
                            max_length=params["max_length"])
            word_ids = enc.word_ids()
            row = {k: v for k, v in enc.items()}
            if label2id is not None:
                row["labels"] = align_labels(word_ids, [label2id[t] for t in ex.tags[start:end]])
            items.append((idx, (start, end), row, word_ids))
    return items


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def _labels() -> list[str]:
    from medbench.data.schemas import NER_TAGS

    return ["O"] + sorted(t for t in NER_TAGS if t != "O")


def _decode(logits, items, n_examples: int, n_words: list[int], id2label: dict[int, str]):
    import numpy as np

    per_example: dict[int, tuple[list, list]] = {i: ([], []) for i in range(n_examples)}
    missing = 0
    for (idx, window, _row, word_ids), row_logits in zip(items, logits):
        token_preds = np.argmax(row_logits[: len(word_ids)], axis=-1).tolist()
        words = decode_words(word_ids, token_preds, window[1] - window[0])
        missing += sum(w is None for w in words)
        per_example[idx][0].append(window)
        per_example[idx][1].append(["O" if w is None else id2label[w] for w in words])
    tags = [merge_windows(n_words[i], *per_example[i]) for i in range(n_examples)]
    return tags, missing


def train(cand, params: dict[str, Any], train_examples, dev_examples, out_dir: Path) -> dict[str, Any]:
    import numpy as np
    from transformers import DataCollatorForTokenClassification

    from medbench.eval.metrics import ner_f1, ner_token_accuracy
    from rumed import hf
    from rumed.heads import select_value

    labels = _labels()
    label2id = {t: i for i, t in enumerate(labels)}
    tokenizer = hf.load_tokenizer(cand.checkpoint, cand.revision, cand.add_prefix_space)
    model = hf.load_model("token", cand.checkpoint, cand.revision, labels, params["seed"])
    train_items = _encode(tokenizer, train_examples, label2id, params)
    dev_items = _encode(tokenizer, dev_examples, label2id, params)
    collator = DataCollatorForTokenClassification(tokenizer)

    def select_fn(logits, label_ids):
        gold, pred = [], []
        for row_logits, row_labels in zip(logits, label_ids):
            keep = row_labels != IGNORE
            gold.append([labels[i] for i in row_labels[keep]])
            pred.append([labels[i] for i in np.argmax(row_logits, axis=-1)[keep]])
        return select_value(params["select_metric"], acc=ner_token_accuracy(gold, pred), f1=ner_f1(gold, pred))

    stats = hf.fit(model, tokenizer, _Rows([r for *_, r, _ in train_items]), _Rows([r for *_, r, _ in dev_items]),
                   collator, params, out_dir, select_fn)
    dev_tags, missing = _predict_items(stats["trainer"], dev_items, dev_examples, collator, labels)
    split = sum(1 for i in range(len(dev_examples)) if sum(1 for it in dev_items if it[0] == i) > 1)
    return {**stats, "predictions": dev_tags,
            "notes": {"windows_split_share": round(split / len(dev_examples), 4), "missing_words": missing}}


def _predict_items(model_or_trainer, items, examples, collator, labels):
    from rumed import hf

    logits = hf.predict_logits(model_or_trainer, _Rows([r for *_, r, _ in items]), collator)
    return _decode(logits, items, len(examples), [len(e.tokens) for e in examples], dict(enumerate(labels)))


def predict(ckpt: Path, params: dict[str, Any], examples) -> tuple[list[list[str]], dict[str, Any]]:
    from transformers import DataCollatorForTokenClassification

    from rumed import hf

    model, tokenizer = hf.load_trained("token", ckpt)
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    items = _encode(tokenizer, examples, None, params)
    tags, missing = _predict_items(model, items, examples, DataCollatorForTokenClassification(tokenizer), labels)
    return tags, {"missing_words": missing}
