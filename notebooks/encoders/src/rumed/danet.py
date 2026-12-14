"""RuMedDaNet head: the training loop of the published RuBioRoBERTa notebook (PR #7, research R2),
generalised to any encoder and to project roles (spec 012).

Input: context tokens (≤ context_share of the window) + question tokens, the notebook's layout;
loss BCE over one-hot, OneCycle, fixed epochs, the best epoch by dev accuracy. The encoder starts
from the NLI checkpoint of the same model and seed (`encoder_init: nli:<group8>`).
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

LABELS = ["нет", "да"]


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_pairs(tokenizer, pairs: list[tuple[str, str]], max_len: int, context_share: float):
    """The notebook's encoding: no special tokens, a " " token before each part, pad with 0."""
    import numpy as np

    text1_max = int(max_len * context_share)
    ids_all, masks, truncated = [], [], 0
    for context, question in pairs:
        premise = [" "] + tokenizer.tokenize(context)
        truncated += int(len(premise) > text1_max)
        premise = premise[:text1_max]
        question_tokens = ([" "] + tokenizer.tokenize(question) + [" "])[: max_len - len(premise)]
        ids = tokenizer.convert_tokens_to_ids(premise + question_tokens)
        mask = [1.0] * len(ids) + [0.0] * (max_len - len(ids))
        ids_all.append(ids + [0] * (max_len - len(ids)))
        masks.append(mask)
    return np.asarray(ids_all, dtype=np.int64), np.asarray(masks, dtype=np.float32), truncated / max(1, len(pairs))


def copy_encoder(model, nli_ckpt: Path) -> int:
    """Copy encoder tensors (base_model_prefix.*) from a fine-tuned NLI model; the head stays new."""
    from safetensors.torch import load_file

    files = sorted(Path(nli_ckpt).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {nli_ckpt}")
    prefix = model.base_model_prefix + "."
    own = model.state_dict()
    copied = 0
    for file in files:
        for key, value in load_file(str(file)).items():
            if key.startswith(prefix) and key in own and tuple(own[key].shape) == tuple(value.shape):
                own[key] = value
                copied += 1
    if copied == 0:
        raise ValueError(f"no encoder tensors with prefix {prefix!r} copied from {nli_ckpt}")
    model.load_state_dict(own)
    return copied


def _pack(tokenizer, examples, params):
    import numpy as np

    pairs = [(e.context, e.question) for e in examples]
    ids, mask, trunc = encode_pairs(tokenizer, pairs, params["max_length"], params["context_share"])
    target = np.zeros((len(examples), 2), dtype=np.float32)
    for row, e in enumerate(examples):
        if e.label is not None:
            target[row, LABELS.index(e.label)] = 1.0
    return ids, mask, target, trunc


def _logits(model, ids, mask, device, batch_size: int):
    import numpy as np
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            batch_ids = torch.tensor(ids[start:start + batch_size], device=device)
            batch_mask = torch.tensor(mask[start:start + batch_size], device=device)
            out.append(model(input_ids=batch_ids, attention_mask=batch_mask).logits.float().cpu().numpy())
    return np.vstack(out)


def train(cand, params: dict[str, Any], train_examples, dev_examples, out_dir: Path, nli_ckpt: Path) -> dict[str, Any]:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from rumed import hf

    seed = params["seed"]
    _seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = hf.load_tokenizer(cand.checkpoint, cand.revision)
    model = hf.load_model("sequence", cand.checkpoint, cand.revision, LABELS, seed)
    copied = copy_encoder(model, nli_ckpt)
    model.config.problem_type = "multi_label_classification"  # BCE over one-hot, as in the notebook
    model.to(device)

    train_ids, train_mask, train_y, train_trunc = _pack(tokenizer, train_examples, params)
    dev_ids, dev_mask, dev_y, dev_trunc = _pack(tokenizer, dev_examples, params)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.tensor(train_ids), torch.tensor(train_mask), torch.tensor(train_y)),
                        batch_size=params["batch_size"], shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=params["lr"], steps_per_epoch=len(loader),
                                                    epochs=params["epochs"])
    gold = np.argmax(dev_y, axis=1)
    best_acc, best_epoch, best_preds = -1.0, None, None
    started = time.monotonic()
    for epoch in range(params["epochs"]):
        model.train()
        for batch in loader:
            input_ids, attention_mask, labels = (item.to(device) for item in batch)
            optimizer.zero_grad(set_to_none=True)
            model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        preds = np.argmax(_logits(model, dev_ids, dev_mask, device, params["batch_size"]), axis=1)
        acc = 100.0 * float((preds == gold).mean())
        print(f"RuMedDaNet epoch {epoch} dev_acc {acc:.2f}", flush=True)
        if acc > best_acc:  # by accuracy, never by loss (PR #7, R3)
            best_acc, best_epoch, best_preds = acc, epoch + 1, preds
            model.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))
    return {"gpu_seconds": time.monotonic() - started, "best_epoch": best_epoch, "best_select": best_acc,
            "predictions": [LABELS[int(p)] for p in best_preds],
            "notes": {"encoder_tensors": copied, "truncated_train": round(train_trunc, 4),
                      "truncated_dev": round(dev_trunc, 4)}}


def predict(ckpt: Path, params: dict[str, Any], examples) -> tuple[list[str], dict[str, Any]]:
    import numpy as np
    import torch

    from rumed import hf

    model, tokenizer = hf.load_trained("sequence", ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ids, mask, _y, trunc = _pack(tokenizer, examples, params)
    preds = np.argmax(_logits(model, ids, mask, device, params["batch_size"]), axis=1)
    return [LABELS[int(p)] for p in preds], {"truncated": round(trunc, 4)}
