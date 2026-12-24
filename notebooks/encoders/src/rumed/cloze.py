"""Train a symptom classifier at the estimated gap, starting with a masked LM."""
import math
import re
import time
from collections import Counter

import numpy as np


def split_gap(text):
    """Estimate the removed span using whitespace only. No labels or record IDs."""
    text = text.strip()
    if text.startswith((",", ".", ";", ")", ":")):
        return "", text
    gap = re.search(r"\s{2,}|\s+(?=[,.;:)])", text)
    if gap:
        return text[:gap.start()], text[gap.end():]
    if text.endswith((",", "-", ":", ";", " и", " на", " в")):
        return text, ""
    if text.startswith(("в ", "при ", "с ", "и ", "(", "по ")):
        return "", text
    return text, ""


def encode(text, tok, length, at_end=False):
    left, right = (text, "") if at_end else split_gap(text)
    a = tok.encode(left, add_special_tokens=False)
    b = tok.encode(" " + right if right and right[0].isalnum() else right, add_special_tokens=False)
    space = length - 3
    before = min(len(a), max(space // 2, space - len(b)))
    ids = [tok.cls_token_id] + a[len(a)-before:] + [tok.mask_token_id] + b[:space-before] + [tok.sep_token_id]
    return ids, before + 1


def batches(rows, size, pad, shuffle=False):
    import torch

    order = torch.randperm(len(rows)).tolist() if shuffle else list(range(len(rows)))
    for start in range(0, len(order), size):
        indices = order[start:start+size]
        texts, positions = zip(*(rows[i] for i in indices))
        width = math.ceil(max(map(len, texts)) / 8) * 8
        ids = torch.tensor([t + [pad] * (width-len(t)) for t in texts], device="cuda")
        yield ids, torch.tensor(positions, device="cuda"), indices


def build(cand, params, labels, tok):
    import torch
    from torch import nn
    from transformers import AutoModelForMaskedLM

    class GapModel(nn.Module):
        def __init__(self, mlm):
            super().__init__()
            self.encoder = mlm.base_model
            self.transform = nn.Sequential(mlm.lm_head.dense, nn.GELU(), mlm.lm_head.layer_norm)
            self.dropout = nn.Dropout(0.1)
            self.out = nn.Linear(mlm.config.hidden_size, len(labels))
            # Keep the original vocabulary frozen during initialisation only.
            pieces = [tok.encode(" " + label, add_special_tokens=False) for label in labels]
            count = Counter(t for seq in pieces for t in set(seq))
            with torch.no_grad():
                emb = mlm.get_output_embeddings().weight
                vectors = []
                for seq in pieces:
                    weights = torch.tensor([math.log((1 + len(labels)) / count[t]) for t in seq])
                    vectors.append((emb[seq] * weights[:, None]).sum(0) / weights.sum())
                vectors = torch.stack(vectors)
                vectors -= vectors.mean(0)
                self.out.weight.copy_(nn.functional.normalize(vectors) * params["init_norm"])
                self.out.bias.zero_()

        def forward(self, ids, positions):
            mask = ids.ne(tok.pad_token_id)
            states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            h = states[torch.arange(len(ids), device=ids.device), positions]
            return self.out(self.dropout(self.transform(h)))

    model = AutoModelForMaskedLM.from_pretrained(cand.checkpoint, revision=cand.revision, dtype=torch.float32)
    return GapModel(model).cuda()


def infer(model, tok, rows, params):
    import torch

    model.eval()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=params["mixed_bf16"]):
        for ids, pos, _ in batches(rows, 32, tok.pad_token_id):
            out.append(model(ids, pos).float().cpu().numpy())
    return np.concatenate(out)


def fit(cand, params, train, dev, dest):
    import torch
    from safetensors.torch import save_file
    from transformers import get_cosine_schedule_with_warmup, set_seed
    from rumed import hf
    from rumed.heads import class_weights_inv_sqrt
    from rumed.train import _outputs

    set_seed(params["seed"])
    labels = sorted({e.label for e in train})
    ids_by_label = {label: i for i, label in enumerate(labels)}
    tok = hf.load_tokenizer(cand.checkpoint, cand.revision)
    model = build(cand, params, labels, tok)
    inputs, valid = [[encode(e.text, tok, params["max_length"], params.get("at_end", False)) for e in group] for group in (train, dev)]
    targets = torch.tensor([ids_by_label[e.label] for e in train], device="cuda")
    gold = np.array([ids_by_label.get(e.label, -1) for e in dev])
    weights = None
    if params["class_weights"] == "inv-sqrt":
        weights = torch.tensor(class_weights_inv_sqrt([e.label for e in train], labels), device="cuda")
    batch = params["batch_size"]
    steps = math.ceil(len(train) / batch) * params["epochs"]
    opt = torch.optim.AdamW([{"params": model.encoder.parameters()}, {"params": model.transform.parameters()},
                            {"params": model.out.parameters(), "lr": params["head_lr"]}],
                           lr=params["lr"], weight_decay=params["weight_decay"], fused=True)
    sched = get_cosine_schedule_with_warmup(opt, int(steps * params["warmup_ratio"]), steps)
    best, best_epoch = -1, 0
    started = time.monotonic()
    for epoch in range(1, params["epochs"] + 1):
        model.train()
        for ids, pos, indices in batches(inputs, batch, tok.pad_token_id, shuffle=True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=params["mixed_bf16"]):
                loss = torch.nn.functional.cross_entropy(model(ids, pos).float(), targets[indices], weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
        logits = infer(model, tok, valid, params)
        hits = np.argsort(-logits, axis=1, kind="stable")[:, :3] == gold[:, None]
        score = 50 * (hits[:, 0].mean() + hits.any(axis=1).mean())
        print("epoch", epoch, "dev", round(score, 3), flush=True)
        if score > best:
            best, best_epoch = score, epoch
            save_file(model.state_dict(), dest / "gap.safetensors")
            np.save(dest / "dev.npy", logits)
        elif epoch - best_epoch >= params["patience"]:
            break
    return dict(best_epoch=best_epoch, gpu_seconds=time.monotonic()-started,
                predictions=_outputs(np.load(dest / "dev.npy"), dict(enumerate(labels))))
