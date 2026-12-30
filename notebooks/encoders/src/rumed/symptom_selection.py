"""Development selection and one locked evaluation for 014."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from medbench.eval import Prediction, config_hash, list_runs, load_run, save_run
from rumed.config import by_checkpoint
from rumed.data import load_role
from rumed.registry import task_score
from rumed.symptom import APPROACH, ROOT, TASK

LOCK = Path("reports/encoders/symptom014-selection.json")
BLEND = "symptom-blend"


def logits(run, examples, labels):
    import torch
    from rumed import cloze, hf
    from rumed.train import _encode_examples

    path = ROOT / run.config_hash[:12]
    p = run.params
    if p["recipe"] == "cloze":
        from safetensors.torch import load_file
        tok = hf.load_tokenizer(run.model, p["revision"])
        cand = by_checkpoint(run.model)
        assert cand.revision == p["revision"]
        model = cloze.build(cand, p, labels, tok)
        model.load_state_dict(load_file(path / "gap.safetensors"))
        rows = [cloze.encode(e.text, tok, p["max_length"], p.get("at_end", False)) for e in examples]
        return cloze.infer(model, tok, rows, p)

    from transformers import DataCollatorWithPadding
    model, tok = hf.load_trained("sequence", path)
    assert model.config.id2label == dict(enumerate(labels))
    rows, _ = _encode_examples(tok, examples, p)
    collate = DataCollatorWithPadding(tok)
    model.cuda().eval()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=p["mixed_bf16"]):
        for j in range(0, len(rows), 32):
            out.append(model(**collate(rows[j:j+32]).to("cuda")).logits.float().cpu().numpy())
    return np.concatenate(out)


def probabilities(values):
    z = np.exp(values.astype(float) - values.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def predictions(values, examples, labels):
    from rumed.train import _outputs
    outputs = _outputs(values, dict(enumerate(labels)))
    return [Prediction(id=e.id, prediction=y) for e, y in zip(examples, outputs, strict=True)]


def groups(ranked):
    seen = set()
    pools = [ranked] + [[r for r in ranked if r.params["recipe"] == recipe]
                        for recipe in ("full", "cloze", "lora")]
    # Compare averaging seeds of the same recipe with averaging across models.
    recipes = {}
    for run in ranked:
        key = (run.model, json.dumps({k: v for k, v in run.params.items() if k != "seed"}, sort_keys=True))
        recipes.setdefault(key, []).append(run)
    for pool in pools + list(recipes.values()):
        for n in (2, 3, 5, len(pool)):
            ids = tuple(r.run_id for r in pool[:n])
            if len(ids) > 1 and ids not in seen:
                seen.add(ids)
                yield ids


def select(runs, labels, freeze):
    examples = load_role(TASK, "tune")
    ranked = sorted((r for r in runs if r.role == "tune" and r.approach == APPROACH),
                    key=lambda r: (-task_score(r), r.run_id))
    probs = {}
    choices = []
    for r in ranked:
        cache = ROOT / r.config_hash[:12] / "dev.npy"
        values = np.load(cache) if cache.exists() else logits(r, examples, labels)
        saved = load_run(Path("results/runs") / r.run_id)
        matches = sum(a.prediction == b.prediction and a.id == b.id for a, b in zip(
            predictions(values, examples, labels), saved.predictions, strict=True))
        print(r.notes, matches, task_score(r))
        if matches != len(examples):
            raise ValueError(r.run_id)
        if not cache.exists():
            np.save(cache, values)
        probs[r.run_id] = probabilities(values)
        choices.append((r, (r.run_id,)))
    if not freeze:
        return
    for ids in groups(ranked):
        params = dict(members=list(ids), method="mean_probabilities")
        model = "SymptomRec ensemble"
        digest = config_hash(BLEND, model, params)
        meta = next((r for r in runs if r.role == "tune" and r.config_hash == digest), None)
        if meta is None:
            mean = np.mean([probs[i] for i in ids], axis=0)
            meta = save_run(TASK, "tune", predictions(mean, examples, labels),
                            approach=BLEND, model=model, params=params).meta
        choices.append((meta, ids))
    winner, members = min(choices, key=lambda pair: (-task_score(pair[0]), len(pair[1])))
    record = dict(tune=winner.run_id, members=members, config_hash=winner.config_hash,
                  scores={r.run_id: task_score(r) for r, _ in choices})
    print(record)
    with LOCK.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


def final(runs, labels):
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", LOCK], text=True).strip()
    if not commit or subprocess.check_output(["git", "show", f"{commit}:{LOCK}"]) != LOCK.read_bytes():
        raise ValueError("Commit the selection first")
    record = json.loads(LOCK.read_text())
    index = {r.run_id: r for r in runs}
    winner = index[record["tune"]]
    ids = record["members"]
    assert winner.role == "tune" and winner.config_hash == record["config_hash"]
    assert ids == winner.params.get("members", [winner.run_id])
    if any(r.role == "final" and r.approach in (APPROACH, BLEND) for r in runs):
        raise ValueError("Final already exists")
    examples = load_role(TASK, "final")
    mean = np.mean([probabilities(logits(index[i], examples, labels)) for i in ids], axis=0)
    result = save_run(TASK, "final", predictions(mean, examples, labels), approach=winner.approach,
                      model=winner.model, params=winner.params, notes=f"selection_commit={commit}")
    print(result.meta.run_id, result.meta.metrics, task_score(result.meta))


if __name__ == "__main__":
    runs = [r for r in list_runs() if r.task == TASK]
    labels = sorted({e.label for e in load_role(TASK, "train")})
    if sys.argv[1] == "final":
        final(runs, labels)
    elif sys.argv[1] in ("check", "select") and not LOCK.exists():
        select(runs, labels, sys.argv[1] == "select")
    else:
        sys.exit("Expected check/select before lock or final after lock")
