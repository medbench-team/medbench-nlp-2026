"""Synthetic encoder runs for spec-012 tests: real save_run into tmp_path on the fixture data."""

from medbench.data import get_role
from medbench.eval import Prediction, save_run

LABELS = {"RuMedNLI": ["entailment", "contradiction", "neutral"], "RuMedDaNet": ["да", "нет"]}


def preds_with_hits(task, role, config, n_right):
    """Predictions where the first `n_right` examples are right and the rest wrong."""
    out = []
    for i, e in enumerate(get_role(task, role, config)):
        if task == "RuMedNER":
            tags = list(e.tags) if i < n_right else ["O"] * len(e.tags)
            out.append(Prediction(id=e.id, prediction=tags))
        elif task in ("RuMedTop3", "RuMedSymptomRec"):
            first = e.label if i < n_right else "ZZZ"
            out.append(Prediction(id=e.id, prediction=[first, "YYY", "XXX"]))
        else:
            wrong = next(lbl for lbl in LABELS[task] if lbl != e.label)
            out.append(Prediction(id=e.id, prediction=e.label if i < n_right else wrong))
    return out


def add_run(config, results_dir, task, model, group, seed, n_right, role="tune", lr=3e-5, epoch=3, gpu_seconds=60.0):
    params = {"recipe": "hf-trainer", "lr": lr, "group_tag": group, "seed": seed}
    return save_run(task, role, preds_with_hits(task, role, config, n_right), approach="encoder-ft", model=model,
                    params=params, usage={"gpu_seconds": gpu_seconds}, notes=f"group={group}; best_epoch={epoch}",
                    config=config, results_dir=results_dir)
