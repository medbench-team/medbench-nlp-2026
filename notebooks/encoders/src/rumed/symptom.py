"""Spec 014. SymptomRec training on the two development roles only."""
from pathlib import Path
import sys

import yaml
from medbench.eval import Prediction, config_hash, list_runs, save_run
from rumed.config import candidate
from rumed.data import load_role
from rumed.run import collapsed

TASK = "RuMedSymptomRec"
APPROACH = "symptom014"
ROOT = Path("runs-ckpt/014")


def recipe(key):
    cfg = yaml.safe_load(Path("configs/encoders/symptom014.yaml").read_text())
    p = {**cfg["defaults"], **cfg["jobs"][key]}
    c = candidate(p.pop("model"))
    return c, dict(p, revision=c.revision, data_source="roles")


def run(key):
    from rumed import hf, train
    c, p = recipe(key)
    digest = config_hash(APPROACH, c.checkpoint, p)
    if any(r.config_hash == digest and r.role == "tune" for r in list_runs()):
        print("Already done", key)
        return
    dest = ROOT / digest[:12]
    dest.mkdir(exist_ok=True, parents=True)
    tr, dev = [load_role(TASK, role) for role in ("train", "tune")]
    if p["recipe"] == "cloze":
        from rumed.cloze import fit
        result = fit(c, p, tr, dev, dest)
    else:
        result = train.train_classifier(TASK, c, p, tr, dev, dest)
    pred = result["predictions"]
    assert len(pred) == len(dev)
    bad = collapsed(TASK, pred)
    saved = save_run(TASK, "tune", [Prediction(id=e.id, prediction=y) for e, y in zip(dev, pred)],
                     model=c.checkpoint, params=p, approach=APPROACH,
                     usage={"gpu_seconds": result["gpu_seconds"], "train_examples": len(tr)},
                     notes=f"job={key}; gpu={hf.gpu_name()}; best_epoch={result['best_epoch']}; collapsed={int(bad)}")
    (dest / "summary.json").write_text(saved.meta.model_dump_json(indent=2))
    print("SAVED", key, saved.meta.run_id, saved.meta.metrics, "collapsed", bad)


if __name__ == "__main__":
    run(sys.argv[1])
