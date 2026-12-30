"""One encoder run: model × task × seed → `tune` run in results/runs (contracts/encoders-cli.md).

    python -m rumed.run --task RuMedNER --model rubert-base --seed 128 --set lr=5e-5

Data only through roles: train for training, tune for the epoch. The best checkpoint stays in
<ckpt-dir>/<task>/<model>/<group8>-s<seed>/ (outside git) for DaNet and for `rumed.final`.
Exit codes: 0 done or already there; 2 configuration error; 3 no data or checkpoint; 4 saved, but
the model collapsed to one answer; 1 a training error (with its traceback).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rumed.config import (
    TASKS,
    Candidate,
    candidate,
    ckpt_path,
    group_hash,
    parse_set,
    point_for,
    run_params,
)

APPROACH = "encoder-ft"
DEFAULT_CKPT = Path("runs-ckpt")


class RunError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def resolve_encoder_init(cand: Candidate, seed: int, ckpt_dir: Path, results_dir: Path | str = "results") -> str:
    """DaNet starts from the best NLI configuration of the same model trained on this seed.

    Configurations whose NLI checkpoint for this seed is on disk come first: PR #7 runs have no
    checkpoint here. If none has one, the best overall is named — enough to find an already mapped
    DaNet run (PR #7); training it would then stop with exit 3.
    """
    from rumed.registry import seed_groups

    options = [g for g in seed_groups(results_dir)
               if g.task == "RuMedNLI" and g.model == cand.checkpoint and seed in g.tune]
    if not options:
        raise RunError(3, f"нет NLI-прогона {cand.key} seed {seed}: сначала обучите NLI")
    on_disk = [g for g in options if (Path(ckpt_dir) / "RuMedNLI" / cand.key / f"{g.group}-s{seed}").is_dir()]
    best = max(on_disk or options, key=lambda g: (g.mean, -g.std, g.group))
    return f"nli:{best.group}"


def nli_ckpt_for(cand: Candidate, params: dict[str, Any], ckpt_dir: Path) -> Path:
    group = str(params["encoder_init"]).split(":", 1)[1]
    return Path(ckpt_dir) / "RuMedNLI" / cand.key / f"{group}-s{params['seed']}"


def build_params(task: str, cand: Candidate, seed: int, overrides: dict[str, Any], ckpt_dir: Path,
                 results_dir: Path | str = "results") -> dict[str, Any]:
    point = point_for(task, cand, overrides)
    if task == "RuMedDaNet" and point.get("encoder_init") == "nli":
        point["encoder_init"] = resolve_encoder_init(cand, seed, ckpt_dir, results_dir)
    return run_params(point, seed, cand)


def existing_run(task: str, role: str, checkpoint: str, params: dict[str, Any], results_dir: Path | str = "results"):
    from medbench.eval import config_hash, list_runs

    chash = config_hash(APPROACH, checkpoint, params)
    for meta in list_runs(results_dir):
        if str(meta.task) == task and meta.role.value == role and meta.config_hash == chash:
            return meta
    return None


def train_task(task: str, cand: Candidate, params: dict[str, Any], train_ex, dev_ex, out_dir: Path, ckpt_dir: Path):
    if task == "RuMedNER":
        from rumed import ner

        return ner.train(cand, params, train_ex, dev_ex, out_dir)
    if task == "RuMedDaNet":
        from rumed import danet

        nli = nli_ckpt_for(cand, params, ckpt_dir)
        if not nli.is_dir():
            raise RunError(3, f"нет NLI-чекпоинта {nli}")
        return danet.train(cand, params, train_ex, dev_ex, out_dir, nli)
    from rumed import train as cls

    return cls.train_classifier(task, cand, params, train_ex, dev_ex, out_dir)


def predict_task(task: str, ckpt: Path, params: dict[str, Any], examples) -> tuple[list, dict[str, Any]]:
    if task == "RuMedNER":
        from rumed import ner

        return ner.predict(ckpt, params, examples)
    if task == "RuMedDaNet":
        from rumed import danet

        return danet.predict(ckpt, params, examples)
    from rumed import train as cls

    return cls.predict_classifier(ckpt, params, examples)


def collapsed(task: str, predictions: list) -> bool:
    """One answer for every example (top-1 for Top3/SymptomRec, all-`O` for NER)."""
    if task == "RuMedNER":
        return all(tag == "O" for tags in predictions for tag in tags)
    if task in ("RuMedTop3", "RuMedSymptomRec"):
        return len({p[0] for p in predictions}) <= 1
    return len(set(predictions)) <= 1


def notes_text(group: str, extra: dict[str, Any]) -> str:
    return "; ".join([f"group={group}"] + [f"{k}={v}" for k, v in extra.items() if v is not None])


def run(task: str, model_key: str, seed: int, overrides: dict[str, Any], ckpt_dir: Path = DEFAULT_CKPT,
        dry_run: bool = False, force: bool = False, results_dir: Path | str = "results") -> int:
    from medbench.eval import Prediction, save_run

    from rumed.data import load_role

    try:
        cand = candidate(model_key)
        params = build_params(task, cand, seed, overrides, ckpt_dir, results_dir)
    except (KeyError, ValueError) as exc:  # only configuration errors; training errors keep their traceback
        raise RunError(2, f"ошибка конфигурации: {exc}") from exc
    gh = group_hash(task, cand.checkpoint, params)[:8]
    out_dir = ckpt_path(ckpt_dir, task, cand, params)
    from rumed.registry import has_seed

    found = existing_run(task, "tune", cand.checkpoint, params, results_dir) or \
        has_seed(task, cand.checkpoint, gh, seed, results_dir)
    if found and not force:
        print(f"уже есть {found.run_id}")
        return 0
    if dry_run:
        print(json.dumps({"task": task, "model": cand.checkpoint, "group": gh, "ckpt": str(out_dir),
                          "params": params}, ensure_ascii=False, indent=2))
        return 0
    train_ex, dev_ex = load_role(task, "train"), load_role(task, "tune")
    out_dir.mkdir(parents=True, exist_ok=True)
    from rumed import hf

    result = train_task(task, cand, params, train_ex, dev_ex, out_dir, ckpt_dir)
    preds = [Prediction(id=e.id, prediction=p) for e, p in zip(dev_ex, result["predictions"])]
    bad = collapsed(task, result["predictions"])
    extra = {"best_epoch": result.get("best_epoch"), "gpu": hf.gpu_name().replace(";", ","),
             **result.get("notes", {}), "collapsed": 1 if bad else None}
    saved = save_run(task, "tune", preds, approach=APPROACH, model=cand.checkpoint, params=params,
                     usage={"gpu_seconds": float(result["gpu_seconds"]), "train_examples": float(len(train_ex))},
                     notes=notes_text(gh, extra), results_dir=results_dir)
    (out_dir / "summary.json").write_text(json.dumps(
        {"run_id": saved.meta.run_id, "metrics": saved.meta.metrics, "params": params, **extra},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{saved.meta.run_id} {saved.meta.metrics}")
    return 4 if bad else 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rumed.run")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", required=True, help="key from configs/encoders/models.yaml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        overrides = parse_set(args.set)
    except ValueError as exc:
        print(f"ошибка конфигурации: {exc}", file=sys.stderr)
        sys.exit(2)
    try:
        code = run(args.task, args.model, args.seed, overrides, args.ckpt_dir, args.dry_run, args.force)
    except RunError as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        code = exc.code
    sys.exit(code)


if __name__ == "__main__":
    main()
