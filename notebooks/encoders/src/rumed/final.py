"""Open test once per chosen configuration (contracts/encoders-cli.md, FR-002a, FR-007a).

    python -m rumed.final --selection reports/encoders/selection.json [--dry-run]

Preconditions (exit 2): selection.json is committed and unchanged in the working tree. For every
planned final without `final_run_id`: load the checkpoint of the chosen seed (exit 3 if absent),
predict role `final`, `save_run(role="final")` with the same params as the tune run (same
config_hash, so a repeat is refused by save_run), `notes` = `selection_commit=<sha>`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from rumed.config import by_checkpoint, ckpt_path
from rumed.select import OVERALL_ROWS, overall_rows, write_rows

APPROACH = "encoder-ft"


class FinalError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()


def selection_commit(path: Path) -> str:
    sha = _git("log", "-1", "--format=%H", "--", str(path))
    if not sha:
        raise FinalError(2, f"{path} не закоммичен: сначала `rumed.select --write` и коммит (ADR-025)")
    if _git("status", "--porcelain", "--", str(path)):
        raise FinalError(2, f"{path} изменён после коммита {sha[:8]}: закоммитьте выбор до test")
    return sha


def planned(selection: dict) -> list[dict]:
    """Unique (task, model, group, seed) without a final, in task order."""
    seen, out = set(), []
    entries = [*selection["single_model"]["tasks"].items(), *selection["composite"]["tasks"].items()]
    for task, p in entries:
        key = (task, p["model"], p["group_hash"], p["seed"])
        if p["final_run_id"] is None and key not in seen:
            seen.add(key)
            out.append({"task": task, **p})
    return out


def _set_final(selection: dict, job: dict, run_id: str) -> None:
    for task, p in [*selection["single_model"]["tasks"].items(), *selection["composite"]["tasks"].items()]:
        if (task, p["model"], p["group_hash"], p["seed"]) == (job["task"], job["model"], job["group_hash"], job["seed"]):
            p["final_run_id"] = run_id


def run_final(selection_path: Path, ckpt_dir: Path, dry_run: bool, results_dir: Path | str = "results") -> int:
    from medbench.eval import Prediction, list_runs, save_run

    sha = selection_commit(selection_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    jobs = planned(selection)
    tune = {m.run_id: m for m in list_runs(results_dir)}
    prepared = []
    for job in jobs:
        meta = tune[job["tune_run_id"]]
        cand = by_checkpoint(job["model"])
        if cand is None:
            raise FinalError(2, f"{job['model']} нет в configs/encoders/models.yaml")
        ckpt = ckpt_path(ckpt_dir, job["task"], cand, meta.params)
        if not ckpt.is_dir():
            raise FinalError(3, f"нет чекпоинта {ckpt} ({job['task']}, seed {job['seed']}); прогон из PR #7 без "
                                "чекпоинта переобучите тем же seed: `rumed.run ... --force`")
        prepared.append((job, meta, cand, ckpt))
    print(f"выбор {sha[:8]}: новых final {len(prepared)}")
    for job, _meta, cand, ckpt in prepared:
        print(f"  {job['task']:<16} {cand.key:<20} seed {job['seed']}  {ckpt}")
    if dry_run:
        return 0

    from rumed.hf import gpu_name
    from rumed.data import load_role
    from rumed.run import predict_task

    for job, meta, cand, ckpt in prepared:
        examples = load_role(job["task"], "final")
        started = time.monotonic()
        answers, extra = predict_task(job["task"], ckpt, meta.params, examples)
        seconds = time.monotonic() - started
        preds = [Prediction(id=e.id, prediction=a) for e, a in zip(examples, answers)]
        notes = "; ".join([f"selection_commit={sha}", f"group={job['group_hash']}", f"gpu={gpu_name()}",
                           *(f"{k}={v}" for k, v in extra.items())])
        saved = save_run(job["task"], "final", preds, approach=APPROACH, model=meta.model, params=meta.params,
                         usage={"gpu_seconds": seconds}, notes=notes, results_dir=results_dir)
        _set_final(selection, job, saved.meta.run_id)
        selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{saved.meta.run_id} {saved.meta.metrics}")
    write_rows(overall_rows(selection, "final"), "final")
    print(f"обновлены {selection_path} и {OVERALL_ROWS}; затем `uv run medbench eval leaderboard`")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rumed.final")
    parser.add_argument("--selection", type=Path, default=Path("reports/encoders/selection.json"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("runs-ckpt"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        code = run_final(args.selection, args.ckpt_dir, args.dry_run)
    except FinalError as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        code = exc.code
    sys.exit(code)


if __name__ == "__main__":
    main()
