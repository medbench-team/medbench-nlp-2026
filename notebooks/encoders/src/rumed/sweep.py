"""A batch of encoder runs with a GPU budget (contracts/encoders-cli.md, FR-022).

    python -m rumed.sweep --task all --models short --stage a [--dry-run]

Stage a: the task grid on seed 128. Stage b: the best stage-a configuration of each pair on seeds
42 and 7. Stage select-extended: RuMedNLI, seed 128, lr of the best short-list model of the same size.
Tasks run NLI first (DaNet needs the NLI checkpoint of the same seed). Before every run the spent GPU
hours are printed; at 80% of the budget the sweep stops and prints what to cut.

Each run is a separate `python -m rumed.run` process: GPU memory, CUDA context and Python objects of
one run are released by the OS before the next starts, and a crash of one run does not stop the sweep.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rumed.config import (
    TASK_ORDER,
    TASKS,
    Candidate,
    grid_points,
    load_models,
    load_task_config,
    select_models,
)

# Minutes per run on one H100, fp32 (PR #7 timings, research.md R8).
MINUTES = {
    ("RuMedNLI", "base"): 8, ("RuMedNLI", "large"): 20,
    ("RuMedDaNet", "base"): 8, ("RuMedDaNet", "large"): 15,
    ("RuMedTop3", "base"): 4, ("RuMedTop3", "large"): 8,
    ("RuMedSymptomRec", "base"): 3, ("RuMedSymptomRec", "large"): 6,
    ("RuMedNER", "base"): 4, ("RuMedNER", "large"): 8,
}
CUT_ORDER = (
    "1) задачи сверх NLI у моделей расширенного списка, прошедших отбор;",
    "2) seed вне конфигураций, претендующих на финал;",
    "финалы и NER не урезаются (FR-022).",
)


@dataclass
class Job:
    task: str
    cand: Candidate
    seed: int
    overrides: dict[str, Any] = field(default_factory=dict)

    @property
    def minutes(self) -> int:
        return MINUTES[(self.task, self.cand.size)]

    def label(self) -> str:
        sets = " ".join(f"{k}={v}" for k, v in sorted(self.overrides.items()))
        return f"{self.task:<16} {self.cand.key:<20} seed {self.seed:<4} {sets}"


def job_argv(job: Job, ckpt_dir: Path) -> list[str]:
    """Command line of one run; `--set` values are read back by `rumed.config.parse_set`."""
    argv = [sys.executable, "-m", "rumed.run", "--task", job.task, "--model", job.cand.key,
            "--seed", str(job.seed), "--ckpt-dir", str(ckpt_dir)]
    if job.overrides:
        argv += ["--set", *(f"{k}={v}" for k, v in sorted(job.overrides.items()))]
    return argv


def _grid_keys(task: str, size: str) -> list[str]:
    return sorted(load_task_config(task).grid[size])


def stage_a(tasks: list[str], models: list[Candidate]) -> list[Job]:
    jobs = []
    for task in tasks:
        tc = load_task_config(task)
        for cand in models:
            keys = _grid_keys(task, cand.size)
            for point in grid_points(tc, cand.size):
                for seed in tc.seeds.stage_a:
                    jobs.append(Job(task, cand, seed, {k: point[k] for k in keys}))
    return jobs


def best_group(task: str, cand: Candidate, groups):
    mine = [g for g in groups if g.task == task and g.model == cand.checkpoint and g.tune]
    return max(mine, key=lambda g: (g.mean, -g.std, g.group)) if mine else None


def stage_b(tasks: list[str], models: list[Candidate], groups) -> tuple[list[Job], list[str]]:
    jobs, missing = [], []
    for task in tasks:
        tc = load_task_config(task)
        for cand in models:
            g = best_group(task, cand, groups)
            if g is None:
                missing.append(f"{task} {cand.key}: нет стадии A")
                continue
            keys = _grid_keys(task, cand.size) + (["encoder_init"] if task == "RuMedDaNet" else [])
            overrides = {k: g.params[k] for k in keys if k in g.params}
            for seed in tc.seeds.stage_b:
                if seed not in g.tune:
                    jobs.append(Job(task, cand, seed, overrides))
    return jobs, missing


def select_extended(models: list[Candidate], groups, all_models: list[Candidate]) -> tuple[list[Job], list[str]]:
    jobs, missing = [], []
    tc = load_task_config("RuMedNLI")
    for cand in models:
        short_same = [c for c in all_models if c.list == "short" and c.size == cand.size]
        best = [g for c in short_same if (g := best_group("RuMedNLI", c, groups))]
        if not best:
            missing.append(f"RuMedNLI: нет стадии A у короткого списка размера {cand.size}")
            continue
        lr = max(best, key=lambda g: (g.mean, -g.std)).params["lr"]
        jobs.append(Job("RuMedNLI", cand, tc.seeds.stage_a[0], {"lr": lr}))
    return jobs, missing


def plan(task: str, models_spec: str, stage: str, results_dir: Path | str = "results") -> tuple[list[Job], list[str]]:
    from rumed.registry import seed_groups

    all_models = load_models()
    models = select_models(models_spec, all_models)
    tasks = list(TASK_ORDER) if task == "all" else [task]
    groups = seed_groups(results_dir)
    if stage == "a":
        return stage_a(tasks, models), []
    if stage == "b":
        return stage_b(tasks, models, groups)
    return select_extended(models, groups, all_models)


def spent_hours(results_dir: Path | str = "results") -> float:
    from rumed.registry import gpu_hours

    return sum(gpu_hours(results_dir).values())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rumed.sweep")
    parser.add_argument("--task", default="all", choices=("all", *TASKS))
    parser.add_argument("--models", default="short", help="short | extended | passed | key,key")
    parser.add_argument("--stage", required=True, choices=("a", "b", "select-extended"))
    parser.add_argument("--budget-hours", type=float, default=40.0)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("runs-ckpt"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    jobs, missing = plan(args.task, args.models, args.stage)
    for line in missing:
        print(f"пропуск: {line}")
    total = sum(j.minutes for j in jobs) / 60
    print(f"план: {len(jobs)} прогонов, ≈ {total:.1f} GPU-ч (H100); потрачено {spent_hours():.1f} из {args.budget_hours}")
    if args.dry_run:
        from rumed.config import group_hash, point_for, run_params
        from rumed.registry import has_seed

        for job in jobs:
            mark = ""
            if not (job.task == "RuMedDaNet" and "encoder_init" not in job.overrides):
                params = run_params(point_for(job.task, job.cand, job.overrides), job.seed, job.cand)
                found = has_seed(job.task, job.cand.checkpoint, group_hash(job.task, job.cand.checkpoint, params),
                                 job.seed)
                mark = f"  уже есть {found.run_id}" if found else f"  group {group_hash(job.task, job.cand.checkpoint, params)[:8]}"
            print(f"  {job.label()} ~{job.minutes} мин{mark}")
        return

    failed = []
    for i, job in enumerate(jobs, 1):
        spent = spent_hours()
        if spent >= 0.8 * args.budget_hours:
            print(f"стоп: потрачено {spent:.1f} GPU-ч из {args.budget_hours} (80%). Что урезать:")
            print("\n".join(CUT_ORDER))
            break
        print(f"[{i}/{len(jobs)}] {job.label()} (потрачено {spent:.1f} GPU-ч)", flush=True)
        try:
            code = subprocess.run(job_argv(job, args.ckpt_dir), check=False).returncode
        except KeyboardInterrupt:
            print("прервано: текущий прогон остановлен, остальные не запускались", file=sys.stderr)
            sys.exit(130)
        if code != 0:
            failed.append(f"{job.label()} → код {code}")
    if failed:
        print("не сошлись или упали:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
