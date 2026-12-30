"""Encoder runs in the project registry, grouped by configuration (data-model.md: SeedGroup).

Runs of spec 012 carry `group=<hash8>` in `notes`; PR #7 runs join a group only when listed in
`configs/encoders/legacy_runs.yaml`. Scores are the task score used by Overall
(`TaskMetrics.score`: acc, (acc+hit3)/2 or (acc+f1)/2). No torch here.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from medbench.data import Role
from medbench.eval import RunMeta, TaskMetrics, list_runs
from medbench.eval.runs import RESULTS_DIR

from rumed.config import CONFIG_DIR, config_params

APPROACH = "encoder-ft"
_NOTE = re.compile(r"(?:^|;\s*)(\w+)=([^;]+)")


def parse_notes(notes: str | None) -> dict[str, str]:
    return {k: v.strip() for k, v in _NOTE.findall(notes or "")}


def task_score(meta: RunMeta) -> float:
    m = meta.metrics or {}
    return TaskMetrics(acc=m["acc"], hit3=m.get("hit3"), f1=m.get("f1")).score


@dataclass
class SeedGroup:
    task: str
    model: str
    group: str  # first 8 chars of group_hash
    params: dict = field(default_factory=dict)  # configuration params (no seed)
    tune: dict[int, RunMeta] = field(default_factory=dict)
    final: dict[int, RunMeta] = field(default_factory=dict)
    epochs: dict[int, int | None] = field(default_factory=dict)
    legacy: bool = False

    @property
    def scores(self) -> dict[int, float]:
        return {seed: task_score(m) for seed, m in sorted(self.tune.items())}

    @property
    def n_seeds(self) -> int:
        return len(self.tune)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.scores.values())

    @property
    def std(self) -> float:
        values = list(self.scores.values())
        return statistics.stdev(values) if len(values) > 1 else 0.0

    @property
    def mean_epochs(self) -> float:
        known = [e for e in self.epochs.values() if e is not None]
        return statistics.fmean(known) if known else float("inf")

    @property
    def best_seed(self) -> int:
        """Seed with the best dev score; a tie goes to the smaller seed (research.md R6)."""
        return min(self.scores.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    @property
    def state(self) -> str:
        if self.final:
            return "final-done"
        return "stage-b" if self.n_seeds >= 3 else "stage-a"


def load_legacy(path: Path | str = CONFIG_DIR / "legacy_runs.yaml") -> dict[str, dict]:
    path = Path(path)
    if not path.is_file():
        return {}
    rows = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return {r["run_id"]: r for r in rows}


def encoder_runs(results_dir: Path | str = RESULTS_DIR) -> list[RunMeta]:
    return [m for m in list_runs(results_dir) if m.approach == APPROACH]


def seed_groups(results_dir: Path | str = RESULTS_DIR,
                legacy_path: Path | str = CONFIG_DIR / "legacy_runs.yaml") -> list[SeedGroup]:
    legacy = load_legacy(legacy_path)
    groups: dict[tuple[str, str, str], SeedGroup] = {}
    for meta in encoder_runs(results_dir):
        notes = parse_notes(meta.notes)
        if meta.run_id in legacy:
            gh, seed, is_legacy = str(legacy[meta.run_id]["group_hash"])[:8], int(legacy[meta.run_id]["seed"]), True
        elif "group" in notes:
            gh, seed, is_legacy = notes["group"][:8], int(meta.params["seed"]), False
        else:
            continue  # PR #7 run not mapped to a configuration of this protocol
        key = (str(meta.task), meta.model, gh)
        g = groups.setdefault(key, SeedGroup(task=str(meta.task), model=meta.model, group=gh))
        g.legacy = g.legacy or is_legacy
        if is_legacy and not g.params:
            g.params = dict(legacy[meta.run_id].get("set") or {})
        if meta.role is Role.TUNE and meta.metrics:
            g.tune[seed] = meta  # latest run wins (list_runs is sorted by run_id = time)
            epoch = notes.get("best_epoch")
            g.epochs[seed] = int(epoch) if epoch and epoch.isdigit() else None
            if not is_legacy:
                g.params = config_params(meta.params)
        elif meta.role is Role.FINAL:
            g.final[seed] = meta
    return sorted(groups.values(), key=lambda g: (g.task, g.model, g.group))


def has_seed(task: str, model: str, group8: str, seed: int, results_dir: Path | str = RESULTS_DIR,
             legacy_path: Path | str = CONFIG_DIR / "legacy_runs.yaml") -> RunMeta | None:
    """The tune run of this configuration and seed, if any (spec-012 or mapped PR #7 run)."""
    for g in seed_groups(results_dir, legacy_path):
        if g.task == task and g.model == model and g.group == group8[:8] and seed in g.tune:
            return g.tune[seed]
    return None


def gpu_hours(results_dir: Path | str = RESULTS_DIR) -> dict[tuple[str, str], float]:
    """GPU hours of spec-012 runs by (model, task); PR #7 runs did not record them."""
    out: dict[tuple[str, str], float] = {}
    for meta in encoder_runs(results_dir):
        seconds = (meta.usage or {}).get("gpu_seconds")
        if seconds:
            key = (meta.model, str(meta.task))
            out[key] = out.get(key, 0.0) + float(seconds) / 3600
    return out
