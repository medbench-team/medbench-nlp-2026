"""Encoder candidates, task recipes and configuration identity (spec 012, data-model.md).

A configuration is the run params without the seed; its `group_hash` ties together the seeds of
one configuration. The run's own `config_hash` (spec 002) is computed by `save_run` from the full
params including the seed, so `tune` and `final` of one seed share it.

No torch here: this module is imported by the CPU-side commands and tests.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONFIG_DIR = Path("configs/encoders")
TASKS = ("RuMedNLI", "RuMedDaNet", "RuMedNER", "RuMedTop3", "RuMedSymptomRec")
# NLI first: the DaNet recipe starts from the NLI checkpoint of the same model and seed.
TASK_ORDER = ("RuMedNLI", "RuMedDaNet", "RuMedTop3", "RuMedSymptomRec", "RuMedNER")
NOT_CONFIG = {"seed"}


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-z0-9-]+$")
    checkpoint: str = Field(min_length=3)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    group: Literal["medical", "russian", "modernbert"]
    size: Literal["base", "large"]
    list: Literal["short", "extended"]
    add_prefix_space: bool = False
    status: Literal["active", "passed", "stopped", "skipped"] = "active"
    note: str | None = None


class Seeds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage_a: list[int] = Field(min_length=1)
    stage_b: list[int] = Field(min_length=1)


class TaskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: Literal["RuMedNLI", "RuMedDaNet", "RuMedNER", "RuMedTop3", "RuMedSymptomRec"]
    recipe: Literal["hf-trainer", "official-notebook", "token-cls"]
    defaults: dict[str, Any]
    grid: dict[Literal["base", "large"], dict[str, list[Any]]]
    seeds: Seeds

    @model_validator(mode="after")
    def _grid_complete(self) -> "TaskConfig":
        for size in ("base", "large"):
            if size not in self.grid or not self.grid[size]:
                raise ValueError(f"{self.task}: grid.{size} is required")
            for key, values in self.grid[size].items():
                if not values:
                    raise ValueError(f"{self.task}: grid.{size}.{key} is empty")
                if key in self.defaults:
                    raise ValueError(f"{self.task}: {key} is both in defaults and grid")
        if "seed" in self.defaults:
            raise ValueError(f"{self.task}: seed belongs to seeds, not defaults")
        return self


class Models(BaseModel):
    candidates: list[Candidate]

    @field_validator("candidates")
    @classmethod
    def _unique(cls, value: list[Candidate]) -> list[Candidate]:
        keys = [c.key for c in value]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            raise ValueError(f"duplicate model keys: {dup}")
        return value


def load_models(path: Path | str = CONFIG_DIR / "models.yaml") -> list[Candidate]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    return Models(candidates=raw).candidates


def candidate(key: str, models: list[Candidate] | None = None) -> Candidate:
    for c in models if models is not None else load_models():
        if c.key == key:
            return c
    raise KeyError(f"unknown model key {key!r}; see configs/encoders/models.yaml")


def by_checkpoint(checkpoint: str, models: list[Candidate] | None = None) -> Candidate | None:
    for c in models if models is not None else load_models():
        if c.checkpoint == checkpoint:
            return c
    return None


def select_models(spec: str, models: list[Candidate] | None = None) -> list[Candidate]:
    """`short`, `extended`, `passed` or a comma-separated list of keys."""
    models = models if models is not None else load_models()
    if spec == "short":
        return [c for c in models if c.list == "short" and c.status != "skipped"]
    if spec == "extended":
        return [c for c in models if c.list == "extended" and c.status != "skipped"]
    if spec == "passed":
        return [c for c in models if c.list == "extended" and c.status == "passed"]
    return [candidate(k.strip(), models) for k in spec.split(",") if k.strip()]


def load_task_config(task: str, config_dir: Path | str = CONFIG_DIR) -> TaskConfig:
    path = Path(config_dir) / f"{task}.yaml"
    return TaskConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def grid_points(tc: TaskConfig, size: str) -> list[dict[str, Any]]:
    """Every stage-A configuration of the task for a model size: recipe + defaults + one grid point."""
    axes = tc.grid[size]
    keys = sorted(axes)
    points = []
    for values in itertools.product(*(axes[k] for k in keys)):
        points.append({"recipe": tc.recipe, **tc.defaults, **dict(zip(keys, values))})
    return points


def run_params(point: dict[str, Any], seed: int, cand: Candidate) -> dict[str, Any]:
    """Params stored in meta.json: only what defines the answers (FR-012)."""
    return {**point, "revision": cand.revision, "data_source": "roles", "seed": int(seed)}


def config_params(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k not in NOT_CONFIG}


def group_hash(task: str, checkpoint: str, params: dict[str, Any]) -> str:
    """sha256 of canonical JSON of {task, model, params without seed} (research.md R6)."""
    payload = json.dumps({"task": task, "model": checkpoint, "params": config_params(params)},
                         sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ckpt_path(ckpt_dir: Path | str, task: str, cand: Candidate, params: dict[str, Any]) -> Path:
    gh = group_hash(task, cand.checkpoint, params)[:8]
    return Path(ckpt_dir) / task / cand.key / f"{gh}-s{params['seed']}"


def parse_set(pairs: list[str]) -> dict[str, Any]:
    """`--set lr=3e-5 class_weights=none` → typed values (YAML scalars)."""
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        out[key.strip()] = _scalar(value.strip())
    return out


def _scalar(value: str) -> Any:
    # YAML 1.1 reads "3e-5" as a string, so numbers are tried first.
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return yaml.safe_load(value)


def point_for(task: str, cand: Candidate, overrides: dict[str, Any], config_dir: Path | str = CONFIG_DIR) -> dict[str, Any]:
    """The first grid point of the task for the model size, with explicit overrides applied."""
    tc = load_task_config(task, config_dir)
    point = grid_points(tc, cand.size)[0]
    unknown = sorted(set(overrides) - set(point))
    if unknown:
        raise ValueError(f"{task}: unknown params {unknown}; known: {sorted(point)}")
    return {**point, **overrides}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rumed.config")
    sub = parser.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hash", help="group_hash of a configuration (for legacy_runs.yaml)")
    h.add_argument("--task", required=True, choices=TASKS)
    h.add_argument("--model", required=True)
    h.add_argument("--set", nargs="*", default=[])
    g = sub.add_parser("grid", help="print stage-A configurations of a task for a model")
    g.add_argument("--task", required=True, choices=TASKS)
    g.add_argument("--model", required=True)
    args = parser.parse_args()
    cand = candidate(args.model)
    if args.cmd == "hash":
        params = run_params(point_for(args.task, cand, parse_set(args.set)), 0, cand)
        print(group_hash(args.task, cand.checkpoint, params))
    else:
        for point in grid_points(load_task_config(args.task), cand.size):
            params = run_params(point, 0, cand)
            print(group_hash(args.task, cand.checkpoint, params)[:8], json.dumps(point, ensure_ascii=False))


if __name__ == "__main__":
    main()
