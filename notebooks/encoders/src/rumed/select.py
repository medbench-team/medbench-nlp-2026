"""Choose configurations before any test (research.md R6, contracts/encoders-cli.md).

    python -m rumed.select [--write] [--allow-few-seeds "reason"]

Reads only `tune` runs. `--write` saves reports/encoders/selection.json and the tune version of the
two Overall rows in configs/encoders/overall_rows.yaml; commit both before `rumed.final`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from medbench.eval.metrics import OVERALL_TASKS

from rumed.config import CONFIG_DIR, load_models
from rumed.registry import SeedGroup, seed_groups

RULES_VERSION = 1
MAX_FINALS = 8
MIN_SEEDS = 3
SELECTION = Path("reports/encoders/selection.json")
OVERALL_ROWS = CONFIG_DIR / "overall_rows.yaml"
SIZE_RANK = {"base": 0, "large": 1}


class SelectionError(Exception):
    pass


def _rank(g: SeedGroup) -> tuple:
    """Bigger is better: mean, then smaller spread, then fewer epochs (rule 3)."""
    return (round(g.mean, 6), -round(g.std, 6), -g.mean_epochs)


def best_per_pair(groups: list[SeedGroup], min_seeds: int = MIN_SEEDS) -> dict[tuple[str, str], SeedGroup]:
    """(model, task) → best configuration; contenders need min_seeds seeds when any group has them."""
    pairs: dict[tuple[str, str], list[SeedGroup]] = {}
    for g in groups:
        if g.tune:
            pairs.setdefault((g.model, g.task), []).append(g)
    out = {}
    for key, options in pairs.items():
        full = [g for g in options if g.n_seeds >= min_seeds]
        out[key] = max(full or options, key=_rank)
    return out


def dev_overall(best: dict[tuple[str, str], SeedGroup]) -> dict[str, float]:
    """Mean of the five best configurations of each model that has all five tasks (rule 4)."""
    by_model: dict[str, dict[str, float]] = {}
    for (model, task), g in best.items():
        by_model.setdefault(model, {})[task] = g.mean
    return {m: sum(t.values()) / len(OVERALL_TASKS) for m, t in by_model.items() if set(t) >= set(OVERALL_TASKS)}


def pick(g: SeedGroup) -> dict[str, Any]:
    seed = g.best_seed  # rule 6
    final = g.final.get(seed)  # rule 7: an existing final of this seed is reused
    return {"model": g.model, "group_hash": g.group, "seed": seed, "tune_run_id": g.tune[seed].run_id,
            "final_run_id": final.run_id if final else None, "mean": round(g.mean, 4), "n_seeds": g.n_seeds}


def build_selection(groups: list[SeedGroup], sizes: dict[str, str], allow_few_seeds: str | None = None) -> dict:
    best = best_per_pair(groups)
    overall = dev_overall(best)
    if not overall:
        raise SelectionError("ни у одной модели нет всех пяти задач на dev")
    single = max(overall, key=lambda m: (round(overall[m], 6), -SIZE_RANK.get(sizes.get(m, "large"), 1), m))
    single_tasks = {t: pick(best[(single, t)]) for t in OVERALL_TASKS}
    composite = {}
    for task in OVERALL_TASKS:
        options = [g for (m, t), g in best.items() if t == task]
        top = max(round(g.mean, 6) for g in options)
        winners = [g for g in options if round(g.mean, 6) == top]
        mine = best[(single, task)]
        chosen = mine if any(w is mine for w in winners) else max(winners, key=_rank)  # rule 5
        composite[task] = pick(chosen)

    few = sorted({f"{p['model']}|{t}" for t, p in [*single_tasks.items(), *composite.items()] if p["n_seeds"] < MIN_SEEDS})
    if few and not allow_few_seeds:
        raise SelectionError(f"меньше {MIN_SEEDS} seed у выбранных конфигураций: {few}; "
                             "доучите стадию B или укажите --allow-few-seeds \"причина\" (FR-007)")
    planned = {(t, p["model"], p["group_hash"], p["seed"]) for t, p in [*single_tasks.items(), *composite.items()]
               if p["final_run_id"] is None}
    if len(planned) > MAX_FINALS:
        raise SelectionError(f"план финалов {len(planned)} > {MAX_FINALS}")
    return {
        "rules_version": RULES_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "per_pair": {f"{m}|{t}": {"group_hash": g.group, "mean": round(g.mean, 4), "std": round(g.std, 4),
                                  "n_seeds": g.n_seeds, "best_seed": g.best_seed,
                                  "tune_run_id": g.tune[g.best_seed].run_id}
                     for (m, t), g in sorted(best.items())},
        "dev_overall": {m: round(v, 4) for m, v in sorted(overall.items(), key=lambda kv: -kv[1])},
        "single_model": {"model": single, "tasks": single_tasks},
        "composite": {"tasks": composite},
        "few_seeds": {"pairs": few, "reason": allow_few_seeds} if few else None,
        "planned_finals": len(planned),
    }


def overall_rows(selection: dict, role: str) -> list[dict]:
    key = "tune_run_id" if role == "tune" else "final_run_id"
    single = selection["single_model"]
    rows = [
        {"name": f"encoder-ft · {single['model']} (одна модель)", "kind": "single-model", "role": role,
         "runs": {t: p[key] for t, p in single["tasks"].items()}},
        {"name": "encoder-ft · сборная (лучшая модель на задачу)", "kind": "composite", "role": role,
         "runs": {t: p[key] for t, p in selection["composite"]["tasks"].items()}},
    ]
    return [r for r in rows if all(r["runs"].values())]


def write_rows(rows: list[dict], role: str, path: Path | str = OVERALL_ROWS) -> None:
    path = Path(path)
    kept = [r for r in (yaml.safe_load(path.read_text(encoding="utf-8")) or [] if path.is_file() else [])
            if r["role"] != role]
    path.write_text(yaml.safe_dump(kept + rows, allow_unicode=True, sort_keys=False), encoding="utf-8")


def print_selection(sel: dict) -> None:
    print("Модель × задача (dev, среднее по seed):")
    for pair, p in sel["per_pair"].items():
        spread = f" ± {p['std']:.2f}" if p["n_seeds"] > 1 else ""
        print(f"  {pair:<55} {p['mean']:6.2f}{spread}  n={p['n_seeds']}  best seed {p['best_seed']}")
    print("dev-Overall:", ", ".join(f"{m} {v:.2f}" for m, v in sel["dev_overall"].items()))
    print(f"Одна модель: {sel['single_model']['model']}")
    print("Сборная:", ", ".join(f"{t}={p['model']}" for t, p in sel["composite"]["tasks"].items()))
    print(f"Новых final по плану: {sel['planned_finals']} (≤ {MAX_FINALS})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rumed.select")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--allow-few-seeds", metavar="REASON")
    args = parser.parse_args(argv)
    models = [c for c in load_models() if c.status not in ("stopped", "skipped")]
    allowed = {c.checkpoint for c in models}
    groups = [g for g in seed_groups() if g.model in allowed]
    try:
        sel = build_selection(groups, {c.checkpoint: c.size for c in models}, args.allow_few_seeds)
    except SelectionError as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        sys.exit(2)
    print_selection(sel)
    if args.write:
        SELECTION.parent.mkdir(parents=True, exist_ok=True)
        SELECTION.write_text(json.dumps(sel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_rows(overall_rows(sel, "tune"), "tune")
        print(f"записано: {SELECTION}, {OVERALL_ROWS}; закоммитьте оба до rumed.final")


if __name__ == "__main__":
    main()
