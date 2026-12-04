"""reports/encoders/overall.md from the registry and selection.json (FR-016). Read-only, CPU.

    python -m rumed.report
"""

from __future__ import annotations

import json
from pathlib import Path

from medbench.eval.leaderboard import build_leaderboard, load_previous_art
from medbench.eval.metrics import OVERALL_TASKS

from rumed.config import load_models
from rumed.registry import gpu_hours, seed_groups
from rumed.select import SELECTION, best_per_pair, dev_overall

REPORT = Path("reports/encoders/overall.md")
GATE_MARGIN = 1.0  # research.md R10: extended model passes with NLI dev ≥ best short-list mean − 1 pp


def _short(task: str) -> str:
    return task.replace("RuMed", "")


def dev_table(groups, models) -> list[str]:
    best = best_per_pair(groups)
    overall = dev_overall(best)
    head = ["Модель", "Размер", *map(_short, OVERALL_TASKS), "dev-Overall"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in models:
        cells = []
        for t in OVERALL_TASKS:
            g = best.get((c.checkpoint, t))
            cells.append("—" if g is None else f"{g.mean:.2f} ± {g.std:.2f} (n={g.n_seeds})")
        ov = overall.get(c.checkpoint)
        if any(cell != "—" for cell in cells):
            lines.append(f"| {c.key} | {c.size} | " + " | ".join(cells) + f" | {'—' if ov is None else f'{ov:.2f}'} |")
    return lines


def gate_table(groups, models) -> list[str]:
    short = {c.checkpoint for c in models if c.list == "short"}
    nli = [g for g in groups if g.task == "RuMedNLI" and 128 in g.tune]
    by_model = {}
    for g in nli:
        by_model[g.model] = max(by_model.get(g.model, 0.0), g.scores[128])
    best_short = max((v for m, v in by_model.items() if m in short), default=None)
    if best_short is None:
        return ["Стадия A короткого списка ещё не прошла."]
    threshold = best_short - GATE_MARGIN
    lines = [f"Порог: NLI dev seed 128 ≥ {threshold:.2f} (лучший из короткого списка {best_short:.2f} − {GATE_MARGIN} п.п.).", "",
             "| Модель | NLI dev (seed 128) | Статус |", "|---|---|---|"]
    for c in models:
        if c.list != "extended":
            continue
        score = by_model.get(c.checkpoint)
        verdict = c.status if score is None else ("прошла" if score >= threshold else "остановлена")
        lines.append(f"| {c.key} | {'—' if score is None else f'{score:.2f}'} | {verdict}{f' — {c.note}' if c.note else ''} |")
    return lines


def test_table() -> list[str]:
    lb = build_leaderboard()
    composite = [r for r in lb.final if "(одна модель)" in r.system or "сборная" in r.system]
    prev = {p.system: p for p in load_previous_art()}
    head = ["Строка", *map(_short, OVERALL_TASKS), "Overall"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in composite:
        cells = [" / ".join(f"{v:.2f}" for v in r.metrics[t].values()) for t in OVERALL_TASKS]
        lines.append(f"| {r.system} | " + " | ".join(cells) + f" | **{r.overall:.2f}** |")
    for name in ("RuBioRoBERTa", "TF-IDF + LogReg/CRF"):
        p = prev.get(name)
        if p:
            cells = [" / ".join(f"{v:.2f}" for v in p.metrics[t].values()) if t in p.metrics else "—" for t in OVERALL_TASKS]
            lines.append(f"| {name} (статья) | " + " | ".join(cells) + f" | {p.overall:.2f} |")
    if not composite:
        lines.insert(0, "Финалов ещё нет: строки появятся после `rumed.final`.\n")
    return lines


def gpu_table(models) -> list[str]:
    hours = gpu_hours()
    keys = {c.checkpoint: c.key for c in models}
    lines = ["| Модель | " + " | ".join(map(_short, OVERALL_TASKS)) + " | Всего |", "|" + "---|" * (len(OVERALL_TASKS) + 2)]
    total = 0.0
    for model in sorted({m for m, _ in hours}):
        row = [hours.get((model, t), 0.0) for t in OVERALL_TASKS]
        total += sum(row)
        lines.append(f"| {keys.get(model, model)} | " + " | ".join(f"{h:.1f}" for h in row) + f" | {sum(row):.1f} |")
    lines.append(f"| **итого** | " + " | ".join("" for _ in OVERALL_TASKS) + f" | **{total:.1f}** |")
    return lines


def selection_section() -> list[str]:
    if not SELECTION.is_file():
        return ["`selection.json` ещё не записан (`python -m rumed.select --write`)."]
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    lines = [f"Модель главной строки: **{sel['single_model']['model']}**; новых final по плану: {sel['planned_finals']}.", "",
             "| Задача | Одна модель (seed) | Сборная: модель (seed) |", "|---|---|---|"]
    for t in OVERALL_TASKS:
        s, c = sel["single_model"]["tasks"][t], sel["composite"]["tasks"][t]
        lines.append(f"| {_short(t)} | {s['group_hash']} ({s['seed']}) | {c['model']} {c['group_hash']} ({c['seed']}) |")
    if sel.get("few_seeds"):
        lines += ["", f"Меньше трёх seed: {', '.join(sel['few_seeds']['pairs'])} — {sel['few_seeds']['reason']}."]
    return lines


def render() -> str:
    models = load_models()
    groups = seed_groups()
    out = ["# Энкодеры на пяти задачах и Overall (спека 012)", "",
           "Сгенерировано `python -m rumed.report`. Оценка задачи — как в Overall: Acc, (Acc+Hit@3)/2, (Acc+F1)/2.", "",
           "## Правило выбора", "",
           "Выбор только по dev (роль `tune`): лучшая конфигурация пары — по среднему трёх seed (ничья → меньший "
           "разброс → меньше эпох); модель главной строки — по dev-Overall (ничья → меньшая модель); сборная — "
           "лучшая конфигурация на задачу. На test идёт seed с лучшим dev; существующий final этого seed (PR #7) "
           "переиспользуется. `selection.json` коммитится до первого test (ADR-025).", "",
           "## Dev: модель × задача (среднее ± разброс по seed)", "", *dev_table(groups, models), "",
           "## Отбор расширенного списка", "", *gate_table(groups, models), "",
           "## Выбор", "", *selection_section(), "",
           "## Открытый test: две строки Overall", "", *test_table(), "",
           "## GPU-часы (H100)", "", *gpu_table(models), ""]
    return "\n".join(out)


def main() -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(), encoding="utf-8")
    print(f"записано: {REPORT}")


if __name__ == "__main__":
    main()
