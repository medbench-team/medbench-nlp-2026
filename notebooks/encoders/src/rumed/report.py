"""reports/encoders/overall.md from the registry and selection.json (FR-016). Read-only, CPU.

    python -m rumed.report
"""

from __future__ import annotations

import json
from pathlib import Path

from medbench.eval.leaderboard import build_leaderboard, load_previous_art
from medbench.eval.metrics import OVERALL_TASKS, TaskMetrics

from rumed.config import load_models
from rumed.registry import encoder_runs, gpu_hours, parse_notes, seed_groups, task_score
from rumed.select import SELECTION, best_per_pair, dev_overall

REPORT = Path("reports/encoders/overall.md")
GATE_MARGIN = 1.0  # research.md R10: extended model passes with NLI dev ≥ best short-list mean − 1 pp


def _short(task: str) -> str:
    return task.replace("RuMed", "")


def score_cell(g) -> str:
    if g.n_seeds == 1:
        return f"{g.mean:.2f} (n=1)"
    return f"{g.mean:.2f} ± {g.std:.2f} (n={g.n_seeds})"


def dev_table(groups, models) -> list[str]:
    best = best_per_pair(groups)
    overall = dev_overall(best)
    head = ["Модель", "Размер", *map(_short, OVERALL_TASKS), "dev-Overall"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in models:
        cells = []
        for t in OVERALL_TASKS:
            g = best.get((c.checkpoint, t))
            cells.append("—" if g is None else score_cell(g))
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
    for r in lb.final:
        if r.system.startswith("linear ·") and r.overall is not None:
            cells = [" / ".join(f"{v:.2f}" for v in r.metrics[t].values()) for t in OVERALL_TASKS]
            lines.append("| TF-IDF + CRF (наш) | " + " | ".join(cells) + f" | {r.overall:.2f} |")
    for name in ("RuBioRoBERTa", "TF-IDF + LogReg/CRF"):
        p = prev.get(name)
        if p:
            cells = [" / ".join(f"{v:.2f}" for v in p.metrics[t].values()) if t in p.metrics else "—" for t in OVERALL_TASKS]
            lines.append(f"| {name} (статья) | " + " | ".join(cells) + f" | {p.overall:.2f} |")
    reference = prev.get("RuBioRoBERTa")
    if reference and composite:
        lines += ["", "### Разница со статьёй", "",
                  "Из разницы по каждой задаче в Overall входит одна пятая. "
                  "Для NER отдельно показываем F1 по сущностям.", ""]
        for row in composite:
            gaps = {t: TaskMetrics(**row.metrics[t]).score - TaskMetrics(**reference.metrics[t]).score
                    for t in OVERALL_TASKS}
            worst = min(gaps, key=gaps.get)
            f1 = row.metrics["RuMedNER"]["f1"]
            lines.append(f"- **{row.system}**. Разница по Overall {row.overall - reference.overall:+.2f} п.п. "
                         f"Наибольшее отставание на {worst} ({gaps[worst]:+.2f} п.п., "
                         f"вклад в Overall {gaps[worst] / len(gaps):+.2f} п.п.). "
                         f"NER F1 {f1:.2f}% при {reference.metrics['RuMedNER']['f1']:.2f}% в статье.")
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
        lines.append(f"| {keys.get(model, model)} | " + " | ".join(f"{h:.2f}" for h in row) + f" | {sum(row):.2f} |")
    lines.append(f"| **итого** | " + " | ".join("" for _ in OVERALL_TASKS) + f" | **{total:.2f}** |")
    return lines


def selection_section() -> list[str]:
    if not SELECTION.is_file():
        return ["`selection.json` ещё не записан (`python -m rumed.select --write`)."]
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    runs = {m.run_id: m for m in encoder_runs()}
    lines = [f"Главная модель — **{sel['single_model']['model']}**. Новых final по плану — {sel['planned_finals']}.",
             "", "Для test выбран лучший seed по dev. В столбцах dev и test приведена оценка задачи для Overall.",
             "", "| Строка | Задача | Модель | Группа | Seed | Dev | Dev по seed | Test |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for key, label in (("single_model", "Одна"), ("composite", "Сборная")):
        for task in OVERALL_TASKS:
            point = sel[key]["tasks"][task]
            pair = sel["per_pair"][f"{point['model']}|{task}"]
            tune = runs[point["tune_run_id"]]
            final = runs.get(point["final_run_id"])
            if final and final.config_hash != tune.config_hash:
                raise ValueError(f"Несовпадение конфигураций {tune.run_id} и {final.run_id}")
            test = f"{task_score(final):.2f}" if final else "—"
            avg = f"{pair['mean']:.2f}"
            if pair["n_seeds"] > 1:
                avg += f" ± {pair['std']:.2f}"
            lines.append(f"| {label} | {_short(task)} | {point['model'].split('/')[-1]} | {point['group_hash']} | "
                         f"{point['seed']} | {task_score(tune):.2f} | {avg} (n={pair['n_seeds']}) | {test} |")
    if sel.get("few_seeds"):
        lines += ["", sel["few_seeds"]["reason"] + "."]
    return lines


def run_index() -> list[str]:
    lines = ["| Прогон | Модель | Группа | GPU | Секунды | Статус |", "|---|---|---|---|---:|---|"]
    for m in encoder_runs():
        notes = parse_notes(m.notes)
        seconds = (m.usage or {}).get("gpu_seconds")
        duration = "—" if seconds is None else f"{seconds:.1f}"
        status = "один класс" if notes.get("collapsed") else "PR #7" if m.code_commit == "imported-from-mednlp" else "OK"
        lines.append(f"| [{m.run_id}](../../results/runs/{m.run_id}/meta.json) | {m.model} | "
                     f"{notes.get('group', '—')} | {notes.get('gpu', '—')} | {duration} | {status} |")
    return lines


def render() -> str:
    models = load_models()
    active = {c.checkpoint for c in models if c.status == "active"}
    groups = [g for g in seed_groups() if g.model in active]
    out = ["# Энкодеры на пяти задачах и Overall (спека 012)", "",
           "Сгенерировано `python -m rumed.report`. Оценка задачи — как в Overall: Acc, (Acc+Hit@3)/2, (Acc+F1)/2.", "",
           "## Правило выбора", "",
           "По ADR-026 сравниваем RuBioRoBERTa и RuModernBERT-base на dev с seed 128. "
           "Для каждой пары выбираем максимальную оценку задачи. При равенстве предпочитаем меньше эпох. "
           "Главная строка — модель с наибольшим средним по пяти задачам, при равенстве — меньшая. "
           "Для сборной берём максимум на каждой задаче, при равенстве — вариант главной строки. "
           "Фиксируем выбор коммитом до test (ADR-025). Готовые final из PR #7 используем повторно.", "",
           "Для NLI у RuModernBERT-base отсутствовали веса из PR #7 (83,30% на dev). "
           "Повторное обучение с lr 3e-5 и seed 128 дало 82,34%. По правилу реестра берём последний "
           "прогон того же seed. При равенстве с lr 2e-5 выбрана эпоха 7 вместо 10.", "",
           "## Dev по моделям и задачам", "", *dev_table(groups, models), "",
           "## Пропуски", "",
           "Лимит 5 GPU-ч исключает стадию B, ruBERT-base, ruRoBERTa-large и расширенный список. "
           "Разброс по одному seed оценить нельзя. Пробные запуски входят в расходы. "
           "На SymptomRec обе конфигурации RuBioRoBERTa предсказывали один класс. "
           "Они сохранены в реестре и учитываются в dev-Overall.", "",
           "## Отбор расширенного списка", "", *gate_table(groups, models), "",
           "## Выбор", "", *selection_section(), "",
           "## Открытый test: две строки Overall", "", *test_table(), "",
           "## Ограничения сравнения", "",
           "На dev RuBioRoBERTa лидирует в четырёх задачах. На SymptomRec её результат снижает "
           "среднее по пяти задачам. Одновременно меняются размер, архитектура и корпус предобучения, "
           "поэтому выделить влияние размера или медицинского домена нельзя.", "",
           "## Окружение", "",
           "Lightning Studio, NVIDIA A100 и L40S, fp32. Суммируем gpu_seconds из метаданных. "
           "У импорта PR #7 нет замеров. До восстановления NLI с шага 7722 прошло ещё около "
           "10 минут (журнал stage-a.log), они не вошли в счётчик возобновлённого процесса.", "",
           "## GPU-часы", "", *gpu_table(models), "", "## Индекс прогонов", "", *run_index(), ""]
    return "\n".join(out)


def main() -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(), encoding="utf-8")
    print(f"записано: {REPORT}")


if __name__ == "__main__":
    main()
