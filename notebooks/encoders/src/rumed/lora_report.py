"""Recompute recorded LoRA metrics and report only the predeclared dev matrix."""
from pathlib import Path

from medbench.eval import config_hash, list_runs, rescore
from rumed.lora import APPROACH, EPOCHS, MODELS, candidate, params_for
from rumed.registry import task_score


def render():
    runs = {(m.task, m.config_hash): m for m in list_runs() if m.approach == APPROACH and m.role == "tune"}
    rows, index, seconds = [], [], 0
    for key in MODELS:
        model = candidate(key)
        scores = []
        for task in EPOCHS:
            digest = config_hash(APPROACH, model.checkpoint, params_for(task, model))
            m = runs.get((task, digest))
            if not m:
                scores.append(None)
                continue
            stored, actual = rescore(Path("results/runs") / m.run_id)
            if not actual or actual != stored:
                raise ValueError(f"rescore failed for {m.run_id}")
            seconds += m.usage["gpu_seconds"]
            scores.append(task_score(m))
            metrics = " / ".join(f"{k} {v:.2f}" for k, v in actual.items())
            flag = " · один класс" if "collapsed=1" in m.notes else ""
            index.append(f"| {key} | {task} | {metrics}{flag} | [{m.run_id}](../../results/runs/{m.run_id}/meta.json) |")
        mean = sum(scores) / len(scores) if None not in scores else None
        cells = ["—" if s is None else f"{s:.2f}" for s in [*scores, mean]]
        rows.append(f"| {model.checkpoint} | " + " | ".join(cells) + " |")
    return "\n".join([
        "# LoRA на RuMedBench · проверочная выборка", "",
        f"Пересчитано {len(index)} из {len(EPOCHS)*len(MODELS)} прогонов. Время обучения по реестру — {seconds/3600:.2f} GPU-ч.",
        "Роль tune, seed 128. Test не открывался. Прочерк означает отсутствие результата.",
        "В Top3 и SymptomRec усредняются Acc и Hit@3, в NER — Acc и F1. В остальных задачах используется Acc.",
        "Последний столбец — среднее по всем пяти задачам. Эти оценки нельзя сравнивать напрямую с test статьи.", "",
        "| Модель | " + " | ".join(t.removeprefix("RuMed") for t in EPOCHS) + " | Среднее |",
        "|---|" + "---:|" * (len(EPOCHS) + 1), *rows, "",
        "## Метрики отдельных прогонов", "",
        "| Модель | Задача | Метрики, % | Реестр |", "|---|---|---|---|", *index, ""])


if __name__ == "__main__":
    report = render()
    Path("reports/encoders/lora.md").write_text(report, encoding="utf-8")
    print(report.split("## Метрики")[0])
