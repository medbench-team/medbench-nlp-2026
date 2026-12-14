# Quickstart: проверка спеки 012 от начала до конца

Актуальный план ADR-026 ограничен 5 GPU-часами. Обучаем RuBioRoBERTa и RuModernBERT-base
на пяти задачах с seed 128. Для проверки готового результата используйте §5.
Повторная генерация выбора после финалов меняет его историю.

Команды и форматы — в [contracts/encoders-cli.md](contracts/encoders-cli.md), сущности — в
[data-model.md](data-model.md).

## 0. На сервере (CPU), до аренды GPU

```bash
git switch 012-encoder-overall
git merge origin/dev                       # или origin/006-encoder-finetune, если PR #7 не влит (FR-014a)
uv sync && uv run pytest                   # без сети; новые тесты: выравнивание NER, top-3, overall_rows
uv run medbench eval leaderboard           # без overall_rows.yaml — таблица как раньше
```

Ожидание: тесты зелёные; в `results/runs/` есть как минимум 34 прогона `encoder-ft` из PR #7.

## 1. На GPU-машине: окружение и сухой прогон

```bash
git clone … && git switch 012-encoder-overall
uv sync --group encoders
export PYTHONPATH=notebooks/encoders/src
uv run --group encoders medbench data download
uv run --group encoders medbench data verify
uv run --group encoders python -c "import torch; print(torch.cuda.get_device_name(0))"
uv run --group encoders python -m rumed.sweep --task all --models short --stage a --budget-hours 5 --dry-run
```

## 2. Короткий список

```bash
uv run --group encoders python -m rumed.sweep --task all --models short --stage a --budget-hours 5
```

План включает 17 конфигураций. Проверьте сводку ошибок даже при коде выхода 0.
Код 4 означает один предсказанный класс. Такие прогоны сохраняются.
При отсутствии весов импортированного NLI с lr 3e-5 восстановите их до выбора.

```bash
uv run --group encoders python -m rumed.run --task RuMedNLI --model rumodernbert-base --seed 128 --set lr=3e-5 --force
```

## 3. Исключения

Стадию B и расширенный список пропускаем по ADR-026. В отчёте объясняем отсутствие оценки разброса.

## 4. Выбор и только потом test

```bash
uv run --group encoders python -m rumed.select --write --allow-few-seeds "ADR-026: бюджет 5 GPU-ч"
uv run --group encoders python -m rumed.report
git add results/runs reports/encoders/selection.json configs/encoders/overall_rows.yaml reports/encoders/overall.md
git commit -m "Select encoder finals on dev"
uv run --group encoders python -m rumed.final --dry-run
uv run --group encoders python -m rumed.final
git add results/runs reports/encoders/selection.json configs/encoders/overall_rows.yaml
git commit -m "Record final encoder predictions"
uv run --group encoders python -m rumed.final --dry-run
```

Первый план содержит не более восьми новых final. После сохранения результатов ожидается ноль.
Поле `selection_commit` каждого нового final указывает на коммит выбора.

## 5. Отчёт и сводка (CPU)

```bash
export PYTHONPATH=notebooks/encoders/src
uv run python -m rumed.report
uv run medbench eval leaderboard
```

Ожидание: в `results/leaderboard.md` строки «одна модель» и «сборная» с Overall рядом с 71.54;
`reports/encoders/overall.md` содержит GPU-часы (лимит 5) и индекс прогонов.

## 6. Схемы и документы

- Холст «012 encoder-overall» обновлён по факту (FR-019), ADR на «03 Decisions».
- `docs/ROADMAP.md`: «Где мы сейчас» (NER, Top3, SymptomRec, Overall), статус раздела 3, холст в
  таблице холстов (FR-021).
