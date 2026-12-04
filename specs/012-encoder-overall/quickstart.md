# Quickstart: проверка спеки 012 от начала до конца

Команды и форматы — в [contracts/encoders-cli.md](contracts/encoders-cli.md), сущности — в
[data-model.md](data-model.md).

## 0. На сервере (CPU), до аренды GPU

```bash
git switch 012-encoder-overall
git merge origin/dev                       # или origin/006-encoder-finetune, если PR #7 не влит (FR-014a)
uv sync && uv run pytest                   # без сети; новые тесты: выравнивание NER, top-3, overall_rows
uv run medbench eval leaderboard           # без overall_rows.yaml — таблица как раньше
```

Ожидание: тесты зелёные; в `results/runs/` есть 34 прогона `encoder-ft` из PR #7.

## 1. На GPU-машине: окружение и сухой прогон

```bash
git clone … && git switch 012-encoder-overall
uv sync --group encoders
uv run medbench data download && uv run medbench data verify
export PYTHONPATH=notebooks/encoders/src
uv run python -c "import torch; print(torch.cuda.get_device_name(0))"
uv run python -m rumed.sweep --task all --models short --stage a --dry-run
```

Ожидание: печатается план стадии A с оценкой GPU-часов ≤ ~10; прогоны PR #7 помечены «уже есть».

## 2. Короткий список (US2) и NER (US1)

```bash
uv run python -m rumed.run --task RuMedNER --model rubert-base --seed 128 --set lr=5e-5   # дымовой
uv run python -m rumed.sweep --task all --models short --stage a
uv run python -m rumed.sweep --task all --models short --stage b
git add results/runs && git commit -m "Add encoder tune runs: short list" && git push
```

Ожидание: на каждую пару «модель × задача» ≥ 3 `tune`-прогона лучшей конфигурации;
`uv run medbench eval rescore results/runs/<любой новый run_id>` совпадает с `meta.json`.

## 3. Расширенный список (US3)

```bash
uv run python -m rumed.sweep --task RuMedNLI --models extended --stage select-extended
uv run python -m rumed.select                                   # таблица отбора, решения passed/stopped
# обновить status в configs/encoders/models.yaml, затем:
uv run python -m rumed.sweep --task all --models passed --stage a
uv run python -m rumed.sweep --task all --models passed --stage b
```

## 4. Выбор и только потом test (US1)

```bash
uv run python -m rumed.select --write
git add reports/encoders/selection.json configs/encoders/overall_rows.yaml
git commit -m "Select encoder finals on dev" && git push      # коммит выбора раньше любого final
uv run python -m rumed.final --selection reports/encoders/selection.json --dry-run
uv run python -m rumed.final --selection reports/encoders/selection.json
```

Ожидание: новых `final` ≤ 8; повторный запуск `rumed.final` ничего не открывает (все
`final_run_id` заполнены); в `notes` каждого нового final — `selection_commit`.

## 5. Отчёт и сводка (CPU)

```bash
uv run python -m rumed.report
uv run medbench eval leaderboard
```

Ожидание: в `results/leaderboard.md` строки «одна модель» и «сборная» с Overall рядом с 71.54;
`reports/encoders/overall.md` содержит GPU-часы (сумма ≤ ~40) и индекс прогонов.

## 6. Схемы и документы

- Холст «012 encoder-overall» обновлён по факту (FR-019), ADR на «03 Decisions».
- `docs/ROADMAP.md`: «Где мы сейчас» (NER, Top3, SymptomRec, Overall), статус раздела 3, холст в
  таблице холстов (FR-021).
