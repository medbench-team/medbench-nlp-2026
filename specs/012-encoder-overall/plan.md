# Implementation Plan: Энкодеры Никиты на пяти задачах и первый Overall

**Branch**: `012-encoder-overall` | **Date**: 2026-12-04 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/012-encoder-overall/spec.md`

**Klyaksa**: проект «MedBench», холст **«012 encoder-overall»**
(`65defa38-6b2a-4437-b7dc-3817911bba9c`) — модели, поток «GPU-машина ↔ сервер/git», головы по
задачам, правило выбора и открытия test; версия «012 plan». ADR-022…025 на «03 Decisions (ADR)».
После реализации холст обновляется по факту (блок «Итог реализации», FR-019).

## Summary

Расширяем код PR #7 (`notebooks/encoders/src/rumed/`) до всех пяти задач статьи и общего
протокола: голова разметки токенов для RuMedNER, ruBERT-base и шесть моделей расширенного списка,
сетка на seed 128 → лучшая точка на seed 42 и 7. Обучение идёт на арендованной GPU в окружении
`uv` с необязательной группой `encoders`; данные берутся только через `medbench.data.get_role`, а
прогоны сразу пишутся `medbench.eval.save_run` (вместо ручного импорта PR #7). На CPU
`rumed.select` выбирает конфигурации по dev (среднее по seed) и модель главной строки по
dev-Overall, а `selection.json` коммитится до первого test. `rumed.final` открывает test не больше
8 раз (лучший по dev seed выбранной конфигурации). `medbench eval leaderboard` получает составные
строки из `configs/encoders/overall_rows.yaml`: «одна модель» и «сборная» рядом с 71.54.

## Technical Context

**Language/Version**: Python 3.12, uv

**Primary Dependencies**: новая необязательная группа `encoders` — `torch` (CUDA cu124, явный
индекс PyTorch, только Linux), `transformers>=4.46,<6`, `accelerate` (research R2; context7: uv
PyTorch integration, transformers v5.2 token classification). Основные зависимости проекта не
меняются; сервер группу не ставит.

**Storage**: прогоны `results/runs/` (спека 002, без изменений формата); конфиги
`configs/encoders/{models,<task>,legacy_runs,overall_rows}.yaml`; выбор
`reports/encoders/selection.json`; отчёт `reports/encoders/overall.md`; чекпоинты — диск
GPU-машины `runs-ckpt/` (вне git, в `.gitignore`).

**Testing**: pytest без сети и без torch: выравнивание NER-меток по словам и сабтокенам на
фейковых `word_ids`, разрезание длинных предложений, сборка top-3, группировка seed и правила
выбора (R6) на синтетическом реестре во `tmp_path`, валидация `overall_rows.yaml` и составные
строки сводки. Модули с torch импортируются лениво, чтобы тесты шли на сервере.

**Target Platform**: обучение — Linux + NVIDIA H100/A100; выбор, отчёт, сводка — сервер (CPU,
3 ГБ RAM).

**Project Type**: скрипты-модули в `notebooks/encoders/src/rumed/` + правка `medbench.eval.leaderboard`.

**Performance Goals**: прогон 5–20 мин на H100; вся спека ≤ ~40 GPU-ч (R8); `rumed.select` и
`rumed.report` < 30 с на CPU.

**Constraints**: fp32; `private_test` не читается; ≤ 8 новых final; повтор final отклоняется
`save_run`; веса не в git; бюджет контролирует `rumed.sweep` по `usage.gpu_seconds`.

**Scale/Scope**: 10 моделей, 5 задач, ≈ 120 tune-прогонов, ≤ 8 final.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Принцип | Как выполняется | Статус |
|---|---|---|
| I. Честная оценка | Только `get_role` (train/tune); выбор по среднему dev; `selection.json` коммитится до test, `rumed.final` проверяет это; ≤ 8 final, повтор отклоняет `save_run`; финалы PR #7 не повторяются; анализ ошибок test — только после фиксации | ✅ |
| II. Воспроизводимость | YAML-конфиги в `configs/encoders/`; фиксированные seed; ревизия чекпоинта в `params`; `code_commit` настоящий (не «imported»); lock-файл с группой `encoders`; чекпоинты не нужны для пересчёта отчёта (SC-006) | ✅ |
| III. Сравнимость | Метрики и Overall — `medbench.eval`; NER — тот же seqeval-эквивалент спеки 002; строки рядом с previous art и TF-IDF | ✅ |
| IV. Визуализация | Холст «012 encoder-overall» нарисован на плане, обновляется после реализации; ADR-022…025 | ✅ |
| V. Простота | Одна новая группа зависимостей (3 пакета), обоснована R2; переиспользуется код PR #7 вместо нового подпакета; CRF-слой и Optuna отвергнуты | ✅ |
| VI. Тесты | Новая логика без GPU покрыта pytest без сети; обучение проверяется дымовым прогоном по quickstart | ✅ |
| Секреты / данные | Секретов нет; `data/`, `runs-ckpt/` вне git | ✅ |

Повторная проверка после Phase 1: нарушений нет; «Complexity Tracking» — одно отклонение ниже.

## Project Structure

### Documentation (this feature)

```text
specs/012-encoder-overall/
├── plan.md              # этот файл
├── research.md          # R1–R10: чекпоинты, окружение, роли, NER, рецепты, выбор, сводка, бюджет
├── data-model.md        # Candidate, TrainConfig, Run, LegacyRun, SeedGroup, Selection, OverallRow
├── quickstart.md        # сервер → GPU → выбор → test → отчёт
├── contracts/
│   └── encoders-cli.md  # rumed.run / sweep / select / final / report, изменение leaderboard
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root)

```text
pyproject.toml                         # + [dependency-groups] encoders, [tool.uv] индекс PyTorch,
                                       #   pytest pythonpath += notebooks/encoders/src
.gitignore                             # + runs-ckpt/
configs/encoders/
  models.yaml                          # 10 кандидатов с ревизиями (R1)
  RuMedNLI.yaml RuMedDaNet.yaml RuMedNER.yaml RuMedTop3.yaml RuMedSymptomRec.yaml   # рецепт + сетка (R5)
  legacy_runs.yaml                     # прогоны PR #7 → группы (R6)
  overall_rows.yaml                    # строки Overall (R7), пишут select/final
notebooks/encoders/                    # из PR #7, расширяется (FR-014a)
  README.md                            # обновить: uv-группа, роли, команды
  src/rumed/
    data.py                            # + источник «роли» (get_role), NER-задача
    train.py                           # пара/классы (PR #7) + top-3 по (acc+hit3)/2, веса классов
    ner.py                             # новое: выравнивание word_ids, окна, декодирование, обучение
    config.py                          # новое: models.yaml, сетка, params, group_hash
    run.py  sweep.py                   # новое: один прогон / пакет, бюджет, идемпотентность
    registry.py                        # новое: чтение results/runs, SeedGroup, legacy
    select.py  final.py  report.py     # новое: выбор (R6), test (≤ 8), отчёт
  scripts/train_danet_official.py      # из PR #7: + encoder_init по group_hash, save_run
src/medbench/eval/leaderboard.py       # + составные строки из overall_rows.yaml
reports/encoders/
  finetune.md runs.json                # из PR #7, не меняются
  selection.json overall.md            # новые
tests/
  encoders/test_ner_align.py  test_top3.py  test_select.py  test_config.py
  eval/test_leaderboard_rows.py
```

**Structure Decision**: код обучения остаётся в `notebooks/encoders/src/rumed/` (решение PR #7 и
конституции: обучение вне серверного CLI), но запускается в окружении `uv` проекта и пишет прогоны
через `medbench.eval.save_run`. Единственная правка серверного пакета — составные строки в
`medbench.eval.leaderboard`.

## Порядок работ (для /speckit-tasks)

1. **Сервер (до аренды GPU)**: merge PR #7 (FR-014a); группа `encoders` и `.gitignore`;
   `configs/encoders/*`; `rumed.data` на ролях; `ner.py`, `config.py`, `registry.py`,
   `select.py`, `report.py`; составные строки в leaderboard; все тесты зелёные;
   `rumed.sweep --dry-run` печатает план.
2. **GPU, US2 + NER**: дымовой прогон NER; стадия A короткого списка (NLI до DaNet); стадия B.
3. **GPU, US3**: отбор расширенного списка на NLI; прошедшие — стадии A и B (урезаются первыми).
4. **Выбор (CPU)**: `rumed.select --write` → коммит → `rumed.final` (GPU) → коммит.
5. **Отчёт (CPU)**: `rumed.report`, `uv run medbench eval leaderboard`, README `notebooks/encoders`.
6. **Документы**: холст 012 «Итог реализации», ADR при новых решениях, `docs/ROADMAP.md`
   («Где мы сейчас», статус раздела 3, строка холста 012 в таблице холстов) — после того как
   `aaf4499` окажется в `dev`, чтобы не конфликтовать с новой дорожной картой.

## Complexity Tracking

| Отклонение | Зачем | Почему проще не подходит |
|---|---|---|
| Код обучения вне `src/medbench` (в `notebooks/encoders`), но с импортом `medbench` | Обучение невозможно на сервере без GPU; PR #7 уже положил код туда | Подпакет `medbench.encoders` потянул бы torch в импорт-граф серверного CLI; ручной импорт прогонов (как в PR #7) теряет `code_commit` и роли |
