---

description: "Task list for 012-encoder-overall"
---

# Tasks: Энкодеры Никиты на всех текстовых задачах и первый Overall

**Input**: Design documents from `specs/012-encoder-overall/`

**Prerequisites**: plan.md, spec.md (clarify: 4 ответа), research.md (R1–R10), data-model.md,
contracts/encoders-cli.md, quickstart.md; спеки 001–004 и PR #7 (`006-encoder-finetune`)

**Tests**: включены (конституция, принцип VI; FR-018) — только то, что работает без GPU и сети.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

**Где выполнять**: метка **🖥 CPU** — на этом сервере (без GPU); **⚡ GPU** — на арендованной
машине. Фазы 1–2 и CPU-задачи фаз 3–4 делаются до аренды GPU; GPU арендуется, когда зелёный
`uv run pytest` и `rumed.sweep --dry-run` печатает план (контрольная точка после Phase 2).

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: US1–US5 из spec.md

---

## Phase 1: Setup (Shared Infrastructure) — 🖥 CPU

**Purpose**: подтянуть PR #7, окружение и конфиги

- [X] T001 🖥 Подтянуть PR #7 в ветку (FR-014a): `git fetch && git merge origin/dev`, если PR #7 уже влит, иначе `git merge origin/006-encoder-finetune`; разрешить конфликты в `docs/ROADMAP.md` в пользу `dev`; проверить, что есть `notebooks/encoders/src/rumed/{data,train,metrics}.py`, `reports/encoders/{finetune.md,runs.json}` и 34 каталога `results/runs/*encoder-ft*`
- [X] T002 🖥 Сверить через context7 перед кодом: uv `[dependency-groups]` + `[[tool.uv.index]] explicit = true` + `[tool.uv.sources] torch = { index = "pytorch-cu124", marker = "sys_platform == 'linux'" }`; transformers: `AutoModelForTokenClassification`, `is_split_into_words=True`, `BatchEncoding.word_ids()`, `add_prefix_space` для RoBERTa-токенизаторов, `Trainer`/`TrainingArguments` (`eval_strategy`, `load_best_model_at_end`, `metric_for_best_model`), `EarlyStoppingCallback`; записать расхождения с research.md R2/R4 в research.md
- [X] T003 🖥 Добавить в `pyproject.toml` группу `encoders = ["torch>=2.6", "transformers>=4.46,<6", "accelerate>=1.0"]` (не в `default-groups`), индекс `pytorch-cu124` (`https://download.pytorch.org/whl/cu124`, `explicit = true`) и источник torch только для Linux; в `[tool.pytest.ini_options]` добавить `pythonpath = ["notebooks/encoders/src"]`; выполнить `uv lock` и убедиться, что `uv sync` (без группы) не ставит torch
- [X] T004 [P] 🖥 Добавить `runs-ckpt/` в `.gitignore`; проверить `git check-ignore runs-ckpt/x`
- [X] T005 [P] 🖥 Создать `configs/encoders/models.yaml` по data-model.md (Candidate) для 10 моделей из research.md R1: поля `key` («`[a-z0-9-]+`, уникально»), `checkpoint`, `revision` («полный sha коммита на Hub; обязателен» — получить из `https://huggingface.co/api/models/<id>` поле `sha`), `group` (`medical`|`russian`|`modernbert`), `size` (`base`|`large`), `list` (`short`|`extended`), `add_prefix_space` (true для RoBERTa/BPE: RuBioRoBERTa, ruRoberta-large, SapBERT-XLMR, RuModernBERT и mmBERT — проверить токенизатор), `status` (`active`)
- [X] T006 [P] 🖥 Создать `configs/encoders/RuMedNLI.yaml`, `RuMedDaNet.yaml`, `RuMedTop3.yaml`, `RuMedSymptomRec.yaml`, `RuMedNER.yaml`: рецепт по умолчанию и сетка A по research.md R5 (NLI lr {2e-5,3e-5} base / {1e-5,2e-5} large; DaNet `official-notebook` lr 2e-5 + `encoder_init: nli`; Top3/SymptomRec lr {2e-5,3e-5} × `class_weights` {none, inv-sqrt}, `select_metric: acc+hit3`; NER lr {3e-5,5e-5} base / {2e-5,3e-5} large, `select_metric: acc+f1`, `ner_stride_words: 32`); seeds `stage_a: [128]`, `stage_b: [42, 7]`
- [X] T007 [P] 🖥 Создать `configs/encoders/legacy_runs.yaml`: из `reports/encoders/runs.json` PR #7 отобрать прогоны, чей рецепт совпадает с точкой сетки T006 (NLI RuBioRoBERTa/RuModernBERT/ruRoberta-large lr 3e-5, если она есть в сетке; DaNet `*-official-nliinit` seeds 128/42/7/256; Top3/SymptomRec — только как стадия A своей точки), поля `{run_id, group_hash, seed, note}`; `group_hash` заполнить после T010 командой из T010

---

## Phase 2: Foundational (Blocking Prerequisites) — 🖥 CPU

**Purpose**: конфигурации, данные через роли, реестр и запуск — без них ни одна история не идёт

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T008 [P] 🖥 Тест `tests/test_encoders_config.py`: развёртка сетки из `configs/encoders/RuMedNLI.yaml` даёт ожидаемое число точек; `group_hash` не зависит от порядка ключей и от `seed`; `params` прогона = точка сетки + `seed` + `revision` + `data_source: roles` и не содержит найденного по ходу (`best_epoch`, `best_global_step`); `models.yaml` отклоняет повтор `key` и пустой `revision`
- [X] T009 [P] 🖥 Тест `tests/test_encoders_data.py` (без torch, на `tmp_path`-конфиге данных, как в тестах спеки 001): `rumed.data.load_role(task, "train"|"tune"|"final")` возвращает записи `get_role` в формате полей PR #7 (NLI `ru_sentence1/ru_sentence2/gold_label`, NER `tokens/ner_tags`); запрос `submit` → ошибка
- [X] T010 🖥 Реализовать `notebooks/encoders/src/rumed/config.py`: загрузка и валидация `models.yaml` и `configs/encoders/<task>.yaml` (pydantic, `extra="forbid"`), `grid(task, model_key, stage)`, `run_params(point, seed, model)`, `group_hash(task, model, params_without_seed)` = sha256 канонического JSON (`sort_keys`, `ensure_ascii=False`); CLI-помощник `python -m rumed.config hash --task T --model K --set k=v` для T007
- [X] T011 🖥 Переделать `notebooks/encoders/src/rumed/data.py`: источник по умолчанию — `medbench.data.get_role` (роли `train`/`tune`/`final`, роль `submit` запрещена), преобразование `Example` → словари полей PR #7, добавить задачу `RuMedNER` (`tokens`, `ner_tags`, `idx`); путь `MEDBENCH_ROOT` оставить только для воспроизведения старых прогонов (флаг `--source raw`), по умолчанию `roles`
- [X] T012 [P] 🖥 Тест `tests/test_encoders_registry.py`: на синтетическом `results/runs` во `tmp_path` (`save_run` с `results_dir=tmp_path`) `registry.seed_groups()` группирует по `group_hash` из `notes` и по `legacy_runs.yaml`, считает `mean`, `std`, `n_seeds` по оценке задачи для Overall (`TaskMetrics.score`), `best_seed` с ничьей → меньший seed
- [X] T013 🖥 Реализовать `notebooks/encoders/src/rumed/registry.py`: чтение прогонов через `medbench.eval.list_runs`, фильтр `approach == "encoder-ft"`, `SeedGroup` по data-model.md (состояния `stage-a` → `stage-b` → `selected` → `final-done`), подключение `legacy_runs.yaml`, суммирование `usage.gpu_seconds` (у прогонов PR #7 — 0, помечено)
- [X] T014 🖥 Реализовать `notebooks/encoders/src/rumed/run.py` по contracts/encoders-cli.md: аргументы `--task --model --seed [--set k=v …] [--ckpt-dir runs-ckpt/] [--dry-run] [--force]`; диспетчер по задаче (пара/классы → `rumed.train`, DaNet → `scripts/train_danet_official.py`, NER → `rumed.ner`); после обучения — `save_run(role="tune", approach="encoder-ft", model=checkpoint, params=run_params, usage={"gpu_seconds", "gpu", "train_examples"}, notes="group=<hash8>; best_epoch=…; truncated=…")`; идемпотентность по `config_hash` (код 0 «уже есть <run_id>»); коды выхода 0/2/3/4; torch импортируется лениво внутри обучения
- [X] T015 🖥 Переделать `notebooks/encoders/src/rumed/train.py` (пара текстов и классы) под `run.py`: данные из `rumed.data` (роли), без `--eval-test`; выбор эпохи по `select_metric` (`acc` или `(acc+hit3)/2` через `medbench.eval.metrics`); веса классов `inv-sqrt` для Top3/SymptomRec; сохранение лучшего чекпоинта в `<ckpt-dir>/<task>/<model>/<group_hash8>-s<seed>/`; функции предсказания возвращают `medbench.eval.Prediction` (`id`, `prediction`, top-3 списком)
- [X] T016 🖥 Доработать `notebooks/encoders/scripts/train_danet_official.py`: данные из ролей, `encoder_init` — путь к NLI-чекпоинту той же модели и seed из `<ckpt-dir>/RuMedNLI/<model>/…` (нет → код 3 с подсказкой обучить NLI), вызов из `run.py` без `--eval-test`, тот же формат чекпоинта и `summary.json`
  - Реализация: цикл ноутбука вынесен в `notebooks/encoders/src/rumed/danet.py` (любая модель, роли, копия энкодера по `base_model_prefix`); `scripts/train_danet_official.py` оставлен для воспроизведения PR #7. Тесты лежат плоско: `tests/test_encoders_*.py`.
- [X] T017 🖥 Реализовать `notebooks/encoders/src/rumed/sweep.py`: `--task <T|all> --models <short|extended|passed|key,…> --stage {a|b|select-extended} [--budget-hours 40] [--dry-run]`; порядок задач — NLI раньше DaNet; стадия `b` берёт лучшую точку стадии A из `registry`; перед каждым прогоном печатать накопленные GPU-часы, при > 0.8 × бюджета остановиться и напечатать порядок урезания FR-022; `--dry-run` печатает план с оценкой времени по research.md R8
- [X] T018 🖥 Обновить `notebooks/encoders/README.md`: установка `uv sync --group encoders`, `PYTHONPATH`, команды `rumed.run/sweep/select/final/report`, данные только через роли, что делать при обрыве сессии

**Checkpoint (🖥)**: `uv run pytest` зелёный; `uv run python -m rumed.sweep --task all --models short --stage a --dry-run` печатает план ≤ ~10 GPU-ч и помечает прогоны PR #7 «уже есть». После этого — аренда GPU и переключение на GPU-машину.

---

## Phase 3: User Story 2 — Короткий список на всех задачах по одному протоколу (Priority: P1) 🎯 MVP-часть 1

**Goal**: 4 модели × 5 задач на dev, лучшая конфигурация каждой пары на 3 seed (FR-005–FR-007, FR-010, FR-011)

**Independent Test**: `uv run python -m rumed.select` печатает таблицу «модель × задача» (mean ± std, n_seeds ≥ 3) без пустых клеток или с объяснённым пропуском

### Tests for User Story 2 — 🖥 CPU

- [X] T019 [P] [US2] 🖥 Тест `tests/test_encoders_ner_align.py` на фейковых `word_ids` (без torch): метка на первом сабтокене, остальные `-100`, спецтокены `-100`; декодирование argmax первого сабтокена → по метке на слово, число меток = числу слов; разрезание предложения длиннее окна на куски по словам с перекрытием 32 слова и выбор метки из куска, где слово дальше от края
- [X] T020 [P] [US2] 🖥 Тест `tests/test_encoders_top3.py`: сборка top-3 из логитов (порядок по убыванию, ничья → меньший индекс), формат `prediction` — список из 3 кодов; `(acc+hit3)/2` совпадает с `medbench.eval.metrics` на маленьком примере

### Implementation for User Story 2

- [X] T021 [US2] 🖥 Реализовать `notebooks/encoders/src/rumed/ner.py`: чистые функции выравнивания, окон и декодирования (T019) без импорта torch на уровне модуля; обучение `AutoModelForTokenClassification` (13 меток из `medbench.data.schemas.NER_TAGS`, `is_split_into_words=True`, `add_prefix_space` из `models.yaml`), выбор эпохи по `(acc+f1)/2` через `medbench.eval`, сохранение чекпоинта и `summary.json` с долей разрезанных предложений
> **ADR-026 (2026-12-14): бюджет 5 GPU-ч.** Только RuBioRoBERTa и RuModernBERT-base, seed 128, урезанные сетки (research.md R11). Стадия A: `rumed.sweep --task all --models short --stage a --budget-hours 5` — 14 новых прогонов, ≈ 3–3,5 ч на A100. T025 и Phase 4 (T028–T030) не выполняются. Выбор: `rumed.select --write --allow-few-seeds "ADR-026: бюджет 5 GPU-ч"`. Сначала забрать с диска студии результаты сессии 2026-12-04 (`logs/quick.log`: SymptomRec ruBERT-base, NER и Top3 RuModernBERT-base — исход неизвестен).

> **Состояние 14.12.2026.** Стадия A завершена на L40S. Для RuBioRoBERTa на SymptomRec
> оба варианта дали один класс (код 4). Артефакты сохранены. По согласованию с пользователем
> фиксация результатов и выбора локальная (GitHub 403). Задачи, исключённые ADR-026, отмечены отдельно.

- [X] T022 [US2] ⚡ Окружение на GPU-машине по quickstart.md §1: `uv sync --group encoders`, `uv run medbench data download && uv run medbench data verify`, проверка `torch.cuda.get_device_name(0)`; записать модель GPU в `reports/encoders/overall.md` (раздел «Окружение»)
  - Lightning-студия, 1× NVIDIA A100-SXM4-80GB (не H100), драйвер 595.91, torch 2.6.0+cu124, transformers 5.26. Имя GPU пишется в `notes` каждого прогона (`gpu=…`). Hub-ядра transformers отключены (`USE_HUB_KERNELS=0`, `302501b`): первая попытка падала на `kernels-community/activation`.
- [X] T023 [US2] ⚡ Дымовой прогон NER: `uv run python -m rumed.run --task RuMedNER --model rubert-base --seed 128 --set lr=5e-5` → прогон `tune` в `results/runs/`, `uv run medbench eval rescore results/runs/<run_id>` совпадает с `meta.json`
  - `20261204-181406_encoder-ft_RuMedNER_tune_a8c4a0c4`: ruBERT-base, lr 5e-5 — dev Acc 96.70 / F1 78.66, rescore OK, 249 GPU-с. Лучшая эпоха = последняя (15), dev ещё растёт — лимит эпох NER решить до стадии A по NER.
- [X] T024 [US2] ⚡ Стадия A короткого списка: `uv run python -m rumed.sweep --task all --models short --stage a` (NLI → DaNet → Top3 → SymptomRec → NER); прогоны не сошедшиеся — оставить в реестре (FR-013); коммит и push `results/runs/`
- **Исключено по ADR-026** · T025 [US2] ⚡ Стадия B: `uv run python -m rumed.sweep --task all --models short --stage b` (seed 42, 7 для лучшей точки каждой пары; DaNet — с NLI-чекпоинтом того же seed); коммит и push `results/runs/`
  - Не выполняется: ADR-026 (бюджет 5 GPU-ч, research.md R11).
- [X] T026 [US2] 🖥 Проверка: `uv run python -m rumed.select` — у каждой из 20 пар n_seeds ≥ 3 или пропуск с причиной в `reports/encoders/overall.md` (раздел «Пропуски»)

**Checkpoint**: таблица dev короткого списка готова; test не открыт ни разу.

---

## Phase 4: User Story 3 — Расширенный список (Priority: P2) — ⚡ GPU, до финалов

**Goal**: отбор 6 моделей на NLI и прошедшие — на всех задачах (FR-008), чтобы они могли попасть в выбор финалов до открытия test

**Independent Test**: в отчёте таблица отбора: модель, dev NLI, порог (лучшее среднее короткого − 1 п.п.), решение `passed`/`stopped`

- [X] T027 [US3] 🖥 Реализовать стадию `select-extended` в `notebooks/encoders/src/rumed/sweep.py` и печать таблицы отбора в `rumed.select` (порог: dev ≥ лучшее среднее NLI короткого списка − 1 п.п., research.md R10); тест на синтетическом реестре в `tests/test_encoders_select.py::test_extended_gate`
  - Реализация: стадия в `rumed/sweep.py`; таблица отбора печатается в `rumed.report` (раздел «Отбор расширенного списка»), а не в `rumed.select`.
- **Исключено по ADR-026** · T028 [US3] ⚡ Отбор: `uv run python -m rumed.sweep --task RuMedNLI --models extended --stage select-extended`; недоступный чекпоинт → `status: skipped` с причиной в `configs/encoders/models.yaml`
  - Не выполняется: ADR-026 (бюджет 5 GPU-ч, research.md R11).
- **Исключено по ADR-026** · T029 [US3] 🖥 Обновить `status` (`passed`/`stopped`) в `configs/encoders/models.yaml` по таблице отбора; коммит
  - Не выполняется: ADR-026 (бюджет 5 GPU-ч, research.md R11).
- **Исключено по ADR-026** · T030 [US3] ⚡ Прошедшие отбор: `rumed.sweep --task all --models passed --stage a`, затем `--stage b`; при угрозе бюджету урезать по FR-022 (сначала их задачи сверх NLI); коммит и push `results/runs/`
  - Не выполняется: ADR-026 (бюджет 5 GPU-ч, research.md R11).

**Checkpoint**: все dev-прогоны готовы; можно выбирать финалы. Если GPU-бюджет кончился, Phase 4 пропускается частично — это записывается в отчёт, Phase 5 идёт на имеющихся данных.

---

## Phase 5: User Story 1 — Первый Overall энкодеров против 71.54 (Priority: P1) 🎯 MVP-часть 2

**Goal**: выбор по dev → коммит → ≤ 8 финалов → строки «одна модель» и «сборная» в сводке (FR-002, FR-002a, FR-003, FR-007a, FR-017)

**Independent Test**: в `results/leaderboard.md` две строки энкодеров с Overall; у каждой задачи строки есть `final` с парным `tune` того же `config_hash`; новых `final` ≤ 8

### Tests for User Story 1 — 🖥 CPU

- [X] T031 [P] [US1] 🖥 Тест `tests/test_encoders_select.py`: на синтетическом реестре правила research.md R6 — лучшая конфигурация пары по среднему, ничья → меньший разброс → меньше эпох; dev-Overall модели; главная строка = max dev-Overall (ничья → меньшая модель); сборная = max на задачу (ничья → конфигурация главной строки); на test — лучший по dev seed (ничья → меньший seed); существующий final переиспользуется; `planned_finals` ≤ 8, иначе ошибка; конфигурация с n_seeds < 3 без пояснения → ошибка
- [X] T032 [P] [US1] 🖥 Тест `tests/test_leaderboard_rows.py`: `overall_rows.yaml` с пятью прогонами во `tmp_path` даёт строку с Overall = `medbench.eval.overall`; ошибки с именем строки: нет `run_id`, не та роль, не та задача, разные `model` у `single-model`, не все пять задач; без файла сводка как раньше

### Implementation for User Story 1

- [X] T033 [US1] 🖥 Реализовать `notebooks/encoders/src/rumed/select.py`: правила R6, печать таблиц, `--write` пишет `reports/encoders/selection.json` (схема data-model.md: `rules_version`, `per_pair`, `dev_overall`, `single_model`, `composite`, `planned_finals`) и tune-версию строк в `configs/encoders/overall_rows.yaml`
- [X] T034 [US1] 🖥 Добавить составные строки в `src/medbench/eval/leaderboard.py`: чтение `configs/encoders/overall_rows.yaml` (pydantic, `kind: single-model|composite`, `role: final|tune`, `runs: {task: run_id}`), строки в `Leaderboard.final`/`Leaderboard.tune` с подписью `name` и Overall по `OVERALL_TASKS`; валидация по data-model.md (OverallRow)
- [X] T035 [US1] 🖥 Реализовать `notebooks/encoders/src/rumed/final.py`: предусловия — `selection.json` закоммичен (`git log -1 -- reports/encoders/selection.json`) и не изменён (`git diff --quiet`), чекпоинты выбранных seed есть; предсказание `get_role(task, "final")` через функции предсказания T015/T021/T016; `save_run(role="final")` с теми же `params` (тот же `config_hash`), `notes="selection_commit=<sha>"`; запись `final_run_id` в `selection.json` и final-версии строк в `overall_rows.yaml`; `--dry-run`
- [X] T036 [US1] 🖥 Переобучение SymptomRec по ролям, если выбранная конфигурация — прогон PR #7 на сырых данных (research.md R3): `rumed.select` помечает такую пару `needs_retrain`, она обучается ⚡ по T014 на seed 128/42/7 до выбора — описать правило в `notebooks/encoders/README.md`
  - Не требуется: прогоны Top3/SymptomRec из PR #7 не внесены в `configs/encoders/legacy_runs.yaml`, поэтому `rumed.select` их не выбирает; эти задачи обучаются заново по ролям в стадии A.
- [X] T037 [US1] 🖥 Записать правило выбора в `reports/encoders/overall.md` (раздел «Правило выбора», FR-003) до первого test; `uv run python -m rumed.select --write`; коммит `reports/encoders/selection.json configs/encoders/overall_rows.yaml reports/encoders/overall.md` и push (ADR-025)
- [X] T038 [US1] ⚡ `uv run python -m rumed.final --selection reports/encoders/selection.json --dry-run`, затем без `--dry-run`; убедиться, что новых `final` ≤ 8 и повторный запуск ничего не открывает; коммит и push `results/runs/`, `selection.json`, `overall_rows.yaml`
- [X] T039 [US1] 🖥 `uv run medbench eval leaderboard` → `results/leaderboard.{md,json}` со строками «одна модель» и «сборная» рядом с 71.54 и TF-IDF; коммит

**Checkpoint**: первый Overall энкодеров в сводке — главный результат спеки.

---

## Phase 6: User Story 4 — Холст в Klyaksa по факту (Priority: P2) — 🖥 CPU

**Goal**: холст «012 encoder-overall» объясняет реализацию с итоговыми цифрами (FR-019, FR-020)

**Independent Test**: холст открыт без кода — видны модели, поток GPU ↔ сервер, правило выбора, итоговый Overall; холст указан в plan.md и в таблице холстов `docs/ROADMAP.md`

- [X] T040 [US4] 🖥 Обновить холст `65defa38-6b2a-4437-b7dc-3817911bba9c` (`get_manual` в начале сессии): блок «Итог реализации» (`res`) — Overall двух строк vs 71.54, выбранные конфигурации по задачам, GPU-часы, отличия от плана; исправить блоки, если реализация отличается (не рисовать копию); `check_layout`, скриншот, `version_write action=save` с меткой «012 итог»
- [X] T041 [US4] 🖥 Новые решения, принятые по ходу (например, изменение сетки или порога отбора), — стикеры ADR-026+ на «03 Decisions (ADR)» (`eaa9345d-c899-4fed-b265-af4bc1833afc`); отменённые — перекрасить в серый; `version_write action=save`

---

## Phase 7: User Story 5 — Общий протокол для Ксении (Priority: P3) — 🖥 CPU

**Goal**: новая модель запускается одной командой на прогон без правки кода (SC-008)

**Independent Test**: добавить в `models.yaml` временную запись (например, `cointegrated/rubert-tiny2`), `rumed.run --dry-run` проходит для всех пяти задач

- [X] T042 [US5] 🖥 Раздел «Как добавить модель» в `notebooks/encoders/README.md`: запись в `configs/encoders/models.yaml` (поля и правила Candidate), команды `rumed.run`/`rumed.sweep`, правило выбора и запрет test до коммита выбора
- [X] T043 [US5] 🖥 Проверка из Independent Test через `--dry-run` (без GPU); временную запись не коммитить

---

## Phase 8: Polish & Cross-Cutting Concerns — 🖥 CPU

- [X] T044 [P] Реализовать `notebooks/encoders/src/rumed/report.py` и сгенерировать `reports/encoders/overall.md` (FR-016): dev «модель × задача», отбор, test двух строк vs статья и TF-IDF, выводы про размер и домен, GPU-часы по моделям и задачам (сумма ≤ ~40, SC-009), индекс прогонов
  - Модуль `rumed/report.py` готов (проверен на текущем реестре); `overall.md` генерируется после финалов на GPU-машине.
- [X] T045 [P] SC-006: `uv run medbench eval rescore` для всех новых прогонов (цикл по `results/runs/*encoder-ft*` с `code_commit` ≠ `imported-from-mednlp`) — без расхождений
- [ ] T046 `docs/ROADMAP.md` (FR-021, после попадания `aaf4499` в `dev`): «Где мы сейчас» — NER, Top3, SymptomRec, Overall; статус раздела 3; строка «012 encoder-overall» с ID холста в таблице холстов; цвет блока 006/012 на холсте «00 Roadmap» (`29b61eea-cd59-4c5d-9e9e-197c99294fa8`)
- [ ] T047 `uv run pytest`; прогнать quickstart.md §0 и §5 на сервере; отметить выполненные задачи `[X]` в этом файле; обновить описание PR #8 (итоговые цифры, число final, GPU-часы)

---

### Проверка результата 14.12.2026

- T037–T039. Выбор 8a57e10 предшествует семи новым final в 06954f0. Повторный план пуст.
- T040–T041. Версия «012 итог» №2, решения №10. Проверены компоновка и снимок 012.
- T044–T045. Сводка и отчёт сформированы, метрики 24 прогонов пересчитаны без расхождений.
- T046. Локальная дорожная карта обновлена. После включения aaf4499 и PR #8 в dev
  остаётся сверить объединённую таблицу и цвет 006/012 на «00 Roadmap».
- T047. Проверены §0 и §5, 248 тестов прошли. Текст для PR #8 подготовлен в
  `reports/encoders/pr-8.md`. Публикация отложена по согласованию с пользователем.

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)** → **Foundational (Phase 2)** → контрольная точка 🖥 → аренда GPU
- **US2 (Phase 3)** — после Phase 2; CPU-задачи T019–T021 можно делать до аренды GPU
- **US3 (Phase 4)** — после T024 (нужен лучший lr короткого списка по размеру) и до T037
- **US1 (Phase 5)** — CPU-код T031–T035 сразу после Phase 2; запуск T037–T038 — после T026 и (если бюджет позволяет) T030
- **US4 (Phase 6)** — после T039; **US5 (Phase 7)** — после Phase 2, независима
- **Polish (Phase 8)** — после US1; T046 — после попадания `aaf4499` в `dev`

### Within Each User Story

- Тесты пишутся раньше реализации и сначала падают
- NLI обучается раньше DaNet (DaNet берёт NLI-чекпоинт того же seed)
- `selection.json` коммитится раньше любого нового `final` (ADR-025)

### Parallel Opportunities

- Phase 1: T004, T005, T006, T007 — разные файлы
- Phase 2: T008, T009, T012 — тесты параллельно; T010/T011 параллельно друг другу
- До аренды GPU параллельно: T019, T020, T031, T032 (тесты) и T021, T033, T034, T035 (код), T042
- На GPU — прогоны последовательно в одной очереди `rumed.sweep` (одна карта)

---

## Parallel Example: до аренды GPU

```bash
# тесты, которые не зависят друг от друга:
Task: "T019 tests/test_encoders_ner_align.py"
Task: "T020 tests/test_encoders_top3.py"
Task: "T031 tests/test_encoders_select.py"
Task: "T032 tests/test_leaderboard_rows.py"
# затем реализация в разных файлах:
Task: "T021 notebooks/encoders/src/rumed/ner.py"
Task: "T033 notebooks/encoders/src/rumed/select.py"
Task: "T034 src/medbench/eval/leaderboard.py"
```

---

## Implementation Strategy

### MVP (US2 + US1 на коротком списке)

1. 🖥 Phase 1–2 и весь CPU-код фаз 3 и 5 (T019–T021, T031–T035) — до аренды GPU
2. ⚡ T022–T025 (короткий список, ≈ 18 GPU-ч)
3. 🖥 T026, T037 → ⚡ T038 → 🖥 T039: первый Overall
4. **STOP and VALIDATE**: строки в сводке, ≤ 8 final

### Incremental Delivery

1. MVP → коммиты прогонов после каждой стадии (обрыв сессии GPU ничего не теряет)
2. Если бюджет есть — US3 (Phase 4) **до** T037, иначе выбор только по короткому списку
3. US4, US5, Polish — на сервере после возврата GPU

### Бюджет (FR-022)

- `rumed.sweep` печатает накопленные GPU-часы; при 32 ч — стоп и урезание: задачи прошедших
  отбор моделей сверх NLI → seed вне претендентов; финалы и NER не урезаются
