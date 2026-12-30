# Data Model: энкодеры на пяти задачах и строки Overall

Все сущности — файлы в репозитории (кроме чекпоинтов). Формат прогона — спека 002, не меняется.

## Candidate — модель-кандидат

Файл: `configs/encoders/models.yaml` (список).

| Поле | Тип | Правило |
|---|---|---|
| `key` | str | короткое имя, `[a-z0-9-]+`, уникально (`rubioroberta`, `rubert-base`, …) |
| `checkpoint` | str | id на Hugging Face (research R1) |
| `revision` | str | полный sha коммита на Hub; обязателен |
| `group` | `medical` \| `russian` \| `modernbert` | группа дорожной карты |
| `size` | `base` \| `large` | выбор сетки lr (research R5) |
| `list` | `short` \| `extended` | короткий / расширенный |
| `add_prefix_space` | bool | для BPE-токенизаторов в NER (research R4) |
| `status` | `active` \| `passed` \| `stopped` \| `skipped` | `extended` начинают с `active`; после отбора — `passed`/`stopped`; `skipped` — чекпоинт недоступен (причина в `note`) |

## TrainConfig — конфигурация (без seed)

Файл: `configs/encoders/<task>.yaml` — рецепт задачи и сетка (контракт `contracts/train-cli.md`).
Развёртка сетки даёт конфигурации; каждая — словарь `params` без `seed`.

| Поле `params` | Задачи | Пример |
|---|---|---|
| `revision` | все | sha модели |
| `recipe` | все | `hf-trainer` / `official-notebook` / `token-cls` |
| `data_source` | все | `roles` (новые прогоны); у PR #7 отсутствует |
| `lr`, `batch_size`, `epochs`, `patience`, `max_length`, `warmup_ratio`, `weight_decay` | все | |
| `text_mode` | NLI, DaNet | `pair` |
| `class_weights` | Top3, SymptomRec | `none` / `inv-sqrt` |
| `select_metric` | все | `acc` / `acc+hit3` / `acc+f1` |
| `encoder_init` | DaNet | `nli:<group_hash>:seed` — NLI-конфигурация той же модели и того же seed |
| `ner_stride_words` | NER | 32 |

`group_hash` = sha256(канонический JSON `{task, model, params}`), первые 8 знаков в именах.

## Run — прогон (спека 002, `results/runs/<run_id>/`)

`meta.json` + `preds.jsonl`, пишется только `medbench.eval.save_run`. Для этой спеки:

- `approach = "encoder-ft"`, `model = checkpoint`;
- `params` = `TrainConfig.params` + `seed`;
- `usage = {"gpu_seconds": float, "gpu": "NVIDIA H100 …", "train_examples": int}`;
- `notes` содержит `group=<group_hash8>`, лучшую эпоху/шаг, долю обрезанных или разрезанных
  примеров; у `final` — `selection_commit=<sha>`.

Связи: `tune` и `final` одного seed одной конфигурации ⇒ одинаковый `config_hash`.

## LegacyRun — прогон PR #7 в группе

Файл: `configs/encoders/legacy_runs.yaml`: `{run_id, group_hash, seed, note}`. Только прогоны,
чей рецепт совпадает с точкой сетки (research R6). Прочие прогоны PR #7 остаются в реестре и в
его отчёте, но в выбор не входят.

## SeedGroup — конфигурация с её seed (вычисляется)

| Поле | Значение |
|---|---|
| `task`, `model`, `group_hash` | ключ |
| `runs` | `tune`-прогоны по seed |
| `mean`, `std`, `n_seeds` | по оценке задачи для Overall |
| `best_seed`, `best_run_id` | лучший dev seed (ничья → меньший seed) |

Состояния: `stage-a` (1 seed) → `stage-b` (≥ 3 seed, претендент) → `selected` (выбрана на
финал) → `final-done` (final сохранён). Переход в `selected` только через файл выбора.

## Selection — выбор до test

Файл: `reports/encoders/selection.json`, коммитится до первого нового `final`.

```json
{
  "rules_version": 1,
  "created_at": "…",
  "per_pair": {"<model>|<task>": {"group_hash": "…", "mean": 0.0, "std": 0.0, "n_seeds": 3, "best_seed": 128, "tune_run_id": "…"}},
  "dev_overall": {"<model>": 0.0},
  "single_model": {"model": "…", "tasks": {"<task>": {"group_hash": "…", "seed": 128, "tune_run_id": "…", "final_run_id": null}}},
  "composite": {"tasks": {"<task>": {"model": "…", "group_hash": "…", "seed": 128, "tune_run_id": "…", "final_run_id": null}}},
  "planned_finals": 0
}
```

Правила валидации: `planned_finals` ≤ 8 (не считая уже существующих final PR #7); у каждой
выбранной конфигурации `n_seeds` ≥ 3, кроме случая из FR-007 с пояснением; ни одна
конфигурация с существующим `final` не планируется повторно.

## OverallRow — строка Overall в сводке

Файл: `configs/encoders/overall_rows.yaml`; читается `medbench.eval.leaderboard`.

```yaml
- name: "encoder · RuBioRoBERTa (одна модель)"
  kind: single-model     # или composite
  role: final            # или tune — для dev-версии строки
  runs: {RuMedNLI: <run_id>, RuMedDaNet: <run_id>, RuMedNER: <run_id>, RuMedTop3: <run_id>, RuMedSymptomRec: <run_id>}
```

Валидация: пять задач `OVERALL_TASKS`; каждый `run_id` существует, его `task` и `role`
совпадают; для `single-model` у всех прогонов один `model`.
