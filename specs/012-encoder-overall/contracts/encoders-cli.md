# Contract: команды обучения, выбора и финала энкодеров

Код — `notebooks/encoders/src/rumed/` (расширение PR #7, FR-014a). Запуск — из корня репозитория
через окружение `uv` (research R2):

```bash
uv sync --group encoders                                  # только на GPU-машине
uv run --group encoders python -m rumed.<cmd> …           # PYTHONPATH задаёт pyproject (см. ниже)
```

`notebooks/encoders/src` добавляется в путь импорта через `[tool.pytest.ini_options] pythonpath`
и `PYTHONPATH` в `quickstart.md`; отдельного пакета не создаётся.

Где выполняется: **GPU** — `run`, `sweep`, `final`; **CPU (сервер или GPU-машина)** — `select`,
`report`, `uv run medbench eval leaderboard`.

## `rumed.run` — один прогон (GPU)

```text
python -m rumed.run --task {RuMedNLI|RuMedDaNet|RuMedNER|RuMedTop3|RuMedSymptomRec}
                    --model <key из configs/encoders/models.yaml>
                    --seed <int>
                    [--set key=value …]          # точка сетки; без --set — рецепт по умолчанию
                    [--ckpt-dir runs-ckpt/]       # вне git; по умолчанию ./runs-ckpt
                    [--dry-run]                   # проверить конфиг и данные без обучения
```

- Данные: `get_role(task, "train")` для обучения, `get_role(task, "tune")` для выбора эпохи.
  Роли `final` и `submit` команда не читает.
- Результат: прогон `tune` через `save_run` (`approach=encoder-ft`), лучший чекпоинт в
  `<ckpt-dir>/<task>/<model>/<group_hash8>-s<seed>/`, `summary.json` рядом с ним.
- Идемпотентность: если в `results/runs/` уже есть `tune` с тем же `config_hash`, команда
  завершается с кодом 0 и сообщением «уже есть <run_id>» (повтор только с `--force`).
- DaNet: `encoder_init` — NLI-чекпоинт той же модели и seed; если его нет — ошибка с подсказкой
  сначала обучить NLI.
- Коды выхода: 0 — успех/уже есть; 2 — ошибка конфигурации; 3 — нет данных/чекпоинта;
  4 — прогон не сошёлся (сохранён, помечен в `notes`).

## `rumed.sweep` — пакет прогонов (GPU)

```text
python -m rumed.sweep --task <T|all> --models <short|extended|passed|key,key>
                      --stage {a|b|select-extended}
                      [--budget-hours 40] [--dry-run]
```

- `a`: сетка из `configs/encoders/<task>.yaml` на seed 128; `b`: лучшая точка сетки (по dev) на
  seed 42 и 7; `select-extended`: NLI, seed 128, lr лучшей модели того же размера.
- Перед каждым прогоном печатает накопленные `usage.gpu_seconds` всех прогонов спеки; при
  превышении `--budget-hours × 0.8` останавливается и печатает порядок урезания (FR-022).
- `--dry-run` печатает план (прогоны, оценку времени) и ничего не запускает.

## `rumed.select` — выбор до test (CPU)

```text
python -m rumed.select [--write]          # без --write — только печать
```

- Читает `results/runs/` (`tune`, `encoder-ft`), `configs/encoders/legacy_runs.yaml`,
  `models.yaml`; применяет правила research R6; печатает таблицу «модель × задача»
  (mean ± std, n_seeds), dev-Overall моделей, главную и сборную строки, план финалов.
- `--write` пишет `reports/encoders/selection.json` и tune-версию строк в
  `configs/encoders/overall_rows.yaml`. Не трогает test.
- Ошибка, если план финалов > 8 или выбранная конфигурация имеет < 3 seed без пояснения.

## `rumed.final` — открыть test (GPU)

```text
python -m rumed.final --selection reports/encoders/selection.json [--dry-run]
```

- Предусловия (иначе код 2): `selection.json` закоммичен и не изменён в рабочей копии; для
  каждой задачи финала есть чекпоинт выбранного seed.
- Для каждой запланированной конфигурации без `final_run_id`: загрузить чекпоинт,
  предсказать `get_role(task, "final")`, `save_run(role="final")` с теми же `params` →
  тот же `config_hash`; `notes` — `selection_commit=<sha>`. Повторный final отклоняет сам
  `save_run` (спека 002).
- Записывает `final_run_id` в `selection.json` и final-версию строк в `overall_rows.yaml`.

## `rumed.report` — отчёт (CPU)

```text
python -m rumed.report
```

Пишет `reports/encoders/overall.md`: таблица dev «модель × задача», отбор расширенного списка,
test двух строк Overall против статьи (71.54) и TF-IDF, выводы по размеру и домену, GPU-часы по
моделям и задачам, индекс прогонов. Только чтение `results/runs/` и `selection.json`.

## Изменение `uv run medbench eval leaderboard`

Читает `configs/encoders/overall_rows.yaml` (если есть) и добавляет составные строки в таблицы
`final` и `tune`: подпись `name`, метрики из указанных прогонов, Overall по `OVERALL_TASKS`.
Некорректная строка (нет прогона, не та роль или задача, разные модели у `single-model`) —
ошибка с именем строки. Без файла поведение прежнее.
