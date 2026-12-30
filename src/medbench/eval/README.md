# medbench.eval

Оценка результатов на RuMedBench: метрики ровно как в официальном `code/eval.py`, хранение
прогонов, сводная таблица против previous art и сабмит на medbench.ru.

## Метрики

| Задача | Метрика |
|---|---|
| RuMedNLI, RuMedDaNet (статья и сайт) | Accuracy |
| RuMedTop3, RuMedSymptomRec (статья) | Acc и Hit@3 |
| RuMedNER (статья) | Acc по токенам и micro-F1 по сущностям |
| RuMedTest (сайт) | локально не оценивается — меток нет, качество считает только сайт |
| **Overall** | среднее пяти задач статьи (без RuMedTest); только если есть все пять |

## Быстрый старт

```bash
uv run medbench eval paper                                    # убедиться, что метрики считаются верно
uv run medbench eval score preds.jsonl --task RuMedNLI        # посмотреть метрики на dev
uv run medbench eval leaderboard                              # собрать сводную таблицу
```

## Команды

| Команда | Зачем |
|---|---|
| `uv run medbench eval paper` | Пересчитать Table 3 статьи по официальным предсказаниям её моделей — проверка, что наши метрики совпадают с авторскими (± 0.01). |
| `uv run medbench eval score <preds> --task T [--role R]` | Проверить ответы и показать метрики, **ничего не сохраняя**. Для экспериментов. |
| `uv run medbench eval save <preds> --task T --role R --approach A [--model M] [--params P]` | Проверить, посчитать и **сохранить** прогон в `results/runs/<run_id>/` (`preds.jsonl` + `meta.json`). |
| `uv run medbench eval rescore results/runs/<run_id>` | Пересчитать метрики сохранённого прогона и сверить с `meta.json` — проверка воспроизводимости. |
| `uv run medbench eval leaderboard` | Собрать `results/leaderboard.{md,json}`: наши финальные прогоны рядом с previous art, отдельно — прогоны на `tune` и закрытый test сайта. |
| `uv run medbench eval submit [--run ID …] [--naive-fill]` | Собрать zip для medbench.ru в `results/submissions/`. |

Бейзлайны и LLM (`uv run medbench baselines run`, `uv run medbench llm run`) сохраняют прогоны
сами. `uv run medbench eval score` и `uv run medbench eval save` руками нужны для ответов, полученных вне сервера (например, из Colab).

## Параметры

### `--task` — задача (`uv run medbench eval score`, `uv run medbench eval save`)

`RuMedNLI`, `RuMedDaNet` (статья и сайт); `RuMedNER`, `RuMedTop3`, `RuMedSymptomRec` (статья);
`RuMedTest` (сайт).
RuMedTest оценить нельзя (меток нет) — только `uv run medbench eval save --role submit`.

### `--role` — на каком сплите (`uv run medbench eval score`, `uv run medbench eval save`)

| Роль | Сплит | Зачем | `uv run medbench eval score` | `uv run medbench eval save` |
|---|---|---|---|---|
| `train` | train | обучение; метрика — только чтобы заметить переобучение | ✓ | — |
| `tune` | dev | подбор моделей, промптов, параметров | ✓ (по умолчанию) | ✓ |
| `final` | test | итоговая оценка, сравнение со статьёй — один раз на конфигурацию | ✓ | ✓ |
| `submit` | private_test | ответы для medbench.ru — меток нет, метрик нет | — | ✓ |

```bash
uv run medbench eval score preds.jsonl --task RuMedNLI --role train   # переобучение?
uv run medbench eval score preds.jsonl --task RuMedNLI                # dev
uv run medbench eval save preds.jsonl --task RuMedNLI --role final --approach A --model M
```

`uv run medbench eval score --role final` технически доступен, но test смотрят один раз на готовую конфигурацию —
сразу через `uv run medbench eval save`; подбирать по нему нельзя.

### `--approach`, `--model`, `--params` — чем получены ответы (`uv run medbench eval save`)

Из этих полей считается `config_hash`; в сводной таблице прогон подписан как
`approach · model · hash8`.

| Параметр | Что писать | Примеры |
|---|---|---|
| `--approach` | семейство метода, коротко | `naive`, `linear`, `llm-zero-shot`, `llm-few-shot`, `encoder-ft` |
| `--model` | конкретная модель; `-` (по умолчанию), если модели нет | `glm-5.3`, `alexyalunin/RuBioRoBERTa`, `-` |
| `--params` | путь к JSON-файлу с параметрами, от которых зависят ответы | `rubioroberta_nli.json` |

```bash
uv run medbench eval save preds.jsonl --task RuMedNLI --role final \
    --approach encoder-ft --model alexyalunin/RuBioRoBERTa --params rubioroberta_nli.json
```

- `approach` попадает в имя папки прогона — без пробелов и `/`.
- В `params` — всё, что меняет ответы: гиперпараметры, seed, версия промпта, число few-shot
  примеров.
- На `tune` и `final` указывайте одно и то же: тогда у конфигурации один `config_hash`, и правило
  «один final на конфигурацию» работает.

### `--justification`, `--notes` — пояснения (`uv run medbench eval save`)

| Параметр | Когда |
|---|---|
| `--justification "почему"` | Повторный `final` той же конфигурации (например, исправлен баг). Без него повтор отклоняется; в таблице такой прогон помечен †. |
| `--notes "…"` | Любой комментарий к прогону — сохраняется в `meta.json`. |

### `--run`, `--naive-fill` — состав архива (`uv run medbench eval submit`)

Архив содержит RuMedDaNet, RuMedNLI и RuMedTest.

| Параметр | Что делает |
|---|---|
| — | Берёт последний submit-прогон каждой задачи. |
| `--run <run_id>` | Взять конкретный прогон; можно повторять для разных задач. |
| `--naive-fill` | Для задач без прогона подставить наивный ответ (`да` / `neutral` / `1`); без флага такие задачи пропускаются. |

## Формат ответов

`preds.jsonl` — по строке на каждый пример роли, каждый `id` ровно один раз:

```json
{"id": "a1b2", "prediction": "entailment"}
{"id": "c3d4", "prediction": "нет", "invalid": true, "raw": "Сложно сказать…"}
```

`invalid: true` — ответ модели не распознан и подставлена резервная метка; `raw` — сырой ответ
для разбора ошибок.

## Правила

- Результаты сохраняются **только** через `uv run medbench eval save` (или `save_run` из кода) — так у каждого прогона
  есть конфигурация, коммит кода и версия данных.
- На `final` (открытый test) — один прогон на конфигурацию; повтор — только с `--justification`.
- Открытый test и закрытый test сайта — разные наборы примеров: их цифры в одной таблице не
  смешиваются.
- Previous art (цифры статей) — в `configs/previous_art.yaml`.
