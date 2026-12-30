# medbench.llm

«Потолок LLM»: сколько дают крупные облачные модели без обучения (zero-shot) на RuMedNLI,
RuMedDaNet (статья и сайт) и RuMedTest (сайт). Модели — Ollama Cloud через LangChain
`ChatOllama`, каждый пример проходит граф LangGraph. Результаты сохраняются через
`medbench.eval`, как у всех подходов.

## Подготовка

Нужен ключ Ollama Cloud в файле `.env` в корне репозитория (файл в git не попадает):

```bash
OLLAMA_API_KEY=...
```

Ключ не печатается в логах и не сохраняется ни в кеш, ни в результаты.

## Быстрый старт

```bash
uv run medbench llm models                     # ключ работает, модели из конфига есть в облаке
uv run medbench llm run --limit 20             # пробный запуск на 20 примерах, ничего не сохраняет
uv run medbench llm run                        # все модели, NLI + DaNet, роль tune (dev)
uv run medbench llm report                     # сравнить модели между собой и с бейзлайнами
```

## Команды

| Команда | Зачем |
|---|---|
| `uv run medbench llm models` | Показать каталог Ollama Cloud и проверить, что все модели из `configs/llm_ceiling.yaml` в нём есть. |
| `uv run medbench llm run [--model M …] [--task T …] [--role R …]` | Прогнать модели по примерам роли и сохранить прогоны в `results/runs/`. |
| `uv run medbench llm report` | Отчёт по прогонам на `tune`: точность, доля нераспознанных ответов, токены, задержка, сравнение с бейзлайнами и previous art → `reports/llm/ceiling.{md,json}`. |

## Параметры `uv run medbench llm run`

| Параметр | Значения | По умолчанию |
|---|---|---|
| `--model` | модель из каталога, например `glm-5.3`; можно повторять | все модели из конфига |
| `--task` | `RuMedNLI`, `RuMedDaNet`, `RuMedTest`; можно повторять | `RuMedNLI`, `RuMedDaNet` |
| `--role` | `tune` (dev), `final` (test), `submit` (сайт); можно повторять | `tune` |
| `--limit N` | пробный запуск на первых N примерах: точность печатается, ничего не сохраняется | — |
| `--concurrency N` | сколько запросов одновременно, 1–16 (меньше — если облако отвечает 429) | из конфига (4) |
| `--justification "почему"` | повторный `final` той же конфигурации | — |

```bash
uv run medbench llm run --model glm-5.3 --task RuMedNLI --role final
uv run medbench llm run --model glm-5.3 --task RuMedTest --task RuMedNLI --task RuMedDaNet --role submit
```

Пропуски печатаются как `skip`: для RuMedNER, RuMedTop3, RuMedSymptomRec промптов нет; у
RuMedTest есть только роль `submit`; повторный `final` без `--justification` не сохраняется.

## Конфигурация — `configs/llm_ceiling.yaml`

| Поле | Что задаёт |
|---|---|
| `models` | список моделей для прогона |
| `prompt_version` | версия промптов (сейчас `v1`) |
| `generation` | `temperature: 0`, рассуждение включено, до 8192 токенов на ответ |
| `concurrency` | параллельные запросы |
| `format_retries` | сколько раз переспросить модель, если ответ не распознан (2) |
| `http_retries`, `timeout_s` | повторы при сетевых сбоях (5, с паузами 1–16 с) и таймаут запроса |
| `fallback` | резервная метка, если ответ так и не распознан: `neutral` / `да` / `1` |
| `cache_path` | где лежит кеш ответов |

Изменение `prompt_version`, `generation`, `format_retries` или `fallback` создаёт новую
конфигурацию (новый `config_hash`) — её можно заново прогнать на `final`.

## Как получается ответ

1. Промпт просит рассуждать и закончить строкой `Ответ: …` (облако игнорирует JSON-схемы, поэтому
   формат держит сам промпт — ADR-020).
2. Из текста извлекается метка; понимаются синонимы («следует» → `entailment`, yes → `да`).
3. Не распознано — модель переспрашивают (до 2 раз); не помогло — резервная метка и
   `invalid: true` в `preds.jsonl`.

## Кеш

Все ответы моделей хранятся в `data/llm_cache/cache.sqlite` (вне git). Повторный прогон с тем же
промптом и параметрами бесплатен и мгновенен, прерванный прогон продолжается с того же места.
Сетевые ошибки в кеш не попадают.

## Правила

- Модели и промпты выбираем только по `tune`; на `final` — один прогон на конфигурацию.
- Каждый пример — один запрос к облаку (до трёх, если ответ не распознан), с длинным
  рассуждением. Полный прогон одной модели на роль — тысячи запросов: учитывайте квоту Ollama и
  начинайте с `uv run medbench llm run --limit 20`.
- Текущие результаты — в `reports/llm/ceiling.md` (dev) и `results/leaderboard.md` (test).
