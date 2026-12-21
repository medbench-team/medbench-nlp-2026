# RAG через LiteLLM или совместимый с OpenAI сервер

Модуль использует [medbench.data](../data/README.md) и [medbench.eval](../eval/README.md).
Он передаёт серверу тексты заданий, а при поиске также тексты примеров и карточек.
Используйте одобренные для этих данных серверы. Все команды выполняются из корня проекта.

## Подготовка

После `uv sync` и `uv run medbench data download` задайте переменные окружения
или положите их в локальный `.env`. Переменные процесса имеют приоритет.

```dotenv
OPENAI_BASE_URL=https://proxy.example.org/v1
OPENAI_API_KEY=
OPENAI_MODEL=qwen/qwen3.5-9b
EMBEDDING_MODEL=
```

Укажите реальный URL, ключ и доступные алиасы. Для отдельного сервера эмбеддингов
задайте `EMBEDDING_BASE_URL` и `EMBEDDING_API_KEY`. Для фиксации версий используйте
`OPENAI_MODEL_REVISION` и `EMBEDDING_MODEL_REVISION`. Значения ключей в YAML не нужны.

Для knowledge и hybrid необходимы два внешних файла в `data/knowledge/`.

- `kb02-clinical-v1.jsonl` содержит по одной карточке на строку с непустыми строковыми полями
  `id`, `title`, `text`, `source_url`. Идентификаторы уникальны.
- `kb02-clinical-v1.manifest.json` содержит `knowledge_id` со значением `kb02-clinical-v1`
  и `sha256` с контрольной суммой файла JSONL из той же версии базы.

## Запуск

```bash
uv run medbench rag models
uv run medbench rag models --embeddings
uv run medbench rag run --limit 5
uv run medbench rag run --config configs/rag/hybrid.yaml --limit 5
uv run medbench rag run --all-modes --task RuMedNLI --role tune
uv run medbench rag report
```

По умолчанию запускается [zero-shot](../../../configs/rag/zero_shot.yaml).
Режим [knowledge](../../../configs/rag/knowledge.yaml) ищет карточки.
[Hybrid](../../../configs/rag/hybrid.yaml) добавляет примеры из train с исключением
совпадающих исходных записей. Поиск выбирает до 10 кандидатов из каждого источника,
затем сокращает контекст до 4 500 символов, отбрасывая целые блоки.
Можно повторять `--model` и `--task`. Для RuMedTest доступна только роль submit
без примеров из train. Для final выбирайте одну зафиксированную конфигурацию.
Режимы `--limit` и `--all-modes` доступны только на tune.

## Артефакты

- Пробный запуск с `--limit` заполняет локальный кэш, но не регистрирует прогон.
- Полные запуски используют `save_run` в `results/runs/`. Дополнительный файл
  `rag.json` хранит метрики по классам. Для submit меток нет.
- В `results/rag/` создаются локальные сводки и списки найденных ID.
  При смене `--results-dir` используйте тот же каталог в команде `report`.
  Для сборки сабмита используйте штатный `medbench eval submit`.
- [Исторические результаты](../../../reports/rag/experiments.md) сохранены отдельно.
