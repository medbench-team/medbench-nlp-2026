# medbench.data

Данные открытого бенчмарка RuMedBench ([sb-ai-lab/MedBench](https://github.com/sb-ai-lab/MedBench)
@ `dd57f4f`): загрузка, проверка целостности, отчёты для раздела Dataset.

Что и откуда качать, контрольные суммы и число строк зафиксированы в `configs/data.yaml`.
Данные кладутся в `data/` и в git не попадают.

## Быстрый старт

```bash
uv run medbench data download   # скачать и проверить все файлы (нужна сеть, один раз)
uv run medbench data verify     # убедиться, что локальные данные целы (без сети)
```

## Команды

| Команда | Зачем |
|---|---|
| `uv run medbench data download` | Скачать 18 файлов шести задач и сразу проверить их. Уже скачанные и проверенные файлы пропускаются; `--force` — скачать заново. |
| `uv run medbench data verify` | Офлайн-проверка перед работой: файлы на месте, sha256, число строк и формат совпадают с конфигом. `--no-check-sha` — быстрее, без подсчёта хешей. |
| `uv run medbench data stats` | Статистика датасета: размеры сплитов (со сверкой со статьёй), распределение меток, длины текстов → `reports/data/stats.{md,json}` и графики `length_<task>.png`. |
| `uv run medbench data overlap` | Сверка с данными сайта medbench.ru (`data/MedBench_data/`, если есть): какие примеры совпадают и не расходятся ли метки → `reports/data/overlap.{md,json}`. |

У всех команд есть `--config` — путь к другому конфигу данных.

## Использование в коде

Примеры получают только по роли, файлы напрямую не читают:

```python
from medbench.data import get_role

train = get_role("RuMedNLI", "train")   # обучение
dev = get_role("RuMedNLI", "tune")      # подбор моделей и промптов
test = get_role("RuMedNLI", "final")    # один финальный прогон
```

Роль `submit` — примеры для сабмита на medbench.ru (меток нет). Из train и tune автоматически
убраны дубликаты test; новая утечка останавливает работу с ошибкой.

## Важно

- Подбирать что-либо можно только на `tune` (открытый dev). Метки test для подбора не используются.
- dev сайта medbench.ru — это открытый test, поэтому данные сайта нужны только для сверки (`uv run medbench data overlap`).
- У RuMedTest меток нет нигде: качество — только сабмитом на сайт.
