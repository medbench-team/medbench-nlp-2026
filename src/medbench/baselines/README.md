# medbench.baselines

Простые модели из статьи RuMedBench — точка отсчёта для всех остальных подходов. Если наши цифры
совпадают со статьёй, значит данные (`medbench.data`) и метрики (`medbench.eval`) работают верно.

## Быстрый старт

```bash
uv run medbench baselines run                  # обе модели, все задачи, роль tune (dev)
uv run medbench baselines run --role final     # один финальный прогон на открытом test
uv run medbench baselines report               # сверка со статьёй
```

Один прогон — около 7 минут на роль и до 1.2 ГБ памяти: запускайте по одному.

## Команды

| Команда | Зачем |
|---|---|
| `uv run medbench baselines run [--approach A] [--task T …] [--role R …]` | Обучить модель один раз на train, ответить на примеры ролей и сохранить прогоны в `results/runs/` (через `medbench.eval`). |
| `uv run medbench baselines report` | Сравнить последние финальные прогоны с таблицей статьи → `reports/baselines/reproduction.{md,json}`. |

## Параметры `uv run medbench baselines run`

| Параметр | Значения | По умолчанию |
|---|---|---|
| `--approach` | `naive`, `linear`, `all` | `all` |
| `--task` | любая задача; можно повторять | все задачи |
| `--role` | `tune` (dev), `final` (test), `submit` (сайт); можно повторять | `tune` |
| `--justification "почему"` | повторный `final` той же конфигурации | — |

```bash
uv run medbench baselines run --approach linear --task RuMedNLI --role tune --role final
uv run medbench baselines run --role submit    # ответы для medbench.ru
```

Пропуски — это нормально, они печатаются как `skip`:
- `linear` не умеет RuMedTest (нет train);
- у RuMedNER, RuMedTop3, RuMedSymptomRec нет роли `submit` (их нет на сайте);
- повторный `final` без `--justification` не сохраняется.

## Модели

| Задача | `naive` — ответ без чтения текста | `linear` — классическое ML |
|---|---|---|
| RuMedNLI, RuMedDaNet | самая частая метка train | TF-IDF (символы 3–8) + LogReg one-vs-rest, C=10 |
| RuMedTop3, RuMedSymptomRec | три самых частых кода | то же, три самых вероятных кода |
| RuMedNER | самый частый тег слова в train, незнакомое → `O` | CRF по признакам слова и соседей |
| RuMedTest | всегда вариант 1 | — |

Гиперпараметры взяты из официального `code/linear_models`, seed 128. Параметры общие для всех
задач, поэтому у каждой модели один `config_hash`: naive `0f161807`, linear `d8d9ccfb`.

## Результат

Открытый test, допуск: naive ≤ 0.01 п.п., linear ≤ 1 п.п. — **в допуске 14 из 15**.

| | Наше Overall | Статья |
|---|---|---|
| naive | 35.50 | 35.21 |
| linear | 57.99 | 58.46 |

Почему не всё совпало до сотых (подробно — в `reports/baselines/reproduction.md`):
- из train убраны точные дубликаты test (ADR-014);
- код naive в статье не опубликован, правило для NER восстановлено по его ответам (ADR-018);
- другая версия scikit-learn и `max_iter` (ADR-019).
