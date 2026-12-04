# Feature Specification: Дообучение энкодеров на RuMedBench

**Feature Branch**: `006-encoder-finetune`

**Created**: 2026-12-01

**Status**: In progress

**Input**: Спека 006 из `docs/ROADMAP.md`: дообучение RuBioRoBERTa, ruRoBERTa-large и
RuModernBERT на текстовых задачах RuMedBench. Подбор только по dev, открытый test один раз
на выбранную конфигурацию.

## Контекст

- Спеки 001 и 002 задают роли данных и формат прогона `results/runs/<run_id>/{preds.jsonl,meta.json}`.
  Семейство метода для энкодеров в `src/medbench/eval/README.md` называется `encoder-ft`.
- На сервере проекта нет GPU. Конституция относит дообучение на Colab/Kaggle: в репозиторий
  попадают скрипты и `preds.jsonl`, не веса.
- Обучение уже проведено на одной H100, fp32. Этот документ фиксирует, что именно считается
  результатом спеки и какие ограничения на test остаются в силе.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Сравнить энкодеры на dev (Priority: P1)

Участник видит в `reports/encoders/finetune.md` и в таблице «разработка» сводки, какой энкодер
и какой рецепт лучше на открытом dev, без обращения к test.

**Why this priority**: выбор модели и гиперпараметров идёт только по dev.

**Independent Test**: открыть отчёт и строки `encoder-ft` в `results/leaderboard.md` с ролью `tune`.

**Acceptance Scenarios**:

1. **Given** сохранённые прогоны, **When** участник читает отчёт, **Then** для RuMedNLI, RuMedDaNet,
   RuMedTop3 и RuMedSymptomRec есть таблица dev-метрик и ссылка на `run_id`.
2. **Given** несколько рецептов одной модели, **When** строится сводка, **Then** у каждого рецепта
   свой `config_hash`, и они не затирают друг друга.

### User Story 2 - Один final на выбранную конфигурацию (Priority: P1)

Участник видит ровно один открытый test для выбранной конфигурации NLI и один для выбранной
конфигурации DaNet. У `tune` и `final` этой конфигурации один `config_hash`.

**Why this priority**: конституция, принцип I. Повторный test ради лучшей цифры запрещён.

**Independent Test**: в `results/runs/` ровно два каталога `encoder-ft` с ролью `final`.

**Acceptance Scenarios**:

1. **Given** финальный чекпоинт NLI, **When** смотрим final, **Then** это RuBioRoBERTa, test 83.19,
   `config_hash` начинается с `8a8d53c4`, тот же, что у dev-прогона.
2. **Given** финальный чекпоинт DaNet, **When** смотрим final, **Then** это перенос энкодера с NLI,
   seed 128, test 76.17, `config_hash` начинается с `7ffa35f7`, тот же, что у dev-прогона.
3. **Given** Top3 и SymptomRec, **When** ищем final, **Then** его нет: test этих задач не открывался.

### Edge Cases

- Старый summary DaNet с `best_dev_accuracy` около 0.693 хранит eval loss. В реестр записана
  accuracy 50%, не 69%.
- Прогон Top3 RuBioRoBERTa с lr 3e-5 остановился на большинстве класса (10.26 / 21.11). Он
  сохранён как отрицательный результат, не как лучшая модель.
- Ансамбль двух сидов DaNet не имеет отдельного `preds.jsonl`: в отчёте он равен лучшему сиду
  (75.78) и в реестр прогонов не входит.
- bf16 на этом стеке не учит RuBioRoBERTa. Отдельного прогона в реестре нет, вывод записан в отчёте.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Скрипты обучения MUST лежать в `notebooks/encoders/` и MUST NOT читать `private_test`.
- **FR-002**: Каждый сохранённый прогон MUST иметь `preds.jsonl` и `meta.json` по схеме спеки 002,
  с `approach=encoder-ft`.
- **FR-003**: `params` MUST включать всё, что меняет ответы: модель задаётся полем `model`,
  в `params` входят seed, lr, длина, рецепт. `tune` и `final` одной конфигурации MUST иметь
  одинаковые `params` и один `config_hash`.
- **FR-004**: Отчёт `reports/encoders/finetune.md` MUST содержать таблицы метрик, выводы и
  индекс `run_id`. Машиночитаемый список: `reports/encoders/runs.json`.
- **FR-005**: Веса моделей MUST NOT коммититься.
- **FR-006**: Открытый test Top3, SymptomRec и повторный test NLI или DaNet MUST NOT запускаться
  в рамках этой ветки.

## Success Criteria *(mandatory)*

- **SC-001**: В реестре есть dev-прогоны трёх энкодеров на NLI и лучшие dev-прогоны на DaNet,
  Top3 и SymptomRec.
- **SC-002**: Final-прогонов `encoder-ft` ровно два, и их `config_hash` совпадает с выбранным dev.
- **SC-003**: Участник может восстановить цифры отчёта по `results/runs/` без весов модели.

## Assumptions

- multilingual-e5, RuMedNER и LoRA в эту ветку не входят. Статус спеки в дорожной карте остаётся
  «в работе», пока эти части не закрыты или не вычеркнуты отдельным решением.
- Метрики посчитаны тем же правилом, что официальный `eval.py`: accuracy и Hit@3 как доля
  попаданий, Hit@3 смотрит на множество из трёх меток.
