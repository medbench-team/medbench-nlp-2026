# Research: энкодеры Никиты на пяти задачах и первый Overall

Дата: 2026-12-04. Источники: ветка `origin/006-encoder-finetune` (PR #7: код, `results/runs/*/meta.json`,
`reports/encoders/finetune.md`), API Hugging Face (`/api/models/<id>`, 2026-12-04), context7
(transformers v5.2, uv), код `src/medbench/{data,eval}`.

## R1. Чекпоинты (FR-009)

Проверены через `https://huggingface.co/api/models/<id>`; ревизия (`sha`) записывается в
`params.revision` каждого прогона, чтобы обновление модели на Hub не меняло результат.

| Модель в дорожной карте | Чекпоинт | Ревизия (10 зн.) | Размер | Список |
|---|---|---|---|---|
| RuBioRoBERTa | `alexyalunin/RuBioRoBERTa` | `217675e7df` | 355M | короткий |
| ruBERT-base (DeepPavlov) | `DeepPavlov/rubert-base-cased` | `4036cab694` | 180M | короткий |
| ruRoBERTa-large | `ai-forever/ruRoberta-large` | `5192d064ca` | 355M | короткий |
| RuModernBERT | `deepvk/RuModernBERT-base` | `797f7ff2a4` | 150M | короткий |
| RuBioBERT | `alexyalunin/RuBioBERT` | `71ae05adc1` | base | расширенный |
| SapBERT (XLM-R) | `cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR` | `47b6bd041b` | 278M | расширенный |
| ruBERT-large | `ai-forever/ruBert-large` | `efdc76b467` | large | расширенный |
| ruELECTRA | `ai-forever/ruElectra-large` | `558aeaa464` | large | расширенный |
| sbert_large_nlu_ru | `ai-forever/sbert_large_nlu_ru` | `89deeaa197` | 427M | расширенный |
| mmBERT | `jhu-clsp/mmBERT-base` | `c595503543` | base | расширенный |

- **Decision**: для ruBERT-base берём DeepPavlov (как в дорожной карте и в статье — RuBERT), для
  ruELECTRA — large (сравнима с остальными large), для SapBERT и mmBERT — base (large-версии
  есть, но в отборе на одном seed они съели бы бюджет двух base-моделей; если base пройдёт отбор
  с запасом, large добавляется отдельным решением).
- **Alternatives**: `ai-forever/ruBert-base` вместо DeepPavlov — тот же класс модели, но в статье
  RuMedBench сравнивается RuBERT DeepPavlov; `ruElectra-medium` — меньше всех остальных, мало
  информативен; английский `answerdotai/ModernBERT-base` — только ориентир (не обучаем).

## R2. Окружение на GPU-машине (FR-014, конституция V)

- **Decision**: одно окружение `uv`: новая необязательная группа зависимостей `encoders` в
  `pyproject.toml` — `torch` (CUDA-колёса из явного индекса PyTorch `cu124`, только Linux),
  `transformers>=4.46,<6`, `accelerate`. Группа **не** входит в `default-groups`: на сервере
  `uv sync` её не ставит, на GPU-машине — `uv sync --group encoders`. Так скрипты обучения
  напрямую импортируют `medbench.data.get_role` и `medbench.eval.save_run`.
- **Rationale**: PR #7 учил в отдельном venv и читал сырые файлы из `MEDBENCH_ROOT`, а прогоны
  импортировал вручную (`code_commit: imported-from-mednlp`). Одно окружение даёт: роли с
  исключёнными дубликатами test (ADR-014), настоящий `code_commit` в `meta.json`, lock-файл
  (конституция II). Индекс PyTorch объявлен `explicit = true` — остальные пакеты по-прежнему с PyPI
  (context7, uv: «Using a PyTorch index»).
- **Alternatives**: venv из `notebooks/encoders/requirements.txt` + `pip install -e .` — два
  способа установки, нет lock; Colab-ноутбук — не тянет 40 ч и обрывается сессиями.
- `seqeval` не нужен: NER-метрики уже в `medbench.eval` (спека 002).

## R3. Данные — только через роли (FR-001, CLAUDE.md)

- **Decision**: `rumed.data` получает источник «роли»: `get_role(task, "train"|"tune"|"final")`.
  Чтение `private_test` невозможно по построению (роль `submit` не запрашивается).
  `MEDBENCH_ROOT` остаётся только для воспроизведения старых прогонов PR #7.
- **Rationale**: в сырых train есть дубликаты test (RuMedNER 28, SymptomRec 1). Роли их
  исключают; без этого NER-финал был бы с утечкой.
- **Следствие для PR #7**: его прогоны Top3/SymptomRec учились на сырых train (1 дубликат
  SymptomRec) — переиспользуются как есть, расхождение записывается в отчёт; NLI/DaNet/Top3
  дубликатов не имеют. Финал SymptomRec, если его конфигурация из PR #7, переобучается по
  ролям — это новая конфигурация (`data_source: roles`), её test открывается впервые.

## R4. NER — разметка токенов (FR-006, Edge Cases)

- **Decision**: `AutoModelForTokenClassification`, 13 меток (`O` + B/I × 6 типов из
  `NER_TAGS`). Токенизация уже разбитых на слова предложений (`is_split_into_words=True`, быстрый
  токенизатор, `word_ids()`); метка ставится на первый сабтокен слова, остальные — `-100`
  (игнор в CrossEntropy; context7, transformers v5.2). Предсказание слова — argmax первого
  сабтокена. Для BPE-токенизаторов RoBERTa-семейства — `add_prefix_space=True`.
- Предложения длиннее окна (512) режутся на куски по словам с перекрытием 32 слова; метка слова
  берётся из куска, где слово дальше от края. Доля таких предложений — в `summary.json` и отчёте.
- Валидность: число предсказанных меток = числу слов (проверяет `medbench.eval` при сохранении).
- Выбор чекпоинта по эпохам — по dev-оценке Overall NER = (Acc по токенам + micro-F1)/2,
  посчитанной `medbench.eval.metrics`.
- **Alternatives**: CRF-слой поверх энкодера — +зависимость, в статье его нет; разметка всех
  сабтокенов — усложняет декодирование, выигрыш в литературе не стабилен.

## R5. Рецепты и сетка подбора (FR-007, FR-010, FR-011)

Подбор в две стадии на `tune`: **A** — сетка на seed 128; **B** — лучшая точка сетки (по
dev-оценке задачи) на seed 42 и 7. Seed 128 совпадает с PR #7 — его прогоны идут как стадия A.

| Задача | Рецепт по умолчанию | Сетка A |
|---|---|---|
| RuMedNLI | pair, len 256, bs 16, linear warmup 6%, ≤ 25 эпох, patience 5, выбор по acc | lr ∈ {2e-5, 3e-5} (base), {1e-5, 2e-5} (large) |
| RuMedDaNet | цикл ноутбука статьи (len 512, 75% окна под контекст, bs 10, OneCycle, BCE, 25 эпох, wd 0) с энкодером из NLI-чекпоинта **той же модели и того же seed** | без сетки: lr 2e-5 (как PR #7) |
| RuMedTop3 | single, len 256, bs 16, ≤ 20 эпох, patience 4, выбор по (acc+hit3)/2 | lr ∈ {2e-5, 3e-5}; веса классов ∈ {нет, sqrt-обратная частота} |
| RuMedSymptomRec | single, len 128, bs 16, ≤ 20 эпох, patience 5, выбор по (acc+hit3)/2 | как Top3 |
| RuMedNER | tokens, len 256, bs 16, linear warmup 6%, ≤ 15 эпох, patience 4, выбор по (acc+f1)/2 | lr ∈ {3e-5, 5e-5} (base), {2e-5, 3e-5} (large) |

- Всё в fp32 (PR #7: bf16 не учит RuBioRoBERTa). Чекпоинт — лучший по dev-метрике задачи,
  не по loss.
- Метрика выбора внутри прогона для Top3/SymptomRec меняется с acc (PR #7) на (acc+hit3)/2 —
  ровно то, что входит в Overall. Прогоны PR #7 этим отличаются и остаются стадией A только для
  своей точки сетки.
- **Alternatives**: Optuna-поиск — дорого в бюджете 40 ч; больше seed — урезано бюджетом
  (clarify Q2).

## R6. Группы seed, выбор и финал (FR-002, FR-002a, FR-003, FR-007a)

- **Конфигурация** = `params` без `seed`; её ключ `group_hash` = sha256 канонического JSON этих
  `params` + модель + задача. Прогон = конфигурация + seed; `config_hash` (спека 002) по-прежнему
  считается из полных `params` с seed — так `tune` и `final` одного seed имеют один хеш.
- В `params` новых прогонов — только то, что задаёт ответы (модель, ревизия, рецепт,
  гиперпараметры, seed, источник данных); найденное по ходу (лучшая эпоха, шаг) — в `notes`.
  У PR #7 в `params` есть `best_global_step` и `source_dir`, поэтому его прогоны привязываются к
  группам явным списком `configs/encoders/legacy_runs.yaml`.
- **Правила выбора** (пишутся в `reports/encoders/selection.json` и коммитятся до первого test):
  1. оценка задачи = формула Overall для задачи (среднее двух метрик или одна);
  2. оценка конфигурации = среднее по её seed (≥ 3 для претендентов);
  3. лучшая конфигурация пары «модель × задача» = max среднего; ничья → меньший разброс → меньше
     эпох;
  4. dev-Overall модели = среднее пяти лучших конфигураций; модель главной строки = max; ничья →
     меньшая модель;
  5. сборная строка = на задачу max среди всех моделей; ничья → конфигурация главной строки;
  6. на test — seed с лучшим dev в выбранной конфигурации; ничья → меньший номер seed;
  7. если у этого seed уже есть final (PR #7) — берётся он.
- **Доказательство порядка**: коммит с `selection.json` раньше коммита с первым новым
  `final`; хеш коммита выбора записывается в `notes` каждого нового final.

## R7. Строки Overall в сводке (FR-017)

- `_our_rows` в `medbench.eval.leaderboard` группирует по `(approach, model, config_hash)`, а у
  разных задач разные хеши — Overall никогда не соберётся.
- **Decision**: файл `configs/encoders/overall_rows.yaml` — список строк
  `{name, kind: single-model|composite, runs: {task: run_id}}`; `build_leaderboard` читает его и
  добавляет строки в таблицу `final` (и аналогично для `tune` — по dev). Проверка: все `run_id`
  существуют, роль совпадает, задача совпадает, пять задач на месте.
- **Alternatives**: общий `config_hash` для всех задач модели — ломает правило «один final на
  конфигурацию»; ручная правка `leaderboard.md` — не воспроизводимо.

## R8. Бюджет GPU (FR-022, SC-009)

Оценка на H100 fp32 из PR #7 (время прогона: NLI base ≈ 8 мин, large ≈ 20; DaNet ≈ 15; Top3 и
SymptomRec ≈ 5–10; NER оценён как Top3).

| Блок | Прогонов | ≈ GPU-ч |
|---|---|---|
| Короткий список, стадия A (без уже готовых в PR #7) | ≈ 40 | 9 |
| Короткий список, стадия B (2 доп. seed × 20 пар) | 40 | 9 |
| Отбор расширенного списка на NLI (6 моделей × 1 seed × лучшая lr своего размера) | 6 | 1.5 |
| Прошедшие отбор на остальных задачах (оценка: 3 модели × 4 задачи × 3 seed) | 36 | 9 |
| Финалы (≤ 8 предсказаний test) и переобучение SymptomRec по ролям | ≤ 11 | 1 |
| Запас на неудачи и окружение | — | 10 |
| **Итого** | | **≈ 40** |

- Учёт: каждый прогон пишет `usage.gpu_seconds` и имя GPU в `meta.json`; отчёт суммирует. При
  достижении 32 ч — порядок урезания из FR-022.
- На A100 время ≈ ×1.5–2: бюджет тогда покрывает короткий список, финалы и отбор, а «прошедшие
  отбор» урезаются первыми.

## R9. Чекпоинты на GPU-диске

- Финал предсказывает test **после** выбора, из сохранённого чекпоинта выбранного seed —
  `--eval-test` во время обучения (как в PR #7) не используется.
- Хранить: лучший чекпоинт каждого прогона, пока не закрыты финалы (≈ 100 прогонов ×
  0.6–1.4 ГБ ≈ 100 ГБ; при нехватке — удалять чекпоинты конфигураций, проигравших на dev,
  сразу после стадии B). NLI-чекпоинты нужны DaNet. Веса в git и в облако проекта не уходят.

## R10. Отбор расширенного списка (FR-008)

- **Decision**: отборочная задача — RuMedNLI, seed 128, lr — лучшая из сетки A для модели
  того же размера в коротком списке. Модель проходит, если её dev ≥ (лучшее среднее NLI короткого
  списка − 1 п.п.). Прошедшие — полный протокол на остальных задачах.
- **Rationale**: NLI — самая большая выборка с парой текстов, разброс seed на ней меньше всего
  (PR #7); 1 п.п. — порог из research PR #7 (R1) для «стоит ли продолжать».
- **Alternatives**: отбор по DaNet — разброс seed 2+ п.п. на 256 примерах, отбор был бы шумом.
