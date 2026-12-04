# Дообучение энкодеров (спека 006)

Скрипты, которыми на одной H100 считались RuBioRoBERTa, RuModernBERT-base и ruRoberta-large.
Веса в репозиторий не кладутся: здесь код и команда запуска. Цифры и ответы лежат в
`reports/encoders/finetune.md` и `results/runs/`.

Обучение шло в отдельном venv, не в системном Python. Стек: torch 2.6 (cu124), transformers 5.x,
fp32. bf16 для RuBioRoBERTa на этом стеке не учится.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r notebooks/encoders/requirements.txt
export MEDBENCH_ROOT=/path/to/MedBench   # каталог с data/<task>/{train,dev,test}_v1.jsonl
export PYTHONPATH=notebooks/encoders/src
```

| Скрипт | Зачем |
|---|---|
| `src/rumed/train.py` | Обычный fine-tune: softmax, linear warmup, выбор чекпоинта по dev accuracy. Для Top3 и SymptomRec пишет top-3. |
| `scripts/train_danet_official.py` | Цикл из ноутбука RuBioRoBERTa для DaNet: длина 512, 75% контекста, OneCycle, BCE, опционально инициализация энкодера с NLI. |
| `scripts/ensemble_danet_dev.py` | Среднее логитов нескольких `best.pt` на dev. |
| `scripts/score_danet_public_test.py` | Один прогон открытого test у чекпоинта с лучшим dev. |
| `scripts/tfidf_floor.py` | Символьный TF-IDF для сверки пола Top3 и SymptomRec. Официальный linear уже есть в `medbench baselines`. |

Открытый test запускался дважды и больше не пересматривался: RuMedNLI у RuBioRoBERTa и RuMedDaNet у лучшего чекпоинта по dev. `private_test` не читался.

## Спека 012: все пять задач и Overall

Новый код читает данные **только через роли проекта** (`medbench.data.get_role`): `train` — обучение,
`tune` (открытый dev) — выбор эпохи и конфигурации, `final` (открытый test) — один раз на выбранную
конфигурацию. Роль `submit` (`private_test`) запрещена. `MEDBENCH_ROOT` и `load_split` нужны только для
воспроизведения прогонов спеки 006 скриптами выше: сырой train содержит дубли test (ADR-014).

Установка на GPU-машине (torch с индекса cu124 ставится только с группой `encoders`):

```bash
uv sync --group encoders
uv run medbench data download && uv run medbench data verify
export PYTHONPATH=notebooks/encoders/src
```

| Модуль | Зачем |
|---|---|
| `configs/encoders/models.yaml` | Кандидаты: ключ, чекпоинт HF, полный sha ревизии, размер, список, статус. |
| `configs/encoders/<task>.yaml` | Рецепт задачи, значения по умолчанию, сетка стадии A по размеру, seed стадий A и B. |
| `configs/encoders/legacy_runs.yaml` | Прогоны PR #7, засчитанные как seed 128 конфигурации спеки 012. |
| `src/rumed/config.py` | Валидация конфигов, развёртка сетки, `group_hash` (конфигурация без seed). |
| `src/rumed/run.py` | Один прогон модель × задача × seed → `tune` в `results/runs/`, чекпоинт в `runs-ckpt/`. |
| `src/rumed/sweep.py` | Пакет прогонов по стадиям с учётом бюджета GPU-часов. |
| `src/rumed/registry.py` | Группы seed по конфигурации: среднее, разброс, лучший seed, GPU-часы. |
| `src/rumed/train.py`, `danet.py`, `ner.py` | Головы: классификация (NLI, Top3, SymptomRec), цикл ноутбука DaNet, NER по токенам. |

Команды (контракт — `specs/012-encoder-overall/contracts/encoders-cli.md`):

```bash
uv run python -m rumed.config grid --task RuMedNER --model rubert-base      # точки сетки и их group
uv run python -m rumed.run --task RuMedNER --model rubert-base --seed 128 --set lr=5e-5 [--dry-run]
uv run python -m rumed.sweep --task all --models short --stage a [--dry-run]  # затем --stage b
uv run python -m rumed.sweep --task RuMedNLI --models extended --stage select-extended
```

`rumed.run` идемпотентен: прогон той же конфигурации и seed (в том числе засчитанный из PR #7) не
повторяется, нужен `--force`. Коды выхода: 0 — готово или уже есть, 2 — ошибка конфигурации,
3 — нет данных или NLI-чекпоинта (DaNet учится от NLI той же модели и seed), 4 — модель выдаёт один
ответ на всё. `rumed.sweep` запускает каждый прогон отдельным процессом (видеопамять освобождается между прогонами, падение одного не останавливает серию), перед каждым печатает потраченные GPU-часы и останавливается
на 80% бюджета (`--budget-hours`, по умолчанию 40). Всё обучение — fp32.

Выбор, test и отчёт (CPU, кроме `rumed.final`, которому нужны чекпоинты в `runs-ckpt/`):

```bash
uv run python -m rumed.select                 # таблица модель × задача, dev-Overall, план финалов
uv run python -m rumed.select --write         # reports/encoders/selection.json + tune-строки overall_rows.yaml
git add reports/encoders/selection.json configs/encoders/overall_rows.yaml && git commit  # до любого test
uv run python -m rumed.final --selection reports/encoders/selection.json [--dry-run]
uv run medbench eval leaderboard && uv run python -m rumed.report
```

## Как добавить модель

1. Добавьте запись в `configs/encoders/models.yaml`:
   `key` (`[a-z0-9-]+`, уникальный), `checkpoint` (id на Hugging Face), `revision` (полный sha
   коммита, 40 символов — `huggingface_hub.HfApi().model_info(id).sha`), `group`
   (`medical` | `russian` | `modernbert`), `size` (`base` | `large` — от него зависит сетка),
   `list` (`short` | `extended`), `add_prefix_space: true` для byte-level BPE (RoBERTa-подобные,
   нужно для NER), `status: active`.
2. Проверьте без GPU: `uv run python -m rumed.config grid --task RuMedNLI --model <key>` и
   `uv run python -m rumed.sweep --task all --models <key> --stage a --dry-run`.
3. Расширенный список сначала проходит отбор:
   `rumed.sweep --task RuMedNLI --models <key> --stage select-extended`; порог — лучший NLI dev
   короткого списка того же seed минус 1 п.п. (таблица в `rumed.report`). Прошла — `status: passed`,
   затем `--models passed --stage a` и `--stage b`; нет — `status: stopped`.
4. Сетку задачи меняют только в `configs/encoders/<task>.yaml` (новая точка = новая конфигурация со
   своим `group_hash`; старые прогоны остаются). Подбор — только по `tune`.
