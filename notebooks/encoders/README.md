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
