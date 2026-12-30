# Дообучение энкодеров (спека 006)

Роль `tune` это открытый dev: по нему выбирались гиперпараметры и чекпоинт. Роль `final` это один прогон открытого test, без повторов. Метрики в процентах. Previous art в таблицах ниже взят с открытого **test** статьи и README MedBench, не с dev.

Обучение: одна H100, fp32, отдельный venv. Веса в git не входят. Скрипты: `notebooks/encoders/`. Ответы: `results/runs/` с `approach=encoder-ft` (так же, как в `src/medbench/eval/README.md`). У выбранной конфигурации `tune` и `final` делят один `config_hash`: NLI `8a8d53c4`, DaNet `7ffa35f7`.

## RuMedNLI

Рецепт: max length 256, batch 16, lr 3e-5, linear warmup 6%, до 25 эпох, patience 5, softmax. Обрезка: 0.1% train, 0% dev и test.

| Модель | dev | test | Статья, test |
|---|---:|---:|---:|
| RuBioRoBERTa | **83.87** | **83.19** | 82.77 |
| RuModernBERT-base | 83.30 | не открывали | — |
| ruRoberta-large | 80.07 | не открывали | — |
| RuBERT (статья) | — | 77.64 | 77.64 |
| человек | — | 83.26 | 83.26 |

Test RuBioRoBERTa выше опубликованных 82.77 и на 0.07 п.п. ниже человека. Это единственный final по NLI.

## RuMedDaNet

Train 1052, dev 256, test 256. Классы сбалансированы. Пока рецепт не воспроизводил ноутбук сабмишена, модель либо оставалась на 50%, либо заучивала train.

| Прогон | dev | Комментарий |
|---|---:|---|
| RuBio, lr 3e-5, pair, 256, ранняя остановка | 50.00 | Все ответы «да» |
| RuBio, lr 3e-5, 25 эпох, CE | 58.59 | Пик на эпохе 4, дальше train loss → 0 |
| RuBio, lr 1e-5, выбор по loss | 50.00 | В старом summary поле 0.693 хранит loss, не accuracy |
| RuModernBERT, lr 2e-5, выбор по loss | 53.91 | По ходу accuracy была 56.3; loss выбрал ранний чекпоинт |
| RuBio, склейка пробелом, batch 10, lr 2e-5 | 50.00 | Остановка, пока loss ещё около 0.72 |
| RuBio, голова 1e-3, затем энкодер 2e-5 | 62.89 | Голова сама 55.1 |
| RuBio, голова, затем 1e-5, pair | 67.97 | Перекос 148 «да» / 108 «нет» |
| RuBio, голова, затем 1e-5, склейка | 66.02 | Склейка хуже pair |
| RuModernBERT, голова, затем 1e-5 | 53.52 | На тысяче примеров общий энкодер не заменяет био-модель |
| Ноутбучный цикл, seed 128 | 71.48 | Без переноса с NLI |
| Ноутбучный цикл, seed 42 | 68.75 | Тот же цикл, другой сид |
| Перенос с NLI, seed 128 | **75.78** | Финальная конфигурация |
| Перенос с NLI, seed 42 | 73.44 | |
| Перенос с NLI, seed 7 | 74.61 | |
| Перенос с NLI, seed 256 | 74.61 | |
| Перенос + 1052 пары NLI | 75.39 | entailment → «да», contradiction → «нет» |
| Перенос + 2104 пары NLI, DaNet ×2 | 75.00 | |
| Перенос + 3744 пары NLI, DaNet ×4 | 73.05 | Большая смесь хуже |
| Перенос, lr энкодера 5e-6, голова 2e-5 | 73.83 | Медленный энкодер хуже общего шага 2e-5 |
| Ансамбль двух сидов переноса | 75.78 | Совпадает с лучшим сидом, слабый сид ничего не добавляет |

Ноутбучный цикл: max length 512, контекст не длиннее 75% окна, остаток отдаётся вопросу, batch 10, lr 2e-5, OneCycle, BCE по one-hot, 25 эпох, weight decay 0. На 512 train не обрезается. При 256 обрезается около 2% train.

| | Acc |
|---|---:|
| Наш final (перенос с NLI, seed 128) | **76.17** |
| RuBioRoBERTa, статья | 76.17 |
| RuPoolBERT, статья | 71.48 |
| RuBERT, статья | 67.19 |
| человек | 93.36 |

Final совпал с опубликованной цифрой RuBioRoBERTa. Повтора test не было. В `results/leaderboard.md` у этой строки может стоять ★: 195 верных из 256 это 76.171875, а в previous art записано 76.17. Это та же цифра, не новый результат.

В сохранённом stdout их ноутбука (`lb_submissions/SAI_junior/RuBioRoBERTa/RuMedDaNet.ipynb`) к эпохе 6 dev равен 78.52, а матрица train имеет 1308 строк при 1052 в `train_v1.jsonl`. Лишние 256 строк в обучение не добавлялись.

## RuMedTop3

Dev, accuracy / Hit@3. Подбор по accuracy.

| Модель | Acc | Hit@3 | Комментарий |
|---|---:|---:|---|
| RuBioRoBERTa, lr 3e-5 | 10.26 | 21.11 | Ранняя остановка после первой эпохи, уровень большинства |
| RuBioRoBERTa, lr 2e-5 | 46.46 | 68.75 | |
| RuModernBERT-base, lr 3e-5 | 45.28 | 68.99 | |
| ruRoberta-large, 8 эпох | **48.70** | **70.75** | Лучший наш dev; пик на последней эпохе |
| ruRoberta-large, 16 эпох | 47.05 | 70.40 | Пик на 6-й эпохе, длинный прогон хуже |
| TF-IDF, наш пол на dev | 45.87 | 71.82 | Не энкодер; официальный linear на test: 49.76 / 72.75 |
| RuBioRoBERTa, статья, test | 46.72 | 72.87 | |
| TF-IDF, статья, test | 49.76 | 72.75 | |

Открытый test Top3 не запускался.

## RuMedSymptomRec

Dev, accuracy / Hit@3. Подбор по accuracy. Max length 128.

| Модель | Acc | Hit@3 | Комментарий |
|---|---:|---:|---|
| RuModernBERT-base, lr 3e-5 | 27.71 | 40.00 | |
| RuBioRoBERTa, lr 3e-5 | 31.33 | 46.75 | |
| ruRoberta-large, lr 3e-5 | 32.77 | 49.16 | |
| RuBioRoBERTa, lr 2e-5, 12 эпох | 35.18 | 52.05 | |
| RuBioRoBERTa, lr 2e-5, 20 эпох | **42.41** | **54.70** | Пик accuracy на 19-й эпохе |
| TF-IDF, наш пол на dev | 28.67 | 41.45 | Официальный linear на test: 32.05 / 49.40 |
| RuBioRoBERTa, статья, test | 44.01 | 58.95 | |

На 13-й эпохе длинного прогона Hit@3 доходил до 56.87 при accuracy 40.96. Сохранён чекпоинт с лучшей accuracy, у него Hit@3 54.70. Открытый test SymptomRec не запускался.

## Выводы

- На NLI медицинское дообучение ruRoBERTa-large даёт 3.8 п.п. (83.87 против 80.07). RuModernBERT-base (150M) отстаёт от RuBioRoBERTa на 0.57 п.п. Порог в 1 п.п. для task-adaptive MLM не пройден, дообучение на CyberLeninka не запускалось.
- На DaNet тот же RuModernBERT остаётся около 54%. На тысяче примеров медицинские веса решают, на одиннадцати тысячах NLI их почти догоняет более новый общий энкодер.
- bf16 на этом стеке RuBioRoBERTa не учит: пять эпох NLI, accuracy 33.3%, loss около ln(3). Дальше только fp32.
- На DaNet eval loss минимален, пока модель отвечает одним классом, и растёт, когда accuracy отрывается от 50%. Выбор чекпоинта по loss сохраняет недообученную модель. Ранняя остановка по accuracy до выхода с 50% обрывает OneCycle слишком рано.
- Перенос энкодера, уже дообученного на RuMedNLI, поднимает DaNet с 71.48 до 75.78 на dev и убирает перекос в «да» (130 «нет» / 126 «да»). Три других сида: 74.61, 74.61, 73.44. Смесь с парами NLI и уменьшенный lr энкодера этот результат не улучшили. Final на открытом test: 76.17, ровно цифра RuBioRoBERTa в статье.
- Top3: лучший dev у общего ruRoberta-large, 48.70 / 70.75. Это выше RuBioRoBERTa в статье по accuracy (46.72) и ниже по Hit@3 (72.87) и ниже линейной модели по Hit@3 (72.75). Test не открыт.
- SymptomRec: лучший dev у RuBioRoBERTa, lr 2e-5, 20 эпох: 42.41 / 54.70 против 44.01 / 58.95 у статьи на test. Test не открыт.

## Прогоны

Полный список с `run_id` лежит в `reports/encoders/runs.json`. Финальные прогоны имеют тот же `config_hash`, что и выбранный dev:

- RuMedNLI, RuBioRoBERTa: `20261112-150933_encoder-ft_RuMedNLI_final_8a8d53c4`, test 83.19, каталог `nli-rubioroberta-s128`
- RuMedDaNet, перенос с NLI, seed 128: `20261113-001518_encoder-ft_RuMedDaNet_final_7ffa35f7`, test 76.17. Параметры совпадают с tune `danet-rubioroberta-s128-official-nliinit`. Ответы сняты один раз в `danet-best-public-test`.

## Индекс прогонов

| run_id | Задача | Роль | Модель | Acc | Hit@3 | Исходный каталог |
|---|---|---|---|---:|---:|---|
| `20261112-150933_encoder-ft_RuMedNLI_final_8a8d53c4` | RuMedNLI | final | RuBioRoBERTa | 83.19 |  | `nli-rubioroberta-s128` |
| `20261112-150933_encoder-ft_RuMedNLI_tune_8a8d53c4` | RuMedNLI | tune | RuBioRoBERTa | 83.87 |  | `nli-rubioroberta-s128` |
| `20261112-151851_encoder-ft_RuMedNLI_tune_5186f51a` | RuMedNLI | tune | RuModernBERT-base | 83.30 |  | `nli-rumodernbert-s128` |
| `20261112-153233_encoder-ft_RuMedNLI_tune_24263e89` | RuMedNLI | tune | ruRoberta-large | 80.07 |  | `nli-ruroberta-large-s128` |
| `20261112-155449_encoder-ft_RuMedDaNet_tune_b4358fc4` | RuMedDaNet | tune | RuBioRoBERTa | 50.00 |  | `danet-rubioroberta-s128-len256` |
| `20261112-180424_encoder-ft_RuMedDaNet_tune_438bf606` | RuMedDaNet | tune | RuBioRoBERTa | 58.59 |  | `danet-rubioroberta-s128-len256-full` |
| `20261112-181351_encoder-ft_RuMedDaNet_tune_d6307ec3` | RuMedDaNet | tune | RuBioRoBERTa | 50.00 |  | `danet-rubioroberta-s128-lr1e5` |
| `20261112-181604_encoder-ft_RuMedDaNet_tune_45ad4cd8` | RuMedDaNet | tune | RuModernBERT-base | 53.91 |  | `danet-rumodernbert-s128-lr2e5` |
| `20261112-182129_encoder-ft_RuMedDaNet_tune_15f49dd1` | RuMedDaNet | tune | RuBioRoBERTa | 50.00 |  | `danet-rubioroberta-s128-lr2e5-concat` |
| `20261112-182739_encoder-ft_RuMedDaNet_tune_66951301` | RuMedDaNet | tune | RuBioRoBERTa | 62.89 |  | `danet-rubioroberta-s128-headthen2e5` |
| `20261112-183603_encoder-ft_RuMedDaNet_tune_583fd713` | RuMedDaNet | tune | RuBioRoBERTa | 67.97 |  | `danet-rubioroberta-s128-headthen1e5` |
| `20261112-184017_encoder-ft_RuMedDaNet_tune_a1caab95` | RuMedDaNet | tune | RuModernBERT-base | 53.52 |  | `danet-rumodernbert-s128-headthen1e5` |
| `20261112-184925_encoder-ft_RuMedDaNet_tune_558655e5` | RuMedDaNet | tune | RuBioRoBERTa | 66.02 |  | `danet-rubioroberta-s128-headthen1e5-concat` |
| `20261112-190536_encoder-ft_RuMedDaNet_tune_277f41ed` | RuMedDaNet | tune | RuBioRoBERTa | 71.48 |  | `danet-rubioroberta-s128-official` |
| `20261112-192058_encoder-ft_RuMedDaNet_tune_d9b1d709` | RuMedDaNet | tune | RuBioRoBERTa | 68.75 |  | `danet-rubioroberta-s42-official` |
| `20261112-193616_encoder-ft_RuMedDaNet_tune_7ffa35f7` | RuMedDaNet | tune | RuBioRoBERTa | 75.78 |  | `danet-rubioroberta-s128-official-nliinit` |
| `20261112-195125_encoder-ft_RuMedDaNet_tune_5924791b` | RuMedDaNet | tune | RuBioRoBERTa | 73.44 |  | `danet-rubioroberta-s42-official-nliinit` |
| `20261112-200715_encoder-ft_RuMedDaNet_tune_79c212b4` | RuMedDaNet | tune | RuBioRoBERTa | 73.83 |  | `danet-rubioroberta-s128-nliinit-enclr5e6` |
| `20261112-203358_encoder-ft_RuMedDaNet_tune_79d3a6ff` | RuMedDaNet | tune | RuBioRoBERTa | 75.39 |  | `danet-rubioroberta-s128-nliinit-mix1052` |
| `20261112-204731_encoder-ft_RuMedDaNet_tune_ab2e2d10` | RuMedDaNet | tune | RuBioRoBERTa | 74.61 |  | `danet-rubioroberta-s7-official-nliinit` |
| `20261112-210107_encoder-ft_RuMedDaNet_tune_910679b8` | RuMedDaNet | tune | RuBioRoBERTa | 74.61 |  | `danet-rubioroberta-s256-official-nliinit` |
| `20261112-215101_encoder-ft_RuMedDaNet_tune_8b7435f4` | RuMedDaNet | tune | RuBioRoBERTa | 75.00 |  | `danet-rubioroberta-s128-nliinit-mix2104-rep2` |
| `20261112-232246_encoder-ft_RuMedDaNet_tune_097bcf93` | RuMedDaNet | tune | RuBioRoBERTa | 73.05 |  | `danet-rubioroberta-s128-nliinit-mix3744-rep4` |
| `20261113-001518_encoder-ft_RuMedDaNet_final_7ffa35f7` | RuMedDaNet | final | RuBioRoBERTa | 76.17 |  | `danet-rubioroberta-s128-official-nliinit` |
| `20261112-232718_encoder-ft_RuMedTop3_tune_ac81c4fb` | RuMedTop3 | tune | RuBioRoBERTa | 10.26 | 21.11 | `top3-rubioroberta-s128` |
| `20261112-234453_encoder-ft_RuMedTop3_tune_ca2acc79` | RuMedTop3 | tune | RuBioRoBERTa | 46.46 | 68.75 | `top3-rubioroberta-s128-lr2e5` |
| `20261112-233332_encoder-ft_RuMedTop3_tune_981da5a5` | RuMedTop3 | tune | RuModernBERT-base | 45.28 | 68.99 | `top3-rumodernbert-s128` |
| `20261113-001013_encoder-ft_RuMedTop3_tune_0ed289ba` | RuMedTop3 | tune | ruRoberta-large | 48.70 | 70.75 | `top3-ruroberta-large-s128` |
| `20261113-002652_encoder-ft_RuMedTop3_tune_71752a7b` | RuMedTop3 | tune | ruRoberta-large | 47.05 | 70.40 | `top3-ruroberta-large-s128-long` |
| `20261112-235133_encoder-ft_RuMedSymptomRec_tune_45cb7202` | RuMedSymptomRec | tune | RuBioRoBERTa | 31.33 | 46.75 | `symptom-rubioroberta-s128` |
| `20261113-000214_encoder-ft_RuMedSymptomRec_tune_3e01cc26` | RuMedSymptomRec | tune | RuBioRoBERTa | 35.18 | 52.05 | `symptom-rubioroberta-s128-lr2e5` |
| `20261113-003739_encoder-ft_RuMedSymptomRec_tune_91286fb6` | RuMedSymptomRec | tune | RuBioRoBERTa | 42.41 | 54.70 | `symptom-rubioroberta-s128-lr2e5-long` |
| `20261112-235500_encoder-ft_RuMedSymptomRec_tune_250199d1` | RuMedSymptomRec | tune | RuModernBERT-base | 27.71 | 40.00 | `symptom-rumodernbert-s128` |
| `20261113-001450_encoder-ft_RuMedSymptomRec_tune_54eaec2c` | RuMedSymptomRec | tune | ruRoberta-large | 32.77 | 49.16 | `symptom-ruroberta-large-s128` |
