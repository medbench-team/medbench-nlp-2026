# Энкодеры на пяти задачах и Overall (спека 012)

Сгенерировано `python -m rumed.report`. Оценка задачи — как в Overall: Acc, (Acc+Hit@3)/2, (Acc+F1)/2.

## Правило выбора

По ADR-026 сравниваем RuBioRoBERTa и RuModernBERT-base на dev с seed 128. Для каждой пары выбираем максимальную оценку задачи. При равенстве предпочитаем меньше эпох. Главная строка — модель с наибольшим средним по пяти задачам, при равенстве — меньшая. Для сборной берём максимум на каждой задаче, при равенстве — вариант главной строки. Фиксируем выбор коммитом до test (ADR-025). Готовые final из PR #7 используем повторно.

Для NLI у RuModernBERT-base отсутствовали веса из PR #7 (83,30% на dev). Повторное обучение с lr 3e-5 и seed 128 дало 82,34%. По правилу реестра берём последний прогон того же seed. При равенстве с lr 2e-5 выбрана эпоха 7 вместо 10.

## Dev по моделям и задачам

| Модель | Размер | Top3 | SymptomRec | DaNet | NLI | NER | dev-Overall |
|---|---|---|---|---|---|---|---|
| rubioroberta | large | 59.20 (n=1) | 4.70 (n=1) | 75.78 (n=1) | 83.87 (n=1) | 88.22 (n=1) | 62.35 |
| rumodernbert-base | base | 55.90 (n=1) | 32.17 (n=1) | 66.02 (n=1) | 82.34 (n=1) | 87.20 (n=1) | 64.72 |

## Пропуски

Лимит 5 GPU-ч исключает стадию B, ruBERT-base, ruRoBERTa-large и расширенный список. Разброс по одному seed оценить нельзя. Пробные запуски входят в расходы. На SymptomRec обе конфигурации RuBioRoBERTa предсказывали один класс. Они сохранены в реестре и учитываются в dev-Overall.

## Отбор расширенного списка

Порог: NLI dev seed 128 ≥ 82.87 (лучший из короткого списка 83.87 − 1.0 п.п.).

| Модель | NLI dev (seed 128) | Статус |
|---|---|---|
| rubiobert | — | skipped — ADR-026: бюджет 5 GPU-ч — вне плана |
| sapbert-xlmr | — | skipped — ADR-026: бюджет 5 GPU-ч — вне плана |
| rubert-large | — | skipped — ADR-026: бюджет 5 GPU-ч — вне плана |
| ruelectra-large | — | skipped — ADR-026: бюджет 5 GPU-ч — вне плана |
| sbert-large-nlu-ru | — | skipped — ADR-026: бюджет 5 GPU-ч — вне плана |
| mmbert-base | — | skipped — ADR-026: бюджет 5 GPU-ч — вне плана |

## Выбор

Главная модель — **deepvk/RuModernBERT-base**. Новых final по плану — 7.

Для test выбран лучший seed по dev. В столбцах dev и test приведена оценка задачи для Overall.

| Строка | Задача | Модель | Группа | Seed | Dev | Dev по seed | Test |
|---|---|---|---|---:|---:|---:|---:|
| Одна | Top3 | RuModernBERT-base | 3122b82b | 128 | 55.90 | 55.90 (n=1) | 54.68 |
| Одна | SymptomRec | RuModernBERT-base | 78dc1710 | 128 | 32.17 | 32.17 (n=1) | 33.13 |
| Одна | DaNet | RuModernBERT-base | 291c0f34 | 128 | 66.02 | 66.02 (n=1) | 64.84 |
| Одна | NLI | RuModernBERT-base | 71f39e83 | 128 | 82.34 | 82.34 (n=1) | 79.47 |
| Одна | NER | RuModernBERT-base | ca65fc5a | 128 | 87.20 | 87.20 (n=1) | 85.16 |
| Сборная | Top3 | RuBioRoBERTa | 3795f9c7 | 128 | 59.20 | 59.20 (n=1) | 58.88 |
| Сборная | SymptomRec | RuModernBERT-base | 78dc1710 | 128 | 32.17 | 32.17 (n=1) | 33.13 |
| Сборная | DaNet | RuBioRoBERTa | e55f265c | 128 | 75.78 | 75.78 (n=1) | 76.17 |
| Сборная | NLI | RuBioRoBERTa | 508e3fba | 128 | 83.87 | 83.87 (n=1) | 83.19 |
| Сборная | NER | RuBioRoBERTa | 08e7ad4f | 128 | 88.22 | 88.22 (n=1) | 88.51 |

ADR-026: бюджет 5 GPU-ч.

## Открытый test: две строки Overall

| Строка | Top3 | SymptomRec | DaNet | NLI | NER | Overall |
|---|---|---|---|---|---|---|
| encoder-ft · deepvk/RuModernBERT-base (одна модель) | 44.16 / 65.21 | 26.27 / 40.00 | 64.84 | 79.47 | 96.62 / 73.69 | **63.46** |
| encoder-ft · сборная (лучшая модель на задачу) | 46.59 / 71.17 | 26.27 / 40.00 | 76.17 | 83.19 | 97.32 / 79.70 | **67.98** |
| TF-IDF + CRF (наш) | 49.51 / 71.90 | 30.36 / 48.67 | 51.95 | 59.56 | 94.28 / 62.12 | 57.99 |
| RuBioRoBERTa (статья) | 46.72 / 72.87 | 44.01 / 58.95 | 76.17 | 82.77 | 97.19 / 77.81 | 71.54 |
| TF-IDF + LogReg/CRF (статья) | 49.76 / 72.75 | 32.05 / 49.40 | 51.95 | 59.70 | 94.40 / 62.89 | 58.46 |

### Разница со статьёй

Из разницы по каждой задаче в Overall входит одна пятая. Для NER отдельно показываем F1 по сущностям.

- **encoder-ft · deepvk/RuModernBERT-base (одна модель)**. Разница по Overall -8.08 п.п. Наибольшее отставание на RuMedSymptomRec (-18.35 п.п., вклад в Overall -3.67 п.п.). NER F1 73.69% при 77.81% в статье.
- **encoder-ft · сборная (лучшая модель на задачу)**. Разница по Overall -3.56 п.п. Наибольшее отставание на RuMedSymptomRec (-18.35 п.п., вклад в Overall -3.67 п.п.). NER F1 79.70% при 77.81% в статье.

## Ограничения сравнения

На dev RuBioRoBERTa лидирует в четырёх задачах. На SymptomRec её результат снижает среднее по пяти задачам. Одновременно меняются размер, архитектура и корпус предобучения, поэтому выделить влияние размера или медицинского домена нельзя.

## Окружение

Lightning Studio, NVIDIA A100 и L40S, fp32. Суммируем gpu_seconds из метаданных. У импорта PR #7 нет замеров. До восстановления NLI с шага 7722 прошло ещё около 10 минут (журнал stage-a.log), они не вошли в счётчик возобновлённого процесса.

## GPU-часы

| Модель | Top3 | SymptomRec | DaNet | NLI | NER | Всего |
|---|---|---|---|---|---|---|
| rubert-base | 0.00 | 0.10 | 0.00 | 0.00 | 0.07 | 0.16 |
| rubioroberta | 0.45 | 0.22 | 0.00 | 0.00 | 0.26 | 0.92 |
| rumodernbert-base | 0.39 | 0.15 | 0.14 | 0.25 | 0.14 | 1.07 |
| **итого** |  |  |  |  |  | **2.16** |

## Индекс прогонов

| Прогон | Модель | Группа | GPU | Секунды | Статус |
|---|---|---|---|---:|---|
| [20261112-150933_encoder-ft_RuMedNLI_final_8a8d53c4](../../results/runs/20261112-150933_encoder-ft_RuMedNLI_final_8a8d53c4/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-150933_encoder-ft_RuMedNLI_tune_8a8d53c4](../../results/runs/20261112-150933_encoder-ft_RuMedNLI_tune_8a8d53c4/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-151851_encoder-ft_RuMedNLI_tune_5186f51a](../../results/runs/20261112-151851_encoder-ft_RuMedNLI_tune_5186f51a/meta.json) | deepvk/RuModernBERT-base | — | — | — | PR #7 |
| [20261112-153233_encoder-ft_RuMedNLI_tune_24263e89](../../results/runs/20261112-153233_encoder-ft_RuMedNLI_tune_24263e89/meta.json) | ai-forever/ruRoberta-large | — | — | — | PR #7 |
| [20261112-155449_encoder-ft_RuMedDaNet_tune_b4358fc4](../../results/runs/20261112-155449_encoder-ft_RuMedDaNet_tune_b4358fc4/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-180424_encoder-ft_RuMedDaNet_tune_438bf606](../../results/runs/20261112-180424_encoder-ft_RuMedDaNet_tune_438bf606/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-181351_encoder-ft_RuMedDaNet_tune_d6307ec3](../../results/runs/20261112-181351_encoder-ft_RuMedDaNet_tune_d6307ec3/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-181604_encoder-ft_RuMedDaNet_tune_45ad4cd8](../../results/runs/20261112-181604_encoder-ft_RuMedDaNet_tune_45ad4cd8/meta.json) | deepvk/RuModernBERT-base | — | — | — | PR #7 |
| [20261112-182129_encoder-ft_RuMedDaNet_tune_15f49dd1](../../results/runs/20261112-182129_encoder-ft_RuMedDaNet_tune_15f49dd1/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-182739_encoder-ft_RuMedDaNet_tune_66951301](../../results/runs/20261112-182739_encoder-ft_RuMedDaNet_tune_66951301/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-183603_encoder-ft_RuMedDaNet_tune_583fd713](../../results/runs/20261112-183603_encoder-ft_RuMedDaNet_tune_583fd713/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-184017_encoder-ft_RuMedDaNet_tune_a1caab95](../../results/runs/20261112-184017_encoder-ft_RuMedDaNet_tune_a1caab95/meta.json) | deepvk/RuModernBERT-base | — | — | — | PR #7 |
| [20261112-184925_encoder-ft_RuMedDaNet_tune_558655e5](../../results/runs/20261112-184925_encoder-ft_RuMedDaNet_tune_558655e5/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-190536_encoder-ft_RuMedDaNet_tune_277f41ed](../../results/runs/20261112-190536_encoder-ft_RuMedDaNet_tune_277f41ed/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-192058_encoder-ft_RuMedDaNet_tune_d9b1d709](../../results/runs/20261112-192058_encoder-ft_RuMedDaNet_tune_d9b1d709/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-193616_encoder-ft_RuMedDaNet_tune_7ffa35f7](../../results/runs/20261112-193616_encoder-ft_RuMedDaNet_tune_7ffa35f7/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-195125_encoder-ft_RuMedDaNet_tune_5924791b](../../results/runs/20261112-195125_encoder-ft_RuMedDaNet_tune_5924791b/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-200715_encoder-ft_RuMedDaNet_tune_79c212b4](../../results/runs/20261112-200715_encoder-ft_RuMedDaNet_tune_79c212b4/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-203358_encoder-ft_RuMedDaNet_tune_79d3a6ff](../../results/runs/20261112-203358_encoder-ft_RuMedDaNet_tune_79d3a6ff/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-204731_encoder-ft_RuMedDaNet_tune_ab2e2d10](../../results/runs/20261112-204731_encoder-ft_RuMedDaNet_tune_ab2e2d10/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-210107_encoder-ft_RuMedDaNet_tune_910679b8](../../results/runs/20261112-210107_encoder-ft_RuMedDaNet_tune_910679b8/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-215101_encoder-ft_RuMedDaNet_tune_8b7435f4](../../results/runs/20261112-215101_encoder-ft_RuMedDaNet_tune_8b7435f4/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-232246_encoder-ft_RuMedDaNet_tune_097bcf93](../../results/runs/20261112-232246_encoder-ft_RuMedDaNet_tune_097bcf93/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-232718_encoder-ft_RuMedTop3_tune_ac81c4fb](../../results/runs/20261112-232718_encoder-ft_RuMedTop3_tune_ac81c4fb/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-233332_encoder-ft_RuMedTop3_tune_981da5a5](../../results/runs/20261112-233332_encoder-ft_RuMedTop3_tune_981da5a5/meta.json) | deepvk/RuModernBERT-base | — | — | — | PR #7 |
| [20261112-234453_encoder-ft_RuMedTop3_tune_ca2acc79](../../results/runs/20261112-234453_encoder-ft_RuMedTop3_tune_ca2acc79/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-235133_encoder-ft_RuMedSymptomRec_tune_45cb7202](../../results/runs/20261112-235133_encoder-ft_RuMedSymptomRec_tune_45cb7202/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261112-235500_encoder-ft_RuMedSymptomRec_tune_250199d1](../../results/runs/20261112-235500_encoder-ft_RuMedSymptomRec_tune_250199d1/meta.json) | deepvk/RuModernBERT-base | — | — | — | PR #7 |
| [20261113-000214_encoder-ft_RuMedSymptomRec_tune_3e01cc26](../../results/runs/20261113-000214_encoder-ft_RuMedSymptomRec_tune_3e01cc26/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261113-001013_encoder-ft_RuMedTop3_tune_0ed289ba](../../results/runs/20261113-001013_encoder-ft_RuMedTop3_tune_0ed289ba/meta.json) | ai-forever/ruRoberta-large | — | — | — | PR #7 |
| [20261113-001450_encoder-ft_RuMedSymptomRec_tune_54eaec2c](../../results/runs/20261113-001450_encoder-ft_RuMedSymptomRec_tune_54eaec2c/meta.json) | ai-forever/ruRoberta-large | — | — | — | PR #7 |
| [20261113-001518_encoder-ft_RuMedDaNet_final_7ffa35f7](../../results/runs/20261113-001518_encoder-ft_RuMedDaNet_final_7ffa35f7/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261113-002652_encoder-ft_RuMedTop3_tune_71752a7b](../../results/runs/20261113-002652_encoder-ft_RuMedTop3_tune_71752a7b/meta.json) | ai-forever/ruRoberta-large | — | — | — | PR #7 |
| [20261113-003739_encoder-ft_RuMedSymptomRec_tune_91286fb6](../../results/runs/20261113-003739_encoder-ft_RuMedSymptomRec_tune_91286fb6/meta.json) | alexyalunin/RuBioRoBERTa | — | — | — | PR #7 |
| [20261204-181406_encoder-ft_RuMedNER_tune_a8c4a0c4](../../results/runs/20261204-181406_encoder-ft_RuMedNER_tune_a8c4a0c4/meta.json) | DeepPavlov/rubert-base-cased | f5db8446 | NVIDIA A100-SXM4-80GB | 249.4 | OK |
| [20261204-184658_encoder-ft_RuMedSymptomRec_tune_4e625686](../../results/runs/20261204-184658_encoder-ft_RuMedSymptomRec_tune_4e625686/meta.json) | DeepPavlov/rubert-base-cased | 3d39c0ac | NVIDIA A100-SXM4-80GB | 344.1 | OK |
| [20261204-185250_encoder-ft_RuMedNER_tune_a4086cc4](../../results/runs/20261204-185250_encoder-ft_RuMedNER_tune_a4086cc4/meta.json) | deepvk/RuModernBERT-base | ca65fc5a | NVIDIA A100-SXM4-80GB | 330.4 | OK |
| [20261214-121035_encoder-ft_RuMedNLI_tune_34fcef53](../../results/runs/20261214-121035_encoder-ft_RuMedNLI_tune_34fcef53/meta.json) | deepvk/RuModernBERT-base | e8bcbeff | NVIDIA L40S | 227.1 | OK |
| [20261214-121903_encoder-ft_RuMedDaNet_tune_780c83c9](../../results/runs/20261214-121903_encoder-ft_RuMedDaNet_tune_780c83c9/meta.json) | deepvk/RuModernBERT-base | 291c0f34 | NVIDIA L40S | 500.7 | OK |
| [20261214-123237_encoder-ft_RuMedTop3_tune_0d2b65d1](../../results/runs/20261214-123237_encoder-ft_RuMedTop3_tune_0d2b65d1/meta.json) | alexyalunin/RuBioRoBERTa | 3e2a6fbe | NVIDIA L40S | 800.3 | OK |
| [20261214-124614_encoder-ft_RuMedTop3_tune_e76d1cdf](../../results/runs/20261214-124614_encoder-ft_RuMedTop3_tune_e76d1cdf/meta.json) | alexyalunin/RuBioRoBERTa | 3795f9c7 | NVIDIA L40S | 803.2 | OK |
| [20261214-125759_encoder-ft_RuMedTop3_tune_ce7a65cd](../../results/runs/20261214-125759_encoder-ft_RuMedTop3_tune_ce7a65cd/meta.json) | deepvk/RuModernBERT-base | 3122b82b | NVIDIA L40S | 695.0 | OK |
| [20261214-130940_encoder-ft_RuMedTop3_tune_abd943dd](../../results/runs/20261214-130940_encoder-ft_RuMedTop3_tune_abd943dd/meta.json) | deepvk/RuModernBERT-base | b8aa7cf2 | NVIDIA L40S | 690.1 | OK |
| [20261214-131622_encoder-ft_RuMedSymptomRec_tune_fc276f65](../../results/runs/20261214-131622_encoder-ft_RuMedSymptomRec_tune_fc276f65/meta.json) | alexyalunin/RuBioRoBERTa | 869b692a | NVIDIA L40S | 392.2 | один класс |
| [20261214-132307_encoder-ft_RuMedSymptomRec_tune_274cdacc](../../results/runs/20261214-132307_encoder-ft_RuMedSymptomRec_tune_274cdacc/meta.json) | alexyalunin/RuBioRoBERTa | 64332988 | NVIDIA L40S | 395.0 | один класс |
| [20261214-132747_encoder-ft_RuMedSymptomRec_tune_cf6d8ad0](../../results/runs/20261214-132747_encoder-ft_RuMedSymptomRec_tune_cf6d8ad0/meta.json) | deepvk/RuModernBERT-base | 78dc1710 | NVIDIA L40S | 271.9 | OK |
| [20261214-133235_encoder-ft_RuMedSymptomRec_tune_9c1a7be3](../../results/runs/20261214-133235_encoder-ft_RuMedSymptomRec_tune_9c1a7be3/meta.json) | deepvk/RuModernBERT-base | 10d6c741 | NVIDIA L40S | 279.4 | OK |
| [20261214-134029_encoder-ft_RuMedNER_tune_bc779aa5](../../results/runs/20261214-134029_encoder-ft_RuMedNER_tune_bc779aa5/meta.json) | alexyalunin/RuBioRoBERTa | a5ca1fc3 | NVIDIA L40S | 462.6 | OK |
| [20261214-134823_encoder-ft_RuMedNER_tune_cccc8f98](../../results/runs/20261214-134823_encoder-ft_RuMedNER_tune_cccc8f98/meta.json) | alexyalunin/RuBioRoBERTa | 08e7ad4f | NVIDIA L40S | 462.9 | OK |
| [20261214-135132_encoder-ft_RuMedNER_tune_3ebd83ed](../../results/runs/20261214-135132_encoder-ft_RuMedNER_tune_3ebd83ed/meta.json) | deepvk/RuModernBERT-base | 0f403466 | NVIDIA L40S | 179.2 | OK |
| [20261214-140751_encoder-ft_RuMedNLI_tune_d874ae33](../../results/runs/20261214-140751_encoder-ft_RuMedNLI_tune_d874ae33/meta.json) | deepvk/RuModernBERT-base | 71f39e83 | NVIDIA L40S | 679.9 | OK |
| [20261214-140827_encoder-ft_RuMedTop3_final_ce7a65cd](../../results/runs/20261214-140827_encoder-ft_RuMedTop3_final_ce7a65cd/meta.json) | deepvk/RuModernBERT-base | 3122b82b | NVIDIA L40S | 7.1 | OK |
| [20261214-140828_encoder-ft_RuMedSymptomRec_final_cf6d8ad0](../../results/runs/20261214-140828_encoder-ft_RuMedSymptomRec_final_cf6d8ad0/meta.json) | deepvk/RuModernBERT-base | 78dc1710 | NVIDIA L40S | 1.1 | OK |
| [20261214-140831_encoder-ft_RuMedDaNet_final_780c83c9](../../results/runs/20261214-140831_encoder-ft_RuMedDaNet_final_780c83c9/meta.json) | deepvk/RuModernBERT-base | 291c0f34 | NVIDIA L40S | 2.1 | OK |
| [20261214-140834_encoder-ft_RuMedNLI_final_d874ae33](../../results/runs/20261214-140834_encoder-ft_RuMedNLI_final_d874ae33/meta.json) | deepvk/RuModernBERT-base | 71f39e83 | NVIDIA L40S | 2.2 | OK |
| [20261214-140836_encoder-ft_RuMedNER_final_a4086cc4](../../results/runs/20261214-140836_encoder-ft_RuMedNER_final_a4086cc4/meta.json) | deepvk/RuModernBERT-base | ca65fc5a | NVIDIA L40S | 1.7 | OK |
| [20261214-140842_encoder-ft_RuMedTop3_final_e76d1cdf](../../results/runs/20261214-140842_encoder-ft_RuMedTop3_final_e76d1cdf/meta.json) | alexyalunin/RuBioRoBERTa | 3795f9c7 | NVIDIA L40S | 5.1 | OK |
| [20261214-140845_encoder-ft_RuMedNER_final_cccc8f98](../../results/runs/20261214-140845_encoder-ft_RuMedNER_final_cccc8f98/meta.json) | alexyalunin/RuBioRoBERTa | 08e7ad4f | NVIDIA L40S | 2.1 | OK |
