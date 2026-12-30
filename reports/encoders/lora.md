# LoRA на RuMedBench · проверочная выборка

Пересчитано 40 из 40 прогонов. Время обучения по реестру — 0.61 GPU-ч.
Роль tune, seed 128. Test не открывался. Прочерк означает отсутствие результата.
В Top3 и SymptomRec усредняются Acc и Hit@3, в NER — Acc и F1. В остальных задачах используется Acc.
Последний столбец — среднее по всем пяти задачам. Эти оценки нельзя сравнивать напрямую с test статьи.

| Модель | SymptomRec | NER | Top3 | NLI | DaNet | Среднее |
|---|---:|---:|---:|---:|---:|---:|
| alexyalunin/RuBioBERT | 34.70 | 79.12 | 56.49 | 78.75 | 58.59 | 61.53 |
| DeepPavlov/rubert-base-cased | 27.11 | 78.47 | 55.90 | 75.31 | 68.36 | 61.03 |
| ai-forever/ruRoberta-large | 38.92 | 82.61 | 57.78 | 81.05 | 50.00 | 62.07 |
| cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR | 26.14 | 77.93 | 56.37 | 73.01 | 59.38 | 58.57 |
| jhu-clsp/mmBERT-base | 36.87 | 83.46 | 55.60 | 79.97 | 73.05 | 65.79 |
| ai-forever/ruBert-large | 31.93 | 81.40 | 58.08 | 78.61 | 66.80 | 63.36 |
| ai-forever/ruElectra-large | 30.48 | 78.73 | 58.55 | 70.42 | 59.38 | 59.51 |
| ai-forever/sbert_large_nlu_ru | 30.60 | 81.69 | 57.37 | 77.03 | 62.89 | 61.92 |

## Метрики отдельных прогонов

| Модель | Задача | Метрики, % | Реестр |
|---|---|---|---|
| rubiobert | RuMedSymptomRec | acc 25.78 / hit3 43.61 | [20261214-151833_encoder-lora_RuMedSymptomRec_tune_977b5c71](../../results/runs/20261214-151833_encoder-lora_RuMedSymptomRec_tune_977b5c71/meta.json) |
| rubiobert | RuMedNER | acc 95.36 / f1 62.89 | [20261214-152642_encoder-lora_RuMedNER_tune_47ebe72d](../../results/runs/20261214-152642_encoder-lora_RuMedNER_tune_47ebe72d/meta.json) |
| rubiobert | RuMedTop3 | acc 44.69 / hit3 68.28 | [20261214-153304_encoder-lora_RuMedTop3_tune_c835bf08](../../results/runs/20261214-153304_encoder-lora_RuMedTop3_tune_c835bf08/meta.json) |
| rubiobert | RuMedNLI | acc 78.75 | [20261214-154551_encoder-lora_RuMedNLI_tune_89b5474c](../../results/runs/20261214-154551_encoder-lora_RuMedNLI_tune_89b5474c/meta.json) |
| rubiobert | RuMedDaNet | acc 58.59 | [20261214-155633_encoder-lora_RuMedDaNet_tune_dc16fc08](../../results/runs/20261214-155633_encoder-lora_RuMedDaNet_tune_dc16fc08/meta.json) |
| rubert-base | RuMedSymptomRec | acc 20.00 / hit3 34.22 | [20261214-151925_encoder-lora_RuMedSymptomRec_tune_5fb2accf](../../results/runs/20261214-151925_encoder-lora_RuMedSymptomRec_tune_5fb2accf/meta.json) |
| rubert-base | RuMedNER | acc 95.15 / f1 61.79 | [20261214-152715_encoder-lora_RuMedNER_tune_b686d865](../../results/runs/20261214-152715_encoder-lora_RuMedNER_tune_b686d865/meta.json) |
| rubert-base | RuMedTop3 | acc 43.51 / hit3 68.28 | [20261214-153400_encoder-lora_RuMedTop3_tune_535f0304](../../results/runs/20261214-153400_encoder-lora_RuMedTop3_tune_535f0304/meta.json) |
| rubert-base | RuMedNLI | acc 75.31 | [20261214-154647_encoder-lora_RuMedNLI_tune_723b1d9c](../../results/runs/20261214-154647_encoder-lora_RuMedNLI_tune_723b1d9c/meta.json) |
| rubert-base | RuMedDaNet | acc 68.36 | [20261214-155659_encoder-lora_RuMedDaNet_tune_1d8ee651](../../results/runs/20261214-155659_encoder-lora_RuMedDaNet_tune_1d8ee651/meta.json) |
| ruroberta-large | RuMedSymptomRec | acc 29.64 / hit3 48.19 | [20261214-152042_encoder-lora_RuMedSymptomRec_tune_bfa9662a](../../results/runs/20261214-152042_encoder-lora_RuMedSymptomRec_tune_bfa9662a/meta.json) |
| ruroberta-large | RuMedNER | acc 95.99 / f1 69.23 | [20261214-152808_encoder-lora_RuMedNER_tune_fa27c92a](../../results/runs/20261214-152808_encoder-lora_RuMedNER_tune_fa27c92a/meta.json) |
| ruroberta-large | RuMedTop3 | acc 46.11 / hit3 69.46 | [20261214-153608_encoder-lora_RuMedTop3_tune_eccb40be](../../results/runs/20261214-153608_encoder-lora_RuMedTop3_tune_eccb40be/meta.json) |
| ruroberta-large | RuMedNLI | acc 81.05 | [20261214-154832_encoder-lora_RuMedNLI_tune_332a794e](../../results/runs/20261214-154832_encoder-lora_RuMedNLI_tune_332a794e/meta.json) |
| ruroberta-large | RuMedDaNet | acc 50.00 · один класс | [20261214-155732_encoder-lora_RuMedDaNet_tune_55ff1100](../../results/runs/20261214-155732_encoder-lora_RuMedDaNet_tune_55ff1100/meta.json) |
| sapbert-xlmr | RuMedSymptomRec | acc 18.07 / hit3 34.22 | [20261214-152126_encoder-lora_RuMedSymptomRec_tune_739c4155](../../results/runs/20261214-152126_encoder-lora_RuMedSymptomRec_tune_739c4155/meta.json) |
| sapbert-xlmr | RuMedNER | acc 94.81 / f1 61.05 | [20261214-152841_encoder-lora_RuMedNER_tune_a25a7a41](../../results/runs/20261214-152841_encoder-lora_RuMedNER_tune_a25a7a41/meta.json) |
| sapbert-xlmr | RuMedTop3 | acc 43.99 / hit3 68.75 | [20261214-153706_encoder-lora_RuMedTop3_tune_8b14a239](../../results/runs/20261214-153706_encoder-lora_RuMedTop3_tune_8b14a239/meta.json) |
| sapbert-xlmr | RuMedNLI | acc 73.01 | [20261214-154930_encoder-lora_RuMedNLI_tune_25c5ae14](../../results/runs/20261214-154930_encoder-lora_RuMedNLI_tune_25c5ae14/meta.json) |
| sapbert-xlmr | RuMedDaNet | acc 59.38 | [20261214-155759_encoder-lora_RuMedDaNet_tune_944bba15](../../results/runs/20261214-155759_encoder-lora_RuMedDaNet_tune_944bba15/meta.json) |
| mmbert-base | RuMedSymptomRec | acc 30.12 / hit3 43.61 | [20261214-152229_encoder-lora_RuMedSymptomRec_tune_2eadf063](../../results/runs/20261214-152229_encoder-lora_RuMedSymptomRec_tune_2eadf063/meta.json) |
| mmbert-base | RuMedNER | acc 96.19 / f1 70.72 | [20261214-152930_encoder-lora_RuMedNER_tune_d031928b](../../results/runs/20261214-152930_encoder-lora_RuMedNER_tune_d031928b/meta.json) |
| mmbert-base | RuMedTop3 | acc 43.40 / hit3 67.81 | [20261214-153841_encoder-lora_RuMedTop3_tune_1ee51784](../../results/runs/20261214-153841_encoder-lora_RuMedTop3_tune_1ee51784/meta.json) |
| mmbert-base | RuMedNLI | acc 79.97 | [20261214-155057_encoder-lora_RuMedNLI_tune_a741e34a](../../results/runs/20261214-155057_encoder-lora_RuMedNLI_tune_a741e34a/meta.json) |
| mmbert-base | RuMedDaNet | acc 73.05 | [20261214-155838_encoder-lora_RuMedDaNet_tune_1035316c](../../results/runs/20261214-155838_encoder-lora_RuMedDaNet_tune_1035316c/meta.json) |
| rubert-large | RuMedSymptomRec | acc 22.17 / hit3 41.69 | [20261214-152343_encoder-lora_RuMedSymptomRec_tune_78dadd8d](../../results/runs/20261214-152343_encoder-lora_RuMedSymptomRec_tune_78dadd8d/meta.json) |
| rubert-large | RuMedNER | acc 95.67 / f1 67.14 | [20261214-153022_encoder-lora_RuMedNER_tune_0316e9f8](../../results/runs/20261214-153022_encoder-lora_RuMedNER_tune_0316e9f8/meta.json) |
| rubert-large | RuMedTop3 | acc 46.23 / hit3 69.93 | [20261214-154045_encoder-lora_RuMedTop3_tune_9a2408eb](../../results/runs/20261214-154045_encoder-lora_RuMedTop3_tune_9a2408eb/meta.json) |
| rubert-large | RuMedNLI | acc 78.61 | [20261214-155241_encoder-lora_RuMedNLI_tune_1224aa70](../../results/runs/20261214-155241_encoder-lora_RuMedNLI_tune_1224aa70/meta.json) |
| rubert-large | RuMedDaNet | acc 66.80 | [20261214-155922_encoder-lora_RuMedDaNet_tune_30ec7b04](../../results/runs/20261214-155922_encoder-lora_RuMedDaNet_tune_30ec7b04/meta.json) |
| ruelectra-large | RuMedSymptomRec | acc 21.69 / hit3 39.28 | [20261214-152456_encoder-lora_RuMedSymptomRec_tune_0d5dc20d](../../results/runs/20261214-152456_encoder-lora_RuMedSymptomRec_tune_0d5dc20d/meta.json) |
| ruelectra-large | RuMedNER | acc 95.13 / f1 62.33 | [20261214-153115_encoder-lora_RuMedNER_tune_46b26c1f](../../results/runs/20261214-153115_encoder-lora_RuMedNER_tune_46b26c1f/meta.json) |
| ruelectra-large | RuMedTop3 | acc 45.40 / hit3 71.70 | [20261214-154250_encoder-lora_RuMedTop3_tune_3c3f5e72](../../results/runs/20261214-154250_encoder-lora_RuMedTop3_tune_3c3f5e72/meta.json) |
| ruelectra-large | RuMedNLI | acc 70.42 | [20261214-155423_encoder-lora_RuMedNLI_tune_dcf6b97f](../../results/runs/20261214-155423_encoder-lora_RuMedNLI_tune_dcf6b97f/meta.json) |
| ruelectra-large | RuMedDaNet | acc 59.38 | [20261214-160000_encoder-lora_RuMedDaNet_tune_8931960a](../../results/runs/20261214-160000_encoder-lora_RuMedDaNet_tune_8931960a/meta.json) |
| sbert-large-nlu-ru | RuMedSymptomRec | acc 22.17 / hit3 39.04 | [20261214-152610_encoder-lora_RuMedSymptomRec_tune_de89f08c](../../results/runs/20261214-152610_encoder-lora_RuMedSymptomRec_tune_de89f08c/meta.json) |
| sbert-large-nlu-ru | RuMedNER | acc 95.85 / f1 67.53 | [20261214-153208_encoder-lora_RuMedNER_tune_450a74b7](../../results/runs/20261214-153208_encoder-lora_RuMedNER_tune_450a74b7/meta.json) |
| sbert-large-nlu-ru | RuMedTop3 | acc 45.64 / hit3 69.10 | [20261214-154455_encoder-lora_RuMedTop3_tune_c18dae03](../../results/runs/20261214-154455_encoder-lora_RuMedTop3_tune_c18dae03/meta.json) |
| sbert-large-nlu-ru | RuMedNLI | acc 77.03 | [20261214-155608_encoder-lora_RuMedNLI_tune_f7c7f33a](../../results/runs/20261214-155608_encoder-lora_RuMedNLI_tune_f7c7f33a/meta.json) |
| sbert-large-nlu-ru | RuMedDaNet | acc 62.89 | [20261214-160043_encoder-lora_RuMedDaNet_tune_88e59e16](../../results/runs/20261214-160043_encoder-lora_RuMedDaNet_tune_88e59e16/meta.json) |
