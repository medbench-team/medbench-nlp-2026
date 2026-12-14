# LoRA на RuMedBench · проверочная выборка

Пересчитано 16 из 40 прогонов. Время обучения по реестру — 0.20 GPU-ч.
Роль tune, seed 128. Test не открывался. Прочерк означает отсутствие результата.
В Top3 и SymptomRec усредняются Acc и Hit@3, в NER — Acc и F1. В остальных задачах используется Acc.
Последний столбец — среднее по всем пяти задачам. Эти оценки нельзя сравнивать напрямую с test статьи.

| Модель | SymptomRec | NER | Top3 | NLI | DaNet | Среднее |
|---|---:|---:|---:|---:|---:|---:|
| alexyalunin/RuBioBERT | 34.70 | 79.12 | — | — | — | — |
| DeepPavlov/rubert-base-cased | 27.11 | 78.47 | — | — | — | — |
| ai-forever/ruRoberta-large | 38.92 | 82.61 | — | — | — | — |
| cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR | 26.14 | 77.93 | — | — | — | — |
| jhu-clsp/mmBERT-base | 36.87 | 83.46 | — | — | — | — |
| ai-forever/ruBert-large | 31.93 | 81.40 | — | — | — | — |
| ai-forever/ruElectra-large | 30.48 | 78.73 | — | — | — | — |
| ai-forever/sbert_large_nlu_ru | 30.60 | 81.69 | — | — | — | — |

## Метрики отдельных прогонов

| Модель | Задача | Метрики, % | Реестр |
|---|---|---|---|
| rubiobert | RuMedSymptomRec | acc 25.78 / hit3 43.61 | [20261214-151833_encoder-lora_RuMedSymptomRec_tune_977b5c71](../../results/runs/20261214-151833_encoder-lora_RuMedSymptomRec_tune_977b5c71/meta.json) |
| rubiobert | RuMedNER | acc 95.36 / f1 62.89 | [20261214-152642_encoder-lora_RuMedNER_tune_47ebe72d](../../results/runs/20261214-152642_encoder-lora_RuMedNER_tune_47ebe72d/meta.json) |
| rubert-base | RuMedSymptomRec | acc 20.00 / hit3 34.22 | [20261214-151925_encoder-lora_RuMedSymptomRec_tune_5fb2accf](../../results/runs/20261214-151925_encoder-lora_RuMedSymptomRec_tune_5fb2accf/meta.json) |
| rubert-base | RuMedNER | acc 95.15 / f1 61.79 | [20261214-152715_encoder-lora_RuMedNER_tune_b686d865](../../results/runs/20261214-152715_encoder-lora_RuMedNER_tune_b686d865/meta.json) |
| ruroberta-large | RuMedSymptomRec | acc 29.64 / hit3 48.19 | [20261214-152042_encoder-lora_RuMedSymptomRec_tune_bfa9662a](../../results/runs/20261214-152042_encoder-lora_RuMedSymptomRec_tune_bfa9662a/meta.json) |
| ruroberta-large | RuMedNER | acc 95.99 / f1 69.23 | [20261214-152808_encoder-lora_RuMedNER_tune_fa27c92a](../../results/runs/20261214-152808_encoder-lora_RuMedNER_tune_fa27c92a/meta.json) |
| sapbert-xlmr | RuMedSymptomRec | acc 18.07 / hit3 34.22 | [20261214-152126_encoder-lora_RuMedSymptomRec_tune_739c4155](../../results/runs/20261214-152126_encoder-lora_RuMedSymptomRec_tune_739c4155/meta.json) |
| sapbert-xlmr | RuMedNER | acc 94.81 / f1 61.05 | [20261214-152841_encoder-lora_RuMedNER_tune_a25a7a41](../../results/runs/20261214-152841_encoder-lora_RuMedNER_tune_a25a7a41/meta.json) |
| mmbert-base | RuMedSymptomRec | acc 30.12 / hit3 43.61 | [20261214-152229_encoder-lora_RuMedSymptomRec_tune_2eadf063](../../results/runs/20261214-152229_encoder-lora_RuMedSymptomRec_tune_2eadf063/meta.json) |
| mmbert-base | RuMedNER | acc 96.19 / f1 70.72 | [20261214-152930_encoder-lora_RuMedNER_tune_d031928b](../../results/runs/20261214-152930_encoder-lora_RuMedNER_tune_d031928b/meta.json) |
| rubert-large | RuMedSymptomRec | acc 22.17 / hit3 41.69 | [20261214-152343_encoder-lora_RuMedSymptomRec_tune_78dadd8d](../../results/runs/20261214-152343_encoder-lora_RuMedSymptomRec_tune_78dadd8d/meta.json) |
| rubert-large | RuMedNER | acc 95.67 / f1 67.14 | [20261214-153022_encoder-lora_RuMedNER_tune_0316e9f8](../../results/runs/20261214-153022_encoder-lora_RuMedNER_tune_0316e9f8/meta.json) |
| ruelectra-large | RuMedSymptomRec | acc 21.69 / hit3 39.28 | [20261214-152456_encoder-lora_RuMedSymptomRec_tune_0d5dc20d](../../results/runs/20261214-152456_encoder-lora_RuMedSymptomRec_tune_0d5dc20d/meta.json) |
| ruelectra-large | RuMedNER | acc 95.13 / f1 62.33 | [20261214-153115_encoder-lora_RuMedNER_tune_46b26c1f](../../results/runs/20261214-153115_encoder-lora_RuMedNER_tune_46b26c1f/meta.json) |
| sbert-large-nlu-ru | RuMedSymptomRec | acc 22.17 / hit3 39.04 | [20261214-152610_encoder-lora_RuMedSymptomRec_tune_de89f08c](../../results/runs/20261214-152610_encoder-lora_RuMedSymptomRec_tune_de89f08c/meta.json) |
| sbert-large-nlu-ru | RuMedNER | acc 95.85 / f1 67.53 | [20261214-153208_encoder-lora_RuMedNER_tune_450a74b7](../../results/runs/20261214-153208_encoder-lora_RuMedNER_tune_450a74b7/meta.json) |
