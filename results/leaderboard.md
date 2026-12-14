# Сводная таблица RuMedBench

Сгенерировано `uv run medbench eval leaderboard`. Метрики в %: Top3/SymptomRec — Acc / Hit@3, NER — Acc / F1 (micro по сущностям), остальные — Acc. Overall — среднее 5 задач (две метрики задачи сначала усредняются), только при наличии всех пяти.

## Финальные прогоны (открытый test) против previous art

В скобках — разница с лучшим опубликованным результатом (open test, без человека) по среднему метрик задачи; ★ — SotA. † — повторный final с обоснованием.

| Система | RuMedTop3 | RuMedSymptomRec | RuMedDaNet | RuMedNLI | RuMedNER | Overall |
|---|---|---|---|---|---|---|
| encoder-ft · deepvk/RuModernBERT-base (одна модель) | 44.16 / 65.21 (-6.57) | 26.27 / 40.00 (-18.35) | 64.84 (-11.33) | 79.47 (-3.30) | 96.62 / 73.69 (-2.34) | 63.46 |
| encoder-ft · сборная (лучшая модель на задачу) | 46.59 / 71.17 (-2.37) | 26.27 / 40.00 (-18.35) | 76.17 (+0.00 ★) | 83.19 (+0.42 ★) | **97.32 / 79.70** (+1.01 ★) | 67.98 |
| 014 · RuBioRoBERTa + ансамбль SymptomRec | 46.59 / 71.17 (-2.37) | **53.98 / 69.88** (+10.45 ★) | 76.17 (+0.00 ★) | 83.19 (+0.42 ★) | **97.32 / 79.70** (+1.01 ★) | **73.74** |
| encoder-ft · alexyalunin/RuBioRoBERTa · 8a8d53c4 | — | — | — | 83.19 (+0.42 ★) | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 7ffa35f7 | — | — | 76.17 (+0.00 ★) | — | — | — |
| naive · - · 0f161807 | 10.58 / 22.02 (-44.95) | 1.93 / 5.30 (-47.87) | 50.00 (-26.17) | 33.33 (-49.44) | 94.31 / 54.24 (-13.22) | 35.50 |
| linear · - · d8d9ccfb | 49.51 / 71.90 (-0.55) | 30.36 / 48.67 (-11.96) | 51.95 (-24.22) | 59.56 (-23.21) | 94.28 / 62.12 (-9.30) | 57.99 |
| llm-zero-shot · glm-5.3 · 89791f72 | — | — | 98.44 (+22.27 ★) | **86.99** (+4.22 ★) | — | — |
| llm-zero-shot · gemma4:31b · 0b20cdff | — | — | **98.83** (+22.66 ★) | 85.51 (+2.74 ★) | — | — |
| encoder-ft · deepvk/RuModernBERT-base · ce7a65cd | 44.16 / 65.21 (-6.57) | — | — | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · cf6d8ad0 | — | 26.27 / 40.00 (-18.35) | — | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · 780c83c9 | — | — | 64.84 (-11.33) | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · d874ae33 | — | — | — | 79.47 (-3.30) | — | — |
| encoder-ft · deepvk/RuModernBERT-base · a4086cc4 | — | — | — | — | 96.62 / 73.69 (-2.34) | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · e76d1cdf | 46.59 / 71.17 (-2.37) | — | — | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · cccc8f98 | — | — | — | — | **97.32 / 79.70** (+1.01 ★) | — |
| symptom-blend · SymptomRec ensemble · ad5a625f | — | **53.98 / 69.88** (+10.45 ★) | — | — | — | — |
| Naive | 10.58 / 22.02 | 1.93 / 5.30 | 50.00 | 33.33 | 93.66 / 51.96 | 35.21 |
| TF-IDF + LogReg/CRF | **49.76 / 72.75** | 32.05 / 49.40 | 51.95 | 59.70 | 94.40 / 62.89 | 58.46 |
| BiLSTM | 40.88 / 63.50 | 20.24 / 31.33 | 52.34 | 60.06 | 94.74 / 63.26 | 53.87 |
| RuBERT | 39.54 / 62.29 | 18.55 / 34.22 | 67.19 | 77.64 | 96.63 / 73.53 | 61.44 |
| RuPoolBERT | 47.45 / 70.44 | 34.94 / 52.05 | 71.48 | 77.29 | 96.47 / 73.15 | 67.20 |
| RuBioBERT | 43.55 / 68.86 | 28.94 / 44.55 | 53.91 | 80.31 | 96.63 / 75.97 | 62.69 |
| RuBioRoBERTa | 46.72 / 72.87 | 44.01 / 58.95 | 76.17 | 82.77 | 97.19 / 77.81 | 71.54 |
| Human | 25.06 / 48.54 | 7.23 / 12.53 | 93.36 | 83.26 | 96.09 / 76.18 | 61.89 |

## Разработка (роль tune, открытый dev)

| Система | RuMedTop3 | RuMedSymptomRec | RuMedDaNet | RuMedNLI | RuMedNER | Overall |
|---|---|---|---|---|---|---|
| encoder-ft · deepvk/RuModernBERT-base (одна модель) | 45.05 / 66.75 | 25.78 / 38.55 | 66.02 | 82.34 | 96.83 / 77.56 | 64.72 |
| encoder-ft · сборная (лучшая модель на задачу) | 47.17 / 71.23 | 25.78 / 38.55 | 75.78 | 83.87 | **97.06 / 79.38** | 67.85 |
| 014 · RuBioRoBERTa + ансамбль SymptomRec | 47.17 / 71.23 | **52.53 / 67.23** | 75.78 | 83.85 | **97.06 / 79.38** | **73.39** |
| encoder-ft · alexyalunin/RuBioRoBERTa · 8a8d53c4 | — | — | — | 83.87 | — | — |
| encoder-ft · deepvk/RuModernBERT-base · 5186f51a | — | — | — | 83.30 | — | — |
| encoder-ft · ai-forever/ruRoberta-large · 24263e89 | — | — | — | 80.07 | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · b4358fc4 | — | — | 50.00 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 438bf606 | — | — | 58.59 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · d6307ec3 | — | — | 50.00 | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · 45ad4cd8 | — | — | 53.91 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 15f49dd1 | — | — | 50.00 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 66951301 | — | — | 62.89 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 583fd713 | — | — | 67.97 | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · a1caab95 | — | — | 53.52 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 558655e5 | — | — | 66.02 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 277f41ed | — | — | 71.48 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · d9b1d709 | — | — | 68.75 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 7ffa35f7 | — | — | 75.78 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 5924791b | — | — | 73.44 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 79c212b4 | — | — | 73.83 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 79d3a6ff | — | — | 75.39 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · ab2e2d10 | — | — | 74.61 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 910679b8 | — | — | 74.61 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 8b7435f4 | — | — | 75.00 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 097bcf93 | — | — | 73.05 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · ac81c4fb | 10.26 / 21.11 | — | — | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · 981da5a5 | 45.28 / 68.99 | — | — | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · ca2acc79 | 46.46 / 68.75 | — | — | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 45cb7202 | — | 31.33 / 46.75 | — | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · 250199d1 | — | 27.71 / 40.00 | — | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 3e01cc26 | — | 35.18 / 52.05 | — | — | — | — |
| encoder-ft · ai-forever/ruRoberta-large · 0ed289ba | **48.70 / 70.75** | — | — | — | — | — |
| encoder-ft · ai-forever/ruRoberta-large · 54eaec2c | — | 32.77 / 49.16 | — | — | — | — |
| encoder-ft · ai-forever/ruRoberta-large · 71752a7b | 47.05 / 70.40 | — | — | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 91286fb6 | — | 42.41 / 54.70 | — | — | — | — |
| naive · - · 0f161807 | 10.26 / 21.11 | 1.93 / 5.06 | 50.00 | 33.31 | 93.94 / 56.37 | 35.53 |
| linear · - · d8d9ccfb | 47.88 / 69.10 | 28.19 / 43.61 | 51.56 | 61.67 | 94.61 / 67.19 | 57.70 |
| llm-zero-shot · gpt-oss:120b · 2248f1db | — | — | 95.31 | 82.05 | — | — |
| llm-zero-shot · glm-5.3 · 89791f72 | — | — | **96.88** | **86.00** | — | — |
| llm-zero-shot · deepseek-v4-pro:0813 · 4ea0502d | — | — | 94.92 | 78.82 | — | — |
| llm-zero-shot · gemma4:31b · 0b20cdff | — | — | 96.48 | 85.00 | — | — |
| encoder-ft · DeepPavlov/rubert-base-cased · a8c4a0c4 | — | — | — | — | 96.70 / 78.66 | — |
| encoder-ft · DeepPavlov/rubert-base-cased · 4e625686 | — | 23.13 / 37.83 | — | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · a4086cc4 | — | — | — | — | 96.83 / 77.56 | — |
| encoder-ft · deepvk/RuModernBERT-base · 34fcef53 | — | — | — | 82.34 | — | — |
| encoder-ft · deepvk/RuModernBERT-base · 780c83c9 | — | — | 66.02 | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 0d2b65d1 | 48.00 / 70.17 | — | — | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · e76d1cdf | 47.17 / 71.23 | — | — | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · ce7a65cd | 45.05 / 66.75 | — | — | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · abd943dd | 43.40 / 66.63 | — | — | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · fc276f65 | — | 2.65 / 6.75 | — | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · 274cdacc | — | 2.65 / 6.75 | — | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · cf6d8ad0 | — | 25.78 / 38.55 | — | — | — | — |
| encoder-ft · deepvk/RuModernBERT-base · 9c1a7be3 | — | 22.41 / 38.31 | — | — | — | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · bc779aa5 | — | — | — | — | 96.92 / 78.65 | — |
| encoder-ft · alexyalunin/RuBioRoBERTa · cccc8f98 | — | — | — | — | **97.06 / 79.38** | — |
| encoder-ft · deepvk/RuModernBERT-base · 3ebd83ed | — | — | — | — | 96.74 / 76.95 | — |
| encoder-ft · deepvk/RuModernBERT-base · d874ae33 | — | — | — | 82.34 | — | — |
| encoder-lora · alexyalunin/RuBioBERT · 977b5c71 | — | 25.78 / 43.61 | — | — | — | — |
| encoder-lora · DeepPavlov/rubert-base-cased · 5fb2accf | — | 20.00 / 34.22 | — | — | — | — |
| encoder-lora · ai-forever/ruRoberta-large · bfa9662a | — | 29.64 / 48.19 | — | — | — | — |
| encoder-lora · cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR · 739c4155 | — | 18.07 / 34.22 | — | — | — | — |
| encoder-lora · jhu-clsp/mmBERT-base · 2eadf063 | — | 30.12 / 43.61 | — | — | — | — |
| encoder-lora · ai-forever/ruBert-large · 78dadd8d | — | 22.17 / 41.69 | — | — | — | — |
| encoder-lora · ai-forever/ruElectra-large · 0d5dc20d | — | 21.69 / 39.28 | — | — | — | — |
| encoder-lora · ai-forever/sbert_large_nlu_ru · de89f08c | — | 22.17 / 39.04 | — | — | — | — |
| encoder-lora · alexyalunin/RuBioBERT · 47ebe72d | — | — | — | — | 95.36 / 62.89 | — |
| encoder-lora · DeepPavlov/rubert-base-cased · b686d865 | — | — | — | — | 95.15 / 61.79 | — |
| encoder-lora · ai-forever/ruRoberta-large · fa27c92a | — | — | — | — | 95.99 / 69.23 | — |
| encoder-lora · cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR · a25a7a41 | — | — | — | — | 94.81 / 61.05 | — |
| encoder-lora · jhu-clsp/mmBERT-base · d031928b | — | — | — | — | 96.19 / 70.72 | — |
| encoder-lora · ai-forever/ruBert-large · 0316e9f8 | — | — | — | — | 95.67 / 67.14 | — |
| encoder-lora · ai-forever/ruElectra-large · 46b26c1f | — | — | — | — | 95.13 / 62.33 | — |
| encoder-lora · ai-forever/sbert_large_nlu_ru · 450a74b7 | — | — | — | — | 95.85 / 67.53 | — |
| encoder-lora · alexyalunin/RuBioBERT · c835bf08 | 44.69 / 68.28 | — | — | — | — | — |
| encoder-lora · DeepPavlov/rubert-base-cased · 535f0304 | 43.51 / 68.28 | — | — | — | — | — |
| encoder-lora · ai-forever/ruRoberta-large · eccb40be | 46.11 / 69.46 | — | — | — | — | — |
| encoder-lora · cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR · 8b14a239 | 43.99 / 68.75 | — | — | — | — | — |
| encoder-lora · jhu-clsp/mmBERT-base · 1ee51784 | 43.40 / 67.81 | — | — | — | — | — |
| encoder-lora · ai-forever/ruBert-large · 9a2408eb | 46.23 / 69.93 | — | — | — | — | — |
| encoder-lora · ai-forever/ruElectra-large · 3c3f5e72 | 45.40 / 71.70 | — | — | — | — | — |
| encoder-lora · ai-forever/sbert_large_nlu_ru · c18dae03 | 45.64 / 69.10 | — | — | — | — | — |
| encoder-lora · alexyalunin/RuBioBERT · 89b5474c | — | — | — | 78.75 | — | — |
| encoder-lora · DeepPavlov/rubert-base-cased · 723b1d9c | — | — | — | 75.31 | — | — |
| encoder-lora · ai-forever/ruRoberta-large · 332a794e | — | — | — | 81.05 | — | — |
| encoder-lora · cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR · 25c5ae14 | — | — | — | 73.01 | — | — |
| encoder-lora · jhu-clsp/mmBERT-base · a741e34a | — | — | — | 79.97 | — | — |
| encoder-lora · ai-forever/ruBert-large · 1224aa70 | — | — | — | 78.61 | — | — |
| encoder-lora · ai-forever/ruElectra-large · dcf6b97f | — | — | — | 70.42 | — | — |
| encoder-lora · ai-forever/sbert_large_nlu_ru · f7c7f33a | — | — | — | 77.03 | — | — |
| encoder-lora · alexyalunin/RuBioBERT · dc16fc08 | — | — | 58.59 | — | — | — |
| encoder-lora · DeepPavlov/rubert-base-cased · 1d8ee651 | — | — | 68.36 | — | — | — |
| encoder-lora · ai-forever/ruRoberta-large · 55ff1100 | — | — | 50.00 | — | — | — |
| encoder-lora · cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR · 944bba15 | — | — | 59.38 | — | — | — |
| encoder-lora · jhu-clsp/mmBERT-base · 1035316c | — | — | 73.05 | — | — | — |
| encoder-lora · ai-forever/ruBert-large · 30ec7b04 | — | — | 66.80 | — | — | — |
| encoder-lora · ai-forever/ruElectra-large · 8931960a | — | — | 59.38 | — | — | — |
| encoder-lora · ai-forever/sbert_large_nlu_ru · 88e59e16 | — | — | 62.89 | — | — | — |
| symptom014 · ai-forever/ruRoberta-large · f79cbc3f | — | 37.59 / 53.01 | — | — | — | — |
| symptom014 · jhu-clsp/mmBERT-base · 251aab59 | — | 28.19 / 41.45 | — | — | — | — |
| symptom014 · alexyalunin/RuBioRoBERTa · 8165813d | — | 43.37 / 58.07 | — | — | — | — |
| symptom014 · alexyalunin/RuBioRoBERTa · 77d2abdb | — | 30.60 / 48.67 | — | — | — | — |
| symptom014 · ai-forever/ruRoberta-large · 8e6448c6 | — | 45.06 / 61.20 | — | — | — | — |
| symptom014 · ai-forever/ruRoberta-large · 320dbf53 | — | 33.73 / 50.84 | — | — | — | — |
| symptom014 · jhu-clsp/mmBERT-base · a88eddd6 | — | 32.53 / 47.47 | — | — | — | — |
| symptom014 · alexyalunin/RuBioRoBERTa · efc3d0e3 | — | 42.89 / 55.42 | — | — | — | — |
| symptom014 · ai-forever/ruRoberta-large · 68fb02ce | — | 46.02 / 62.17 | — | — | — | — |
| symptom014 · alexyalunin/RuBioRoBERTa · 675229ac | — | 43.86 / 58.31 | — | — | — | — |
| symptom014 · ai-forever/ruRoberta-large · 2090105d | — | 46.75 / 60.96 | — | — | — | — |
| symptom014 · ai-forever/ruRoberta-large · 2a7deee4 | — | 46.75 / 60.48 | — | — | — | — |
| symptom014 · ai-forever/ruRoberta-large · 899bd7c3 | — | 45.30 / 59.28 | — | — | — | — |
| symptom014 · alexyalunin/RuBioRoBERTa · d8946f55 | — | 44.58 / 58.31 | — | — | — | — |
| symptom014 · ai-forever/ruRoberta-large · 633df4ca | — | 46.75 / 60.48 | — | — | — | — |
| symptom014 · ai-forever/ruRoberta-large · 5372359a | — | 42.89 / 60.96 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · 010494f5 | — | 47.71 / 63.61 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · 245fa7dd | — | 44.34 / 61.45 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · 55f3354f | — | 46.75 / 64.34 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · 7930783e | — | 35.66 / 52.77 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · 7a3b8ecf | — | 37.35 / 54.46 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · 9fa29aa2 | — | 48.19 / 64.58 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · ad5a625f | — | **52.53 / 67.23** | — | — | — | — |
| symptom-blend · SymptomRec ensemble · bb4d14b9 | — | 35.18 / 54.70 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · cd2e3e25 | — | 51.08 / 65.06 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · fb8e9c1f | — | 46.27 / 62.17 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · 4b844d22 | — | 44.58 / 59.28 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · 5691fe5f | — | 47.95 / 61.69 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · 72ca9836 | — | 44.10 / 59.04 | — | — | — | — |
| symptom-blend · SymptomRec ensemble · a4c76014 | — | 47.47 / 60.72 | — | — | — | — |
| symptom014-reuse · alexyalunin/RuBioRoBERTa · 1d9cb0bb | — | — | — | 83.85 | — | — |

## Закрытый test сайта medbench.ru

Сравнивать только с нашими сабмитами на сайт (ADR-016).

| Система | RuMedDaNet | RuMedNLI | RuMedTest | Источник |
|---|---|---|---|---|
| ChatGPT (text-davinci-003) | 89.30 | 61.30 | 35.00 | sb-ai-lab/MedBench lb_submissions/SAI/ChatGPT/README.md |

## Источники previous art

- Naive: Blinov et al., 2022 (arXiv:2201.06499), Table 3
- TF-IDF + LogReg/CRF: Blinov et al., 2022, Table 3
- BiLSTM: Blinov et al., 2022, Table 3
- RuBERT: Blinov et al., 2022, Table 3
- RuPoolBERT: Blinov et al., 2022, Table 3
- RuBioBERT: README sb-ai-lab/MedBench; arXiv:2204.03951
- RuBioRoBERTa: README sb-ai-lab/MedBench; arXiv:2204.03951
- Human: Blinov et al., 2022, Table 3 (overall recomputed by us from code/human)
