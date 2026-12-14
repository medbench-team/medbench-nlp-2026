# Сводная таблица RuMedBench

Сгенерировано `uv run medbench eval leaderboard`. Метрики в %: Top3/SymptomRec — Acc / Hit@3, NER — Acc / F1 (micro по сущностям), остальные — Acc. Overall — среднее 5 задач (две метрики задачи сначала усредняются), только при наличии всех пяти.

## Финальные прогоны (открытый test) против previous art

В скобках — разница с лучшим опубликованным результатом (open test, без человека) по среднему метрик задачи; ★ — SotA. † — повторный final с обоснованием.

| Система | RuMedTop3 | RuMedSymptomRec | RuMedDaNet | RuMedNLI | RuMedNER | Overall |
|---|---|---|---|---|---|---|
| encoder-ft · deepvk/RuModernBERT-base (одна модель) | 44.16 / 65.21 (-6.57) | 26.27 / 40.00 (-18.35) | 64.84 (-11.33) | 79.47 (-3.30) | 96.62 / 73.69 (-2.34) | 63.46 |
| encoder-ft · сборная (лучшая модель на задачу) | 46.59 / 71.17 (-2.37) | 26.27 / 40.00 (-18.35) | 76.17 (+0.00 ★) | 83.19 (+0.42 ★) | **97.32 / 79.70** (+1.01 ★) | 67.98 |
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
| Naive | 10.58 / 22.02 | 1.93 / 5.30 | 50.00 | 33.33 | 93.66 / 51.96 | 35.21 |
| TF-IDF + LogReg/CRF | **49.76 / 72.75** | 32.05 / 49.40 | 51.95 | 59.70 | 94.40 / 62.89 | 58.46 |
| BiLSTM | 40.88 / 63.50 | 20.24 / 31.33 | 52.34 | 60.06 | 94.74 / 63.26 | 53.87 |
| RuBERT | 39.54 / 62.29 | 18.55 / 34.22 | 67.19 | 77.64 | 96.63 / 73.53 | 61.44 |
| RuPoolBERT | 47.45 / 70.44 | 34.94 / 52.05 | 71.48 | 77.29 | 96.47 / 73.15 | 67.20 |
| RuBioBERT | 43.55 / 68.86 | 28.94 / 44.55 | 53.91 | 80.31 | 96.63 / 75.97 | 62.69 |
| RuBioRoBERTa | 46.72 / 72.87 | **44.01 / 58.95** | 76.17 | 82.77 | 97.19 / 77.81 | **71.54** |
| Human | 25.06 / 48.54 | 7.23 / 12.53 | 93.36 | 83.26 | 96.09 / 76.18 | 61.89 |

## Разработка (роль tune, открытый dev)

| Система | RuMedTop3 | RuMedSymptomRec | RuMedDaNet | RuMedNLI | RuMedNER | Overall |
|---|---|---|---|---|---|---|
| encoder-ft · deepvk/RuModernBERT-base (одна модель) | 45.05 / 66.75 | 25.78 / 38.55 | 66.02 | 82.34 | 96.83 / 77.56 | 64.72 |
| encoder-ft · сборная (лучшая модель на задачу) | 47.17 / 71.23 | 25.78 / 38.55 | 75.78 | 83.87 | **97.06 / 79.38** | **67.85** |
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
| encoder-ft · alexyalunin/RuBioRoBERTa · 91286fb6 | — | **42.41 / 54.70** | — | — | — | — |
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
