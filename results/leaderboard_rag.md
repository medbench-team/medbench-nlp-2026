# RuMedBench — эксперименты LLM/RAG

Accuracy и F1 в процентах; Δ в п.п. относительно последнего zero-shot на том же сплите, модели и параметрах (без retrieval). Invalid учитывается с fallback.

Smoke-прогоны не включены. Submit не имеет меток.

## Tune / dev

| Run ID | Задача | Модель | Метод | БЗ | k | Acc | Δ | Macro F1 | F1 neutral | Invalid % | N |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20261218-193927_RuMedNLI_tune_64c4b180_fc12cd | RuMedNLI | qwen3.5-4b-guff | llm-zero-shot | — | — | 60.88 | 0.00 | 59.13 | 62.71 | 0.00 | 1393 |
| 20261218-194911_RuMedNLI_tune_5d478f64_b93bee | RuMedNLI | qwen3.5-4b-guff | llm-knowledge | kb02-clinical-v1 | 10 | 64.97 | 4.09 | 64.12 | 65.32 | 0.00 | 1393 |
| 20261219-111854_RuMedNLI_tune_2295cc74_e45e8c | RuMedNLI | qwen3.5-4b-guff | llm-hybrid | kb02-clinical-v1 | 10 | 72.51 | 11.63 | 72.57 | 70.51 | 0.00 | 1393 |
| 20261218-204101_RuMedNLI_tune_b8b07b9f_9fbef4 | RuMedNLI | qwen3.5-0.8b | llm-zero-shot | — | — | 39.20 | 0.00 | 29.43 | 0.00 | 0.00 | 1393 |
| 20261218-210217_RuMedNLI_tune_ae6198ea_19f709 | RuMedNLI | qwen3.5-0.8b | llm-knowledge | kb02-clinical-v1 | 10 | 35.75 | -3.45 | 21.72 | 0.43 | 0.00 | 1393 |
| 20261219-114750_RuMedNLI_tune_ed4d91aa_198ee1 | RuMedNLI | qwen3.5-0.8b | llm-hybrid | kb02-clinical-v1 | 10 | 37.26 | -1.94 | 24.65 | 0.00 | 0.00 | 1393 |
| 20261219-075952_RuMedNLI_tune_ca50450f_18e1dc | RuMedNLI | qwen/qwen3.5-9b | llm-zero-shot | — | — | 74.01 | 0.00 | 73.79 | 71.72 | 0.00 | 1393 |
| 20261219-081231_RuMedNLI_tune_6c8a086c_a4ec09 | RuMedNLI | qwen/qwen3.5-9b | llm-knowledge | kb02-clinical-v1 | 10 | 75.31 | 1.29 | 75.26 | 73.85 | 0.00 | 1393 |
| 20261219-113224_RuMedNLI_tune_ae36e147_08cc2a | RuMedNLI | qwen/qwen3.5-9b | llm-hybrid | kb02-clinical-v1 | 10 | 81.69 | 7.68 | 81.83 | 78.61 | 0.00 | 1393 |


