# Сабмиты RuMedNLI на medbench.ru

Архивы для повторной проверки и загрузки на https://medbench.ru/upload/.
Сайт принимает zip с тремя файлами: `RuMedDaNet.jsonl`, `RuMedNLI.jsonl`, `RuMedTest.jsonl`.

| Файл | RuMedNLI | Оценка сайта |
|---|---|---|
| `medbench-rubioroberta-nli.zip` | RuBioRoBERTa, чекпоинт `nli-rubioroberta-s128` / `checkpoint-7722` | 70,38% |
| `medbench-qwen35-4b-lora-nli.zip` | Qwen3.5-4B, LoRA эпохи 2, выбор метки по log-probability | 85,16% |

В обоих архивах `RuMedDaNet.jsonl` и `RuMedTest.jsonl` взяты из сабмита glm-5.3 (`96,68%` и `90,93%`). Эти две задачи данными архивами заново не решались.

Рядом лежат те же ответы NLI в формате сайта:

- `RuMedNLI.rubioroberta.jsonl`
- `RuMedNLI.qwen35-4b-lora.jsonl`

Поля строки: `pairID`, `gold_label`. Порядок строк совпадает с `private_test_v1.jsonl`.

sha256:

- `medbench-rubioroberta-nli.zip`: `310762014780c2746a87b331269adabc685ae38eef44853fbcd42498848d517c`
- `medbench-qwen35-4b-lora-nli.zip`: `74d08a47464d84378bf589d2e4e459576d5d3e439911f0bdd39c90f93793bef8`

Прогоны в реестре: `results/runs/20261222-121801_encoder-finetune_RuMedNLI_submit_b6401f15`, `results/runs/20261222-122051_llm-lora_RuMedNLI_submit_4aef1711`.
