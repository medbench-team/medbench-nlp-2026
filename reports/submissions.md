# Сабмиты на medbench.ru

Оценки закрытого test сайта (= открытый `private_test`). Метрика — Accuracy, %. Сравнивать только
с другими результатами сайта: с открытым test эти числа не смешиваются (ADR-016).

Архивы собираются `uv run medbench eval submit` в `results/submissions/` (вне git); прогоны —
`results/runs/<run_id>/` (вне git, ответы LLM воспроизводятся из кеша `data/llm_cache/`).

## Итог по задачам

| Задача | Лучшее наше | Чем | Лучшее опубликованное на сайте |
|---|---|---|---|
| RuMedTest | **90.93** | glm-5.3, zero-shot, промпт v1 | 35.00 — ChatGPT (text-davinci-003) |
| RuMedNLI | 41.28 | linear (TF-IDF + LogReg) | 61.30 — ChatGPT |
| RuMedDaNet | 55.66 | linear (TF-IDF + LogReg) | 89.30 — ChatGPT |

## История

### 2026-11-30 · `20261130-135311.zip`

sha256 `0dc61d2f31d14c2b621cf25c80abd15c25a9c8fd347d9c5e4fb62f044d5d2e87`

| Задача | Прогон | Подход | Сайт |
|---|---|---|---|
| RuMedTest | `20261118-012843_llm-zero-shot_RuMedTest_submit_89791f72` | glm-5.3, zero-shot | **90.93** |
| RuMedNLI | `20261117-213229_linear_RuMedNLI_submit_d8d9ccfb` | linear | 41.28 |
| RuMedDaNet | `20261117-213246_linear_RuMedDaNet_submit_d8d9ccfb` | linear | 55.66 |

- Формат архива подтверждён: сайт принял `RuMedDaNet.jsonl`, `RuMedNLI.jsonl`, `RuMedTest.jsonl`
  (как в официальном `sample_submission.zip`). ECG2Pathology мы не делаем — сайт сообщает об
  отсутствии файла, это ожидаемо.
- NLI и DaNet в этом архиве — бейзлайн: submit-прогоны glm-5.3 для них ещё не были готовы.
- Чтобы результат попал на лидерборд сайта, нужен PR с кодом воспроизведения в
  github.com/sb-ai-lab/MedBench или письмо на MedBench@yandex.ru.
