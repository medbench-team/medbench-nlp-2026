# Сабмиты на medbench.ru

Оценки закрытого test сайта (= открытый `private_test`). Метрика — Accuracy, %. Сравнивать только
с другими результатами сайта: с открытым test эти числа не смешиваются (ADR-016).

Архивы собираются `uv run medbench eval submit` в `results/submissions/` (вне git); прогоны —
`results/runs/<run_id>/` (в git, ADR-017): из них архив можно пересобрать в любой момент.

## Итог по задачам

| Задача | Лучшее наше | Чем | Лучшее опубликованное на сайте |
|---|---|---|---|
| RuMedTest | **90.93** | glm-5.3, zero-shot, промпт v1 | 35.00 — ChatGPT (text-davinci-003) |
| RuMedNLI | **84.38** | glm-5.3, zero-shot, промпт v1 | 61.30 — ChatGPT |
| RuMedDaNet | **96.68** | glm-5.3, zero-shot, промпт v1 | 89.30 — ChatGPT |

Все три задачи сайта — выше лучшего опубликованного результата (на 56, 23 и 7 п.п.).

## История

### 2026-11-30 · `20261130-145523.zip`

sha256 `0d5a4889e918a9f229d93d3563ea105a9403a5087ca8f3660c773877b741dc49`

| Задача | Прогон | Подход | Сайт |
|---|---|---|---|
| RuMedTest | `20261118-012843_llm-zero-shot_RuMedTest_submit_89791f72` | glm-5.3, zero-shot | **90.93** |
| RuMedNLI | `20261130-144924_llm-zero-shot_RuMedNLI_submit_89791f72` | glm-5.3, zero-shot | **84.38** |
| RuMedDaNet | `20261130-145511_llm-zero-shot_RuMedDaNet_submit_89791f72` | glm-5.3, zero-shot | **96.68** |

- Все три задачи — одна конфигурация (`config_hash` 89791f72), выбранная только по tune (ADR-021).
- На NLI модель чаще отвечает `neutral` (43% ответов) — кандидат на улучшение промптом (спека 005).
- Для сравнения на открытом test та же конфигурация: NLI 86.99, DaNet 98.44 — порядок совпадает,
  но числа из разных наборов примеров не смешиваются.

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
