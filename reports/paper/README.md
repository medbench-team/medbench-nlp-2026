# Отчёт по RuMedBench

Для сборки нужны [main.tex](main.tex) и [lit.bib](lit.bib) в одном каталоге.
В Overleaf выберите XeLaTeX. Локально выполните `tectonic main.tex`.
[Готовый PDF](main.pdf) собран с библиографией BibTeX в стиле apalike.

Отчёт следует структуре шаблона курса. Для кириллицы использован fontspec.

## Источники чисел

- [Размеры выборок](../data/stats.md) и [пересечения с сайтом](../data/overlap.md).
- [Выбор энкодеров](../encoders/overall.md), [ансамбль](../encoders/symptom014.md) и [открытый тест](../../results/leaderboard.md).
- [Сравнение вариантов Qwen](../llm/leaderboard_compare.md) и [оценки сайта](../submissions.md).
- Предварительные серии с [энкодерами](../encoders/initial_model_study.md) и [медицинскими LLM](../llm/medical_models.md).
- [Разведочный эксперимент Jev D3](../llm/jev/README.md) и [метрики запусков](../llm/jev/metrics/). Инструкцию уточняли на открытом тесте, поэтому результаты исключены из Overall.
- [Результаты RAG на валидационной выборке RuMedNLI](https://github.com/medbench-team/medbench-nlp-2026/blob/8853930fbac346f7035035a376696ba15003824c/results/leaderboard_rag.md).
