# Отчёт по RuMedBench

В Overleaf выберите XeLaTeX и основной файл [main.tex](main.tex).
Для локальной сборки из этой папки выполните `tectonic main.tex`.
Весь текст от аннотации до списка литературы находится в [study.tex](study.tex).
Чтобы перенести его в [шаблон курса](https://www.overleaf.com/project/5ec4dc1485a4c10001541efd),
подключите `\input{study}` после титульного блока. Нужны русский язык, booktabs и hyperref.
Текущая обложка временная. Перед сдачей сверьте оформление и имена участников.

## Источники чисел

- [Размеры выборок](../data/stats.md) и [пересечения с сайтом](../data/overlap.md).
- [Выбор энкодеров](../encoders/overall.md), [ансамбль](../encoders/symptom014.md) и [открытый тест](../../results/leaderboard.md).
- [Сравнение вариантов Qwen](../llm/leaderboard_compare.md) и [оценки сайта](../submissions.md).
- Предварительные серии с [энкодерами](../encoders/initial_model_study.md) и [медицинскими LLM](../llm/medical_models.md).
