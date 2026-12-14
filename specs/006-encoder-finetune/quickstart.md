# Quickstart: прочитать результаты энкодеров

Обучение на сервере повторять не нужно. Цифры уже в реестре.

1. Отчёт и выводы: `reports/encoders/finetune.md`.
2. Машиночитаемый список прогонов: `reports/encoders/runs.json`.
3. Ответы: `results/runs/*_encoder-ft_*/preds.jsonl`, рядом `meta.json`.
4. Сводка рядом с previous art: `results/leaderboard.md`, строки `encoder-ft`.

Финальные прогоны, их больше не перезапускают:

- `20261112-150933_encoder-ft_RuMedNLI_final_8a8d53c4` (test 83.19)
- `20261113-001518_encoder-ft_RuMedDaNet_final_7ffa35f7` (test 76.17)

Чтобы заново обучить на GPU, смотри `notebooks/encoders/README.md`. Нужен отдельный venv и
`MEDBENCH_ROOT` с публичными сплитами. `private_test` скрипты не открывают.
