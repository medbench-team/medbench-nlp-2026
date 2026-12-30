# Tasks: 006 encoder-finetune

Спека в работе. Ниже отмечено то, что уже лежит в этой ветке. Пункты без отметки остаются
на следующие PR.

## Уже в ветке

- [X] T001 Скрипты fine-tune в `notebooks/encoders/`, без чтения `private_test`
- [X] T002 Импорт всех сохранённых прогонов в `results/runs/` с `approach=encoder-ft`
- [X] T003 Один final на NLI (`8a8d53c4`) и один final на DaNet (`7ffa35f7`), hash совпадает с dev
- [X] T004 Отчёт `reports/encoders/finetune.md` и индекс `reports/encoders/runs.json`
- [X] T005 Строки `encoder-ft` в `results/leaderboard.md`

## Не в этой ветке

- [ ] T006 multilingual-e5 на NLI и DaNet
- [ ] T007 RuMedNER
- [ ] T008 Холст 006 в Klyaksa и стикер ADR, если команда зафиксирует отдельное решение
