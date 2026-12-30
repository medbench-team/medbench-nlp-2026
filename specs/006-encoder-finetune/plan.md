# Implementation Plan: Дообучение энкодеров

**Branch**: `006-encoder-finetune` | **Date**: 2026-12-01 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/006-encoder-finetune/spec.md`

**Klyaksa**: холст спеки 006 ещё не заведён. Решения этой ветки записаны в
`reports/encoders/finetune.md`, стикер ADR на «03 Decisions» не добавлялся.

## Summary

Скрипты fine-tune лежат в `notebooks/encoders/` и запускаются отдельно от `uv run medbench`:
на сервере нет GPU. Ответы импортированы в общий реестр через тот же формат, что пишет
`medbench.eval.save_run`: `approach=encoder-ft`, `preds.jsonl`, `meta.json`. Отчёт для людей
устроен как `reports/baselines/reproduction.md` и `reports/llm/ceiling.md`.

## Technical Context

**Language/Version**: Python 3.12. Обучение: torch 2.6 (cu124), transformers 5.x, fp32.

**Primary Dependencies**: новые зависимости в `pyproject.toml` не добавлялись. Стек обучения
перечислен в `notebooks/encoders/requirements.txt` и ставится в отдельный venv, не в системный
Python и не в venv `uv` этого репозитория.

**Storage**: прогоны `results/runs/`; отчёт `reports/encoders/finetune.md` и `runs.json`.
Веса (`best.pt`, чекпоинты Trainer, кэш Hugging Face) вне git.

**Testing**: цифры отчёта сверены с исходными `summary.json` и пересчитаны по парам
gold/prediction в импортированных `preds.jsonl`. Повторный test не запускался.

**Target Platform**: одна H100 для обучения. Чтение отчёта и сводки на CPU.

**Project Type**: скрипты в `notebooks/` плюс записи в реестре прогонов. Отдельной команды
`uv run medbench encoders` нет: конституция не требует обучать энкодер на сервере без GPU.

## Project Structure

```text
notebooks/encoders/
  README.md
  requirements.txt
  src/rumed/            # загрузка публичных сплитов и общий fine-tune
  scripts/              # цикл DaNet из ноутбука статьи, ансамбль, один test
reports/encoders/
  finetune.md
  runs.json
results/runs/<run_id>/{meta.json,preds.jsonl}
specs/006-encoder-finetune/
```

`private_test` загрузчик не открывает: допустимые сплиты только `train`, `dev`, `test`.

## Complexity Tracking

Новый подпакет `src/medbench/encoders` не заводился. Обучение не встраивается в CLI, потому что
его нельзя повторить на сервере проекта. Реестр прогонов при этом общий со спеками 003 и 004.
