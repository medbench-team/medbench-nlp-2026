"""Spec 012 (T031): selection rules R6 on a synthetic registry. No torch."""

import pytest

from medbench.eval.metrics import OVERALL_TASKS
from rumed.registry import seed_groups
from rumed.select import SelectionError, best_per_pair, build_selection, overall_rows
from tests.encoder_helpers import add_run

A, B = "org/base", "org/large"
SIZES = {A: "base", B: "large"}


def _model(config, results, model, right, seeds=(128, 42, 7), group="g1", tasks=OVERALL_TASKS):
    for task in tasks:
        for seed in seeds:
            add_run(config, results, task, model, f"{group}{task[-3:]}", seed, right(task, seed))


def _groups(tmp_path):
    return seed_groups(tmp_path, tmp_path / "none.yaml")


def test_single_and_composite(downloaded_config, tmp_path):
    # the fixture has 4 tune examples per task
    _model(downloaded_config, tmp_path, A, lambda t, s: 2 if t == "RuMedNER" else 3)
    _model(downloaded_config, tmp_path, B, lambda t, s: 4 if t == "RuMedNER" else 1)
    sel = build_selection(_groups(tmp_path), SIZES)
    assert sel["single_model"]["model"] == A
    assert sel["composite"]["tasks"]["RuMedNER"]["model"] == B
    assert sel["composite"]["tasks"]["RuMedNLI"]["model"] == A
    assert sel["planned_finals"] == 6  # 5 of the single model + NER of B
    rows = overall_rows(sel, "tune")
    assert [r["kind"] for r in rows] == ["single-model", "composite"]
    assert overall_rows(sel, "final") == []  # no finals yet


def test_tie_goes_to_smaller_model_and_smaller_seed(downloaded_config, tmp_path):
    _model(downloaded_config, tmp_path, B, lambda t, s: 3)
    _model(downloaded_config, tmp_path, A, lambda t, s: 3)
    sel = build_selection(_groups(tmp_path), SIZES)
    assert sel["single_model"]["model"] == A
    assert all(p["model"] == A for p in sel["composite"]["tasks"].values())  # tie → single-model config
    assert all(p["seed"] == 7 for p in sel["single_model"]["tasks"].values())


def test_three_seed_groups_beat_lucky_single_seed(downloaded_config, tmp_path):
    _model(downloaded_config, tmp_path, A, lambda t, s: 3, group="full")
    add_run(downloaded_config, tmp_path, "RuMedNLI", A, "lucky", 128, 4)
    best = best_per_pair(_groups(tmp_path))
    assert best[(A, "RuMedNLI")].group.startswith("full")


def test_few_seeds_need_a_reason(downloaded_config, tmp_path):
    _model(downloaded_config, tmp_path, A, lambda t, s: 3, seeds=(128,))
    with pytest.raises(SelectionError, match="allow-few-seeds"):
        build_selection(_groups(tmp_path), SIZES)
    sel = build_selection(_groups(tmp_path), SIZES, allow_few_seeds="budget")
    assert sel["few_seeds"]["reason"] == "budget"


def test_existing_final_is_reused(downloaded_config, tmp_path):
    _model(downloaded_config, tmp_path, A, lambda t, s: 4 if s == 128 else 3)
    add_run(downloaded_config, tmp_path, "RuMedNLI", A, "g1NLI", 128, 4, role="final")
    sel = build_selection(_groups(tmp_path), SIZES)
    assert sel["single_model"]["tasks"]["RuMedNLI"]["final_run_id"] is not None
    assert sel["planned_finals"] == 4


def test_too_many_finals(downloaded_config, tmp_path):
    _model(downloaded_config, tmp_path, A, lambda t, s: 3)
    _model(downloaded_config, tmp_path, B, lambda t, s: 2 if t in ("RuMedNLI",) else 4)
    sel = build_selection(_groups(tmp_path), SIZES)
    assert sel["planned_finals"] <= 8


def test_final_plan_dedupes_and_skips_existing(downloaded_config, tmp_path):
    from rumed.final import FinalError, planned, selection_commit

    _model(downloaded_config, tmp_path, A, lambda t, s: 3)
    sel = build_selection(_groups(tmp_path), SIZES)
    jobs = planned(sel)
    assert len(jobs) == sel["planned_finals"] == 5  # composite = single model here, no duplicates
    with pytest.raises(FinalError):
        selection_commit(tmp_path / "selection.json")  # never committed


def test_report_distinguishes_single_seed_from_measured_spread():
    from types import SimpleNamespace

    from rumed.report import score_cell

    assert score_cell(SimpleNamespace(n_seeds=1, mean=82.3)) == "82.30 (n=1)"
    assert score_cell(SimpleNamespace(n_seeds=3, mean=82.3, std=0.2)) == "82.30 ± 0.20 (n=3)"
