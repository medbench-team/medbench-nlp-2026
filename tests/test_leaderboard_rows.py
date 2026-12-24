"""Spec 012 (T032): composite Overall rows from configs/encoders/overall_rows.yaml."""

import pytest
import yaml

from medbench.eval.leaderboard import build_leaderboard
from medbench.eval.metrics import OVERALL_TASKS, TaskMetrics, overall
from tests.encoder_helpers import add_run

PREV = "configs/previous_art.yaml"


def _five(config, results, role="tune", model="org/m"):
    return {t: add_run(config, results, t, model, "g", 128, 2, role=role).meta for t in OVERALL_TASKS}


def _rows(path, runs, kind="single-model", role="tune", name="encoder · m"):
    path.write_text(yaml.safe_dump([{"name": name, "kind": kind, "role": role,
                                     "runs": {t: m.run_id for t, m in runs.items()}}], allow_unicode=True))
    return path


def test_row_overall_matches_eval(downloaded_config, tmp_path):
    runs = _five(downloaded_config, tmp_path)
    lb = build_leaderboard(tmp_path, PREV, _rows(tmp_path / "rows.yaml", runs))
    row = lb.tune[0]
    assert row.system == "encoder · m"
    expected = overall({t: TaskMetrics(acc=m.metrics["acc"], hit3=m.metrics.get("hit3"), f1=m.metrics.get("f1"))
                        for t, m in runs.items()})
    assert row.overall == pytest.approx(expected)
    assert lb.final == []


def test_bad_rows_name_the_row(downloaded_config, tmp_path):
    runs = _five(downloaded_config, tmp_path)
    broken = dict(runs)
    broken["RuMedNLI"] = runs["RuMedNER"]
    with pytest.raises(ValueError, match="encoder · m"):
        build_leaderboard(tmp_path, PREV, _rows(tmp_path / "rows.yaml", broken))
    with pytest.raises(ValueError, match="encoder · m"):
        build_leaderboard(tmp_path, PREV, _rows(tmp_path / "rows.yaml", runs, role="final"))
    other = add_run(downloaded_config, tmp_path, "RuMedNLI", "org/other", "g", 128, 2).meta
    with pytest.raises(ValueError, match="модели разные"):
        build_leaderboard(tmp_path, PREV, _rows(tmp_path / "rows.yaml", {**runs, "RuMedNLI": other}))
    lb = build_leaderboard(tmp_path, PREV, _rows(tmp_path / "rows.yaml", {**runs, "RuMedNLI": other}, kind="composite"))
    assert lb.tune[0].overall is not None
    missing = {t: m for t, m in runs.items() if t != "RuMedNER"}
    with pytest.raises(ValueError):
        build_leaderboard(tmp_path, PREV, _rows(tmp_path / "rows.yaml", missing))
