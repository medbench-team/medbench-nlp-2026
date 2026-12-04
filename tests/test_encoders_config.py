"""Spec 012 (T008): encoder configurations and their identity. No torch, no network."""

from pathlib import Path

import pytest
import yaml

from rumed.config import (
    TASKS,
    grid_points,
    group_hash,
    load_models,
    load_task_config,
    parse_set,
    point_for,
    run_params,
    select_models,
)

REAL = Path("configs/encoders")


def test_real_configs_load():
    models = load_models(REAL / "models.yaml")
    assert len(models) == 10
    assert {m.key for m in select_models("short", models)} == {"rubioroberta", "rubert-base", "ruroberta-large", "rumodernbert-base"}
    for task in TASKS:
        tc = load_task_config(task, REAL)
        assert tc.task == task
        assert grid_points(tc, "base") and grid_points(tc, "large")


def test_grid_expansion_counts():
    nli = load_task_config("RuMedNLI", REAL)
    assert len(grid_points(nli, "base")) == 2
    top3 = load_task_config("RuMedTop3", REAL)
    points = grid_points(top3, "large")
    assert len(points) == 4  # lr × class_weights
    assert all(p["select_metric"] == "acc+hit3" and p["recipe"] == "hf-trainer" for p in points)


def test_group_hash_ignores_seed_and_key_order():
    cand = load_models(REAL / "models.yaml")[0]
    point = grid_points(load_task_config("RuMedNLI", REAL), cand.size)[0]
    a = run_params(point, 128, cand)
    b = run_params(dict(reversed(list(point.items()))), 42, cand)
    assert group_hash("RuMedNLI", cand.checkpoint, a) == group_hash("RuMedNLI", cand.checkpoint, b)
    assert group_hash("RuMedNLI", cand.checkpoint, a) != group_hash("RuMedDaNet", cand.checkpoint, a)
    c = run_params({**point, "lr": 9e-9}, 128, cand)
    assert group_hash("RuMedNLI", cand.checkpoint, a) != group_hash("RuMedNLI", cand.checkpoint, c)


def test_run_params_only_define_answers():
    cand = load_models(REAL / "models.yaml")[0]
    params = run_params(grid_points(load_task_config("RuMedNLI", REAL), cand.size)[0], 7, cand)
    assert params["seed"] == 7 and params["revision"] == cand.revision and params["data_source"] == "roles"
    assert not {"best_epoch", "best_global_step", "source_dir"} & set(params)


def test_models_reject_duplicates_and_bad_revision(tmp_path):
    row = {"key": "a", "checkpoint": "org/a", "revision": "0" * 40, "group": "russian", "size": "base", "list": "short"}
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump([row, row]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_models(path)
    path.write_text(yaml.safe_dump([{**row, "revision": ""}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_models(path)


def test_parse_set_and_point_overrides():
    assert parse_set(["lr=3e-5", "class_weights=none"]) == {"lr": 3e-5, "class_weights": "none"}
    cand = load_models(REAL / "models.yaml")[1]
    assert point_for("RuMedNER", cand, {"lr": 5e-5}, REAL)["lr"] == 5e-5
    with pytest.raises(ValueError, match="unknown params"):
        point_for("RuMedNER", cand, {"nope": 1}, REAL)
