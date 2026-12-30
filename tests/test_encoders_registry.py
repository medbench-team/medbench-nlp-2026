"""Spec 012 (T012): grouping encoder runs by configuration and seed."""

import pytest
import yaml

from rumed.registry import gpu_hours, parse_notes, seed_groups
from tests.encoder_helpers import add_run


def test_parse_notes():
    assert parse_notes("group=abcd1234; best_epoch=7; truncated=0.01") == {
        "group": "abcd1234", "best_epoch": "7", "truncated": "0.01"}
    assert parse_notes(None) == {}


def test_groups_mean_std_best_seed(downloaded_config, tmp_path):
    for seed, right in ((128, 3), (42, 5), (7, 5)):
        add_run(downloaded_config, tmp_path, "RuMedNLI", "org/m", "aaaa1111", seed, right)
    add_run(downloaded_config, tmp_path, "RuMedNLI", "org/m", "bbbb2222", 128, 1, lr=1e-5)
    groups = {g.group: g for g in seed_groups(tmp_path, tmp_path / "none.yaml")}
    a = groups["aaaa1111"]
    assert a.n_seeds == 3 and a.state == "stage-b"
    assert a.best_seed == 7  # tie between 42 and 7 → smaller seed
    assert a.mean == pytest.approx(sum(a.scores.values()) / 3)
    assert a.std > 0
    assert groups["bbbb2222"].state == "stage-a"
    assert sum(gpu_hours(tmp_path).values()) == pytest.approx(4 / 60)


def test_final_and_unmapped_runs(downloaded_config, tmp_path):
    add_run(downloaded_config, tmp_path, "RuMedNLI", "org/m", "aaaa1111", 128, 3)
    add_run(downloaded_config, tmp_path, "RuMedNLI", "org/m", "aaaa1111", 128, 3, role="final")
    from medbench.eval import save_run
    from tests.encoder_helpers import preds_with_hits

    legacy = save_run("RuMedNLI", "tune", preds_with_hits("RuMedNLI", "tune", downloaded_config, 2),
                      approach="encoder-ft", model="org/m", params={"seed": 1}, config=downloaded_config,
                      results_dir=tmp_path)
    groups = seed_groups(tmp_path, tmp_path / "none.yaml")
    assert len(groups) == 1 and groups[0].state == "final-done" and 128 in groups[0].final
    legacy_file = tmp_path / "legacy.yaml"
    legacy_file.write_text(yaml.safe_dump([{"run_id": legacy.meta.run_id, "group_hash": "aaaa1111", "seed": 99}]))
    groups = seed_groups(tmp_path, legacy_file)
    assert groups[0].legacy and set(groups[0].tune) == {128, 99}
