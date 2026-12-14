"""Spec 012 (T017): sweep plans and legacy seeds. No torch, no GPU."""

import yaml

from rumed.config import load_models, select_models
from rumed.registry import has_seed, seed_groups
from rumed.sweep import stage_a, stage_b
from tests.encoder_helpers import add_run


def test_stage_a_runs_nli_first_on_seed_128():
    jobs = stage_a(["RuMedNLI", "RuMedDaNet"], select_models("short", load_models()))
    assert jobs[0].task == "RuMedNLI" and {j.seed for j in jobs} == {128}
    assert len([j for j in jobs if j.task == "RuMedNLI"]) == 3  # ADR-026: RuBioRoBERTa 1 lr + RuModernBERT 2 lr


def test_stage_b_adds_missing_seeds_of_best_group(downloaded_config, tmp_path):
    cand = load_models()[1]  # rubert-base
    add_run(downloaded_config, tmp_path, "RuMedNLI", cand.checkpoint, "aaaa1111", 128, 3, lr=2e-5)
    add_run(downloaded_config, tmp_path, "RuMedNLI", cand.checkpoint, "bbbb2222", 128, 5, lr=3e-5)
    add_run(downloaded_config, tmp_path, "RuMedNLI", cand.checkpoint, "bbbb2222", 42, 5, lr=3e-5)
    groups = seed_groups(tmp_path, tmp_path / "none.yaml")
    jobs, missing = stage_b(["RuMedNLI"], [cand], groups)
    assert missing == []
    assert [(j.seed, j.overrides) for j in jobs] == [(7, {"lr": 3e-5})]


def test_legacy_run_counts_as_seed(downloaded_config, tmp_path):
    from medbench.eval import save_run
    from tests.encoder_helpers import preds_with_hits

    old = save_run("RuMedNLI", "tune", preds_with_hits("RuMedNLI", "tune", downloaded_config, 4),
                   approach="encoder-ft", model="org/m", params={"seed": 128, "lr": 3e-5},
                   config=downloaded_config, results_dir=tmp_path)
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(yaml.safe_dump([{"run_id": old.meta.run_id, "group_hash": "cccc3333" + "0" * 56,
                                       "seed": 128, "set": {"lr": 3e-5}}]))
    assert has_seed("RuMedNLI", "org/m", "cccc3333", 128, tmp_path, legacy).run_id == old.meta.run_id
    assert has_seed("RuMedNLI", "org/m", "cccc3333", 42, tmp_path, legacy) is None
    assert seed_groups(tmp_path, legacy)[0].params == {"lr": 3e-5}


def test_job_argv_round_trips_overrides(tmp_path):
    import sys
    from pathlib import Path

    from rumed.config import parse_set
    from rumed.sweep import Job, job_argv

    cand = load_models()[0]
    overrides = {"lr": 3e-5, "class_weights": "inv-sqrt", "encoder_init": "nli:508e3fba"}
    argv = job_argv(Job("RuMedDaNet", cand, 42, overrides), Path("runs-ckpt"))
    assert argv[:3] == [sys.executable, "-m", "rumed.run"]
    assert argv[argv.index("--seed") + 1] == "42" and argv[argv.index("--model") + 1] == cand.key
    assert parse_set(argv[argv.index("--set") + 1:]) == overrides


def test_danet_init_prefers_nli_with_checkpoint(downloaded_config, tmp_path):
    from rumed.config import candidate
    from rumed.run import resolve_encoder_init

    cand = candidate("rumodernbert-base")
    add_run(downloaded_config, tmp_path, "RuMedNLI", cand.checkpoint, "aaaa1111", 128, 4)  # better, no ckpt (PR #7)
    add_run(downloaded_config, tmp_path, "RuMedNLI", cand.checkpoint, "bbbb2222", 128, 2, lr=2e-5)
    ckpt = tmp_path / "ckpt"
    assert resolve_encoder_init(cand, 128, ckpt, tmp_path) == "nli:aaaa1111"  # nothing on disk → best
    (ckpt / "RuMedNLI" / cand.key / "bbbb2222-s128").mkdir(parents=True)
    assert resolve_encoder_init(cand, 128, ckpt, tmp_path) == "nli:bbbb2222"
