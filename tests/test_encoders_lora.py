from rumed.config import TASKS, candidate
from rumed.lora import EPOCHS, MODELS, params_for
from rumed import lora_queue


def test_lora_matrix(monkeypatch):
    monkeypatch.setattr(lora_queue, "list_runs", lambda: [])
    jobs = list(lora_queue.pending())
    assert len(set(jobs)) == 40
    assert set(EPOCHS) == set(TASKS)
    assert all(task == "RuMedSymptomRec" for task, _ in jobs[:8])
    for task, key in jobs:
        model = candidate(key)
        params = params_for(task, model)
        assert params["recipe"] == "lora" and params["revision"] == model.revision
        assert params["targets"] == (["Wqkv"] if key == "mmbert-base" else ["query", "value"])
        assert "encoder_init" not in params


def test_lora_resume_skips_only_matching_run(monkeypatch):
    from types import SimpleNamespace
    from medbench.eval import config_hash
    model = candidate(MODELS[0])
    task = "RuMedSymptomRec"
    digest = config_hash("encoder-lora", model.checkpoint, params_for(task, model))
    run = SimpleNamespace(task=task, role="tune", approach="encoder-lora", config_hash=digest)
    monkeypatch.setattr(lora_queue, "list_runs", lambda: [run])
    assert len(list(lora_queue.pending())) == 39
    run.approach = "encoder-ft"
    assert len(list(lora_queue.pending())) == 40
