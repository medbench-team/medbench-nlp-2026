"""Offline RAG integration checks using the project's fixture data."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from medbench.cli import app
from medbench.eval.runs import list_runs, rescore
from medbench.rag.litellm_remote import RemoteClient
from medbench.rag.retrieval import select


def test_select_filters_group_and_duplicates():
    docs = [
        {"text": "first", "group": "excluded"},
        {"text": "second"},
        {"text": " SECOND "},
        {"text": "third"},
    ]
    found = select(docs, np.ones((4, 1)), np.ones(1), 3, excluded_group="excluded")
    assert found == [docs[1], docs[3]]


@pytest.fixture
def remote(tmp_path, monkeypatch, downloaded_config):
    shutil.copytree("configs/rag", tmp_path / "configs/rag")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_MODEL", "embed")
    kb = Path("data/knowledge/kb02-clinical-v1.jsonl")
    kb.parent.mkdir(parents=True)
    kb.write_text(
        json.dumps(dict(id="a", title="Card", text="Test", source_url="fixture"))
    )
    kb.with_suffix(".manifest.json").write_text(
        json.dumps(
            {
                "knowledge_id": kb.stem,
                "sha256": hashlib.sha256(kb.read_bytes()).hexdigest(),
            }
        )
    )
    calls = []

    def request(self, endpoint, payload=None):
        if endpoint == "/models":
            return {"data": [{"id": "mock"}, {"id": "embed"}]}
        if endpoint == "/embeddings":
            return {
                "data": [
                    {"index": i, "embedding": [1.0, 0.0]}
                    for i in range(len(payload["input"]))
                ]
            }
        assert endpoint == "/chat/completions"
        calls.append(payload["messages"][-1]["content"])
        return {"choices": [{"message": {"content": "neutral"}}]}

    monkeypatch.setattr(RemoteClient, "request", request)
    return calls


def invoke(*args):
    return CliRunner().invoke(
        app, ["rag", "run", "--model", "mock", *args], catch_exceptions=False
    )


def test_all_modes(remote, downloaded_config):
    board = Path("results/leaderboard.md")
    board.parent.mkdir()
    board.write_text("keep")
    result = invoke("--all-modes")
    assert result.exit_code == 0, result.output
    assert any("Card" in m and "Примеры других" in m for m in remote)
    assert board.read_text() == "keep"
    runs = list_runs()
    assert {m.approach for m in runs} == {
        "llm-zero-shot",
        "llm-knowledge",
        "llm-hybrid",
    }
    for meta in runs:
        stored, fresh = rescore(Path("results/runs") / meta.run_id, downloaded_config)
        assert stored == fresh
    report = Path("results/rag/leaderboard_rag.md").read_text()
    assert len(list(Path("results/rag/retrieval").glob("*.json"))) == 2
    assert "test-secret" not in report
    assert all(m.run_id in report for m in runs)


def test_smoke_and_final_guard(remote):
    assert invoke("--limit", "1").exit_code == 0
    assert len(remote) == 1 and not list_runs()
    assert invoke("--role", "final", "--all-modes").exit_code != 0
    assert invoke("--role", "final").exit_code == 0
    assert invoke("--role", "final").exit_code != 0
    assert len(list_runs()) == 1


def test_bad_manifest(remote):
    kb = Path("data/knowledge/kb02-clinical-v1.jsonl")
    kb.write_text(kb.read_text() + "\n")
    assert invoke("--config", "configs/rag/knowledge.yaml").exit_code != 0
    assert not remote and not list_runs()
