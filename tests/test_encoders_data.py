"""Spec 012 (T009): encoder data comes only from project roles. No torch, no network."""

import pytest

from medbench.data import get_role
from rumed.data import example_label, example_texts, load_role


@pytest.mark.parametrize("task", ["RuMedNLI", "RuMedDaNet", "RuMedTop3", "RuMedSymptomRec", "RuMedNER"])
def test_roles_match_get_role(downloaded_config, task):
    for role in ("train", "tune", "final"):
        got = load_role(task, role, downloaded_config)
        assert [e.id for e in got] == [e.id for e in get_role(task, role, downloaded_config)]


def test_texts_and_labels(downloaded_config):
    nli = load_role("RuMedNLI", "train", downloaded_config)[0]
    assert len(example_texts(nli)) == 2 and example_label(nli) in {"entailment", "contradiction", "neutral"}
    top3 = load_role("RuMedTop3", "train", downloaded_config)[0]
    assert len(example_texts(top3)) == 1
    ner = load_role("RuMedNER", "train", downloaded_config)[0]
    assert len(example_label(ner)) == len(ner.tokens)
    with pytest.raises(ValueError):
        example_texts(ner)


def test_submit_is_refused(downloaded_config):
    with pytest.raises(ValueError, match="private_test"):
        load_role("RuMedNLI", "submit", downloaded_config)
