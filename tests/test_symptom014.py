from types import SimpleNamespace

import numpy as np

from rumed.cloze import encode, split_gap
from rumed.symptom_selection import groups, probabilities


def test_gap():
    assert split_gap("на  и кашель") == ("на", "и кашель")
    assert split_gap("боль , кашель") == ("боль", ", кашель")
    assert split_gap(", кашель") == ("", ", кашель")
    assert split_gap("жалобы на") == ("жалобы на", "")


def test_crop_around_mask():
    tok = SimpleNamespace(cls_token_id=1, sep_token_id=2, mask_token_id=4,
                          encode=lambda s, **kw: list(map(ord, s)))
    ids, pos = encode("123456789  абвгдеж", tok, 7)
    assert ids == [1, ord("8"), ord("9"), 4, ord(" "), ord("а"), 2]
    assert pos == 3


def test_probabilities():
    result = probabilities(np.array([[1000., 1001.], [-900., -899.]]))
    np.testing.assert_allclose(result.sum(axis=1), 1)
    np.testing.assert_allclose(result[0], result[1])


def test_unique_groups():
    ranked = [SimpleNamespace(run_id=i, model="rob", params={"recipe": "full"}) for i in range(3)]
    assert list(groups(ranked)) == [(0, 1), (0, 1, 2)]
