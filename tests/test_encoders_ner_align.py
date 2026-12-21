"""Spec 012 (T019): NER label alignment, windows and decoding on fake word_ids. No torch."""

from rumed.ner import IGNORE, align_labels, decode_words, merge_windows, split_windows


def test_first_subtoken_gets_the_label():
    # [CLS] w0 w0 w1 w2 w2 w2 [SEP]
    word_ids = [None, 0, 0, 1, 2, 2, 2, None]
    assert align_labels(word_ids, [5, 0, 3]) == [IGNORE, 5, IGNORE, 0, 3, IGNORE, IGNORE, IGNORE]


def test_decode_takes_first_subtoken_and_keeps_word_count():
    word_ids = [None, 0, 0, 1, 2, 2, None]
    token_preds = [9, 4, 7, 1, 2, 8, 9]
    assert decode_words(word_ids, token_preds, 3) == [4, 1, 2]
    # a word without subtokens (dropped by the tokenizer) is reported as None
    assert decode_words([None, 0, 2, None], [0, 1, 2, 0], 3) == [1, None, 2]


def test_split_windows_cover_every_word_with_overlap():
    lens = [3] * 20  # 60 subtokens
    wins = split_windows(lens, max_tokens=32, stride_words=4)  # 30 subtokens = 10 words per window
    assert wins[0][0] == 0 and wins[-1][1] == 20
    covered = set()
    for start, end in wins:
        assert sum(lens[start:end]) <= 30
        covered.update(range(start, end))
    assert covered == set(range(20))
    assert all(wins[i + 1][0] <= wins[i][1] - 4 for i in range(len(wins) - 1))
    assert split_windows([2, 2], max_tokens=32, stride_words=4) == [(0, 2)]


def test_merge_prefers_window_where_word_is_far_from_edge():
    wins = [(0, 6), (4, 10)]
    preds = [[1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 2]]
    merged = merge_windows(10, wins, preds)
    assert merged[:4] == [1, 1, 1, 1] and merged[6:] == [2, 2, 2, 2]
    # word 4 is 1 from the end of window 0 and 0 from the start of window 1 → window 0
    assert merged[4] == 1
    # word 5 is 0 from the end of window 0 and 1 from the start of window 1 → window 1
    assert merged[5] == 2
