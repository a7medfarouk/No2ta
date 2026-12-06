import random

import pandas as pd
import pytest

from no2ta import metrics
from no2ta.metrics import _bitparallel_distance, cer, edit_distance, exact_match, score, score_files, wer


def slow_distance(a, b):
    """Textbook dynamic-programming Levenshtein, to check the fast versions."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def test_identical_text_scores_zero():
    refs = ["أنا روحت الجامعة.\nالدكتور كان غالب"]
    assert score(refs, refs)["cer"] == 0 and wer(refs, refs) == 0 and exact_match(refs, refs) == 1


def test_one_wrong_letter_in_ten_is_ten_percent():
    assert cer(["abcdefghij"], ["abcdefghiX"]) == pytest.approx(0.10)


def test_arabic_hamza_example():
    assert cer(["أنا روحت"], ["انا روحت"]) == pytest.approx(1 / 8)


def test_insertions_and_deletions_count():
    assert cer(["abc"], ["abcd"]) == pytest.approx(1 / 3)
    assert cer(["abcd"], ["abc"]) == pytest.approx(1 / 4)


def test_empty_prediction_is_one_hundred_percent():
    assert cer(["كلمة"], [""]) == 1.0


def test_spaces_and_new_lines_count():
    assert cer(["ab\ncd"], ["ab cd"]) == pytest.approx(1 / 5)


def test_corpus_level_weights_long_documents_more():
    refs = ["a" * 10, "b" * 90]
    preds = ["a" * 9 + "x", "b" * 89 + "x"]  # one error in each
    assert cer(refs, preds) == pytest.approx(2 / 100)  # not the per-document mean (0.10 + 0.011) / 2


def test_wer_counts_words():
    assert wer(["ana ro7t el gam3a"], ["ana ro7t gam3a"]) == pytest.approx(1 / 4)
    assert wer(["أنا روحت الجامعة"], ["انا روحت الجامعة"]) == pytest.approx(1 / 3)


def test_exact_match_share():
    assert exact_match(["a", "b"], ["a", "c"]) == 0.5


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        score(["a", "b"], ["a"])


def test_fast_distance_matches_textbook_version():
    rng = random.Random(0)
    alphabet = "ابتثجحخ ab3'7\n."
    for _ in range(300):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 90)))
        b = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 90)))
        expected = slow_distance(a, b)
        assert _bitparallel_distance(a, b) == expected
        assert edit_distance(a, b) == expected
        assert edit_distance(a.split(), b.split()) == slow_distance(a.split(), b.split())


@pytest.mark.skipif(metrics._rapidfuzz_lev is None, reason="rapidfuzz not installed")
def test_rapidfuzz_and_fallback_agree():
    rng = random.Random(1)
    for _ in range(200):
        a = "".join(rng.choice("ابت ab") for _ in range(rng.randint(0, 200)))
        b = "".join(rng.choice("ابت ab") for _ in range(rng.randint(0, 200)))
        assert metrics._rapidfuzz_lev.distance(a, b) == _bitparallel_distance(a, b)


def test_score_files_matches_by_id(tmp_path):
    ref = tmp_path / "ref.csv"
    pred = tmp_path / "pred.csv"
    pd.DataFrame({"ID": [1, 2], "Franco": ["x", "y"], "Egyptian": ["أنا", "روحت"]}).to_csv(ref, index=False)
    pd.DataFrame({"ID": [2, 1], "Egyptian": ["روحت", "انا"]}).to_csv(pred, index=False)  # other order
    result, _ = score_files(pred, ref)
    assert result["char_edits"] == 1 and result["ref_chars"] == 7
    pd.DataFrame({"ID": [1], "Egyptian": ["أنا"]}).to_csv(pred, index=False)
    with pytest.raises(ValueError):
        score_files(pred, ref)  # ID 2 missing
