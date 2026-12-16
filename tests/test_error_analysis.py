from no2ta.error_analysis import categorise, category, char_edits, word_confusions
from no2ta.metrics import edit_distance


def test_categories():
    assert category("أ", "ا") == "alef/hamza"
    assert category("ا", "إ") == "alef/hamza"
    assert category("ئ", "ي") == "alef/hamza"
    assert category("ى", "ي") == "ya/alef maqsura"
    assert category("ة", "ه") == "ta marbuta"
    assert category(" ", None) == "space"          # a word joined
    assert category(None, " ") == "space"          # a word split
    assert category("\n", None) == "line break"
    assert category("٣", "٤") == "digits"
    assert category("؟", None) == "punctuation"
    assert category(None, "َ") == "diacritics"  # fatha
    assert category("ا", None) == "vowel letters"   # a plain long vowel, not hamza
    assert category("و", "ي") == "vowel letters"
    assert category("ب", "ت") == "other: wrong letter"
    assert category("ل", None) == "other: missing letter"
    assert category(None, "ن") == "other: extra letter"


def test_edits_match_cer_count():
    pairs = [("أنا مش فاهمة", "انا مش فاهمه"), ("عامل إيه؟", "عاملايه"), ("", "كلام"), ("نص", ""),
             ("سطر\nتاني", "سطر تاني"), ("كلام كتير جدا هنا مش موجود", "كلام")]
    for ref, pred in pairs:
        assert len(char_edits(ref, pred)) == edit_distance(ref, pred)
        assert len(categorise(ref, pred)) == edit_distance(ref, pred)


def test_chunks():
    ref = "أنا هنا" + " ودا سطر ناقص كله"
    cats = [c for c, _, _ in categorise(ref, "أنا هنا")]
    assert cats == ["missing text"] * 17
    cats = [c for c, _, _ in categorise("أنا", "أنا" + "ا" * 12)]
    assert cats == ["extra text"] * 12
    assert [c for c, _, _ in categorise("أنا", "أنا" + "ا" * 3)] == ["vowel letters"] * 3   # short run: by letter


def test_edit_pairs():
    assert char_edits("أنا", "انا") == [("أ", "ا")]
    assert char_edits("مش فاهم", "مشفاهم") == [(" ", None)]


def test_word_confusions():
    assert word_confusions("أنا مش فاهمة", "انا مش فاهمة") == [("أنا", "انا")]


def test_save_by_run_keeps_other_runs_and_replaces_reanalysed_ones(tmp_path):
    import pandas as pd
    from no2ta.error_analysis import save_by_run
    path = tmp_path / "results.csv"
    save_by_run(path, pd.DataFrame([{"run": "a", "cer_pct": 14.0804}, {"run": "b", "cer_pct": 6.1}]))
    save_by_run(path, pd.DataFrame([{"run": "b", "cer_pct": 5.5}, {"run": "c", "cer_pct": 4.3117}]))
    got = pd.read_csv(path, dtype=str)
    assert got["run"].tolist() == ["a", "b", "c"]
    assert got["cer_pct"].tolist() == ["14.0804", "5.5", "4.3117"]
