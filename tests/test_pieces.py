from no2ta.pieces import (MAX_LEN, cut_for_prediction, cut_training_pair, glue,
                          sentences, split_long)


def test_cut_example_from_the_plan():
    f = "Ya gama3a, el naharda el7ad. El gaw helw gedan!\nAna rayeh el shoghl delwa2ty."
    a = "يا جماعة، النهاردة الأحد. الجو حلو جدا!\nأنا رايح الشغل دلوقتي."
    pieces, info = cut_training_pair(f, a)
    assert info["status"] == "ok" and len(pieces) == 3
    assert pieces[0] == ("Ya gama3a, el naharda el7ad.", "يا جماعة، النهاردة الأحد.")
    assert pieces[2] == ("Ana rayeh el shoghl delwa2ty.", "أنا رايح الشغل دلوقتي.")


def test_line_mismatch_skips_document():
    assert cut_training_pair("a b c\nd e f", "ا ب ج")[1]["status"] == "line_mismatch"


def test_blank_lines_do_not_count_as_lines():
    pieces, info = cut_training_pair("ana gay\n\nenta rayeh", "أنا جاي\nإنت رايح")
    assert info["status"] == "ok" and len(pieces) == 2


def test_sentence_mismatch_keeps_whole_line():
    f = "Ya gama3a el naharda el7ad. El gaw helw gedan!"
    a = "يا جماعة النهاردة الأحد، الجو حلو جدا!"
    pieces, info = cut_training_pair(f, a)
    assert pieces == [(f, a)] and info["lines_whole"] == 1


def test_bad_ratio_and_too_long_are_dropped():
    pieces, info = cut_training_pair("ana ro7t el gam3a el naharda w el doctor kan ghaleb", "أنا")
    assert pieces == [] and info["bad_ratio"] == 1
    pieces, info = cut_training_pair("a" * (MAX_LEN + 1), "ا" * (MAX_LEN + 1))
    assert pieces == [] and info["too_long"] == 1


def test_sentences():
    assert sentences("Ana gay. Enta rayeh? Ah… tamam") == ["Ana gay.", "Enta rayeh?", "Ah…", "tamam"]
    assert sentences("el se3r 3.5 geneh") == ["el se3r 3.5 geneh"]


def test_split_long_respects_max_len_and_rebuilds_text():
    for s in [("kelma, " * 100).strip(), "x" * 1000, ("kalam " * 100).strip()]:
        parts = split_long(s, 100)
        assert all(len(p) <= 100 for p, _ in parts)
        assert "".join(p + sep for p, sep in parts) == s


def test_balanced_split_respects_max_len_rebuilds_text_and_is_even():
    for s in [("kelma, " * 100).strip(), "x" * 1000, ("kalam " * 100).strip(), ("kalam " * 21).strip()]:
        parts = split_long(s, 100, balanced=True)
        assert all(len(p) <= 100 for p, _ in parts)
        assert "".join(p + sep for p, sep in parts) == s
        assert len(parts) <= -(-len(s) // 100) + 1          # fewest parts, +1 when there is no slack
    parts = split_long(("kalam " * 21).strip(), 100, balanced=True)     # 125 letters -> ~62 + ~62, not 100 + 25
    assert min(len(p) for p, _ in parts) >= 50


def test_balanced_cut_prefers_a_comma_near_the_middle():
    s = "a" * 50 + ", " + "b" * 40 + " " + "c" * 30
    assert split_long(s, 100, balanced=True) == [("a" * 50 + ",", " "), ("b" * 40 + " " + "c" * 30, "")]


def test_short_sentences_are_cut_the_same_either_way():
    doc = "Ana gay. Enta rayeh?\nHena " + "kalam " * 30
    assert cut_for_prediction(doc) == cut_for_prediction(doc, balanced=True)


def test_prediction_cut_and_glue_rebuild_the_document():
    doc = "Ana gay. Enta rayeh?\n\nHena.\nTany satr"
    cut = cut_for_prediction(doc)
    assert [p for p, _ in cut] == ["Ana gay.", "Enta rayeh?", "Hena.", "Tany satr"]
    pieces, seps = zip(*cut)
    assert glue(list(pieces), list(seps)) == doc
    assert glue(list(pieces), list(seps), keep_blank_lines=False) == "Ana gay. Enta rayeh?\nHena.\nTany satr"
    assert cut_for_prediction("") == []
