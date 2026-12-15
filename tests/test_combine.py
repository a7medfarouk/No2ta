from no2ta.combine import combine_doc, consensus, sentences


def test_sentences_glue_back_exactly():
    text = "انا كويس. انت عامل ايه؟ تمام!\nسطر تاني… آخر ٣.٥"
    parts = sentences(text)
    assert "".join(parts) == text
    assert len(parts) == 5          # the decimal point "٣.٥" is not a sentence end


def test_tie_keeps_first():
    assert consensus(["ا", "ب", "ج"]) == 0


def test_majority_per_sentence():
    a = "صح. غلط."
    b = "غلط. صح."
    c = "صح. صح."
    assert combine_doc([a, b, c]) == ("صح. صح.", True)


def test_loop_is_never_chosen():
    good = "انت عامل ايه"
    loop = "انت عامل " * 20
    text, _ = combine_doc([loop, good, good + "ا"])
    assert text in (good, good + "ا")


def test_different_sentence_counts_choose_whole_document():
    a, b, c = "واحد. اتنين", "واحد اتنين", "واحد اتنين"
    assert combine_doc([a, b, c]) == ("واحد اتنين", False)
