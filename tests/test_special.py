from no2ta.special import apply_rules, drop_reason, mostly_arabic_franco, make_test_like, tidy, \
    to_test_punctuation


def test_drops():
    assert drop_reason("لو عايز تنضم لينا", "إذا كنت ترغب") == "arabic_in_franco"
    assert drop_reason("Tracking the gazelle and its habitat", "تتبع الغزلان") == "english_franco"
    assert drop_reason("Shoof el 5 elamat di", "شوف العلامات الخمسة دي") == "number_as_words"
    assert drop_reason("<b>el arsheef</b>", "<b>الأرشيف</b>") == "html"
    assert drop_reason("shalom שלום", "شالوم שלום") == "other_script"
    assert drop_reason("hana rabena", "هُنَا رَبّنَا") == "vocalized"
    assert drop_reason("7. il korenyeen", "- الكوريين") == "list_marker"
    assert drop_reason("ana ro7t el gam3a.", "أنا روحت الجامعة.") is None


def test_numbers_and_letter_digits_are_not_confused():
    assert drop_reason("fe sanet 2026", "في سنة 2026") is None       # number on both sides
    assert drop_reason("3ashan 7elw", "عشان حلو") is None            # 3 and 7 are letters
    assert drop_reason("5. el kalam", "5. الكلام") is None           # list marker on both sides


def test_english_words_removed_from_both_sides():
    f, a, reason, fixes = apply_rules("- el SSH m7tag tahakkok", "- ال SSH محتاج تحقق")
    assert reason is None and (f, a) == ("- el m7tag tahakkok", "- ال محتاج تحقق")
    assert fixes == ("latin_removed",)
    f, a, _, _ = apply_rules("mawared Boston Globe online:", "موارد بوسطن جلوب (Boston Globe) أونلاين:")
    assert (f, a) == ("mawared online:", "موارد بوسطن جلوب أونلاين:")


def test_english_word_missing_from_franco_drops():
    assert apply_rules("Halvorsen, w C.", "Halvorsen, and C.")[2] == "latin_not_in_franco"


def test_digits_become_arabic_after_english_removal():
    f, a, reason, fixes = apply_rules("fe 1848, kan fe V2X", "في 1848، كان في V2X")
    assert reason is None and a == "في ١٨٤٨، كان في" and f == "fe 1848, kan fe"
    assert fixes == ("latin_removed", "digits")


def test_nothing_left_is_dropped():
    assert apply_rules("ISBN", "ISBN")[2] == "empty"
    assert apply_rules("ISBN: 1848404751.", "ISBN: 1848404751.")[:3] == (": 1848404751.", ": ١٨٤٨٤٠٤٧٥١.", None)


def test_tidy_keeps_lines():
    assert tidy("a  ( )  b .\n\n c ") == "a b.\n\nc"


def test_make_test_like():
    f, a = make_test_like("ana fe بير we el DNA 3amel 2026 🙂\nsatr tany",
                              "أنا في بير والـ DNA عامل 2026 🙂\nسطر تاني")
    assert f == "ana fe we el 3amel 2026\nsatr tany"
    assert a == "أنا في والـ عامل ٢٠٢٦\nسطر تاني"
    assert mostly_arabic_franco("لو عايز تنضم لينا OK") and not mostly_arabic_franco("ana fe بير")


def test_english_glued_to_a_franco_prefix():
    f, a, reason, _ = apply_rules("yest5dem nezam elGSM elkhalyy", "يستخدم نظام GSM الخلوي")
    assert reason is None and (f, a) == ("yest5dem nezam el elkhalyy", "يستخدم نظام الخلوي")


def test_curly_apostrophe_is_part_of_a_word():
    assert drop_reason("bey2ool 3andak 3’oon gamela", "بيقول عندك عيون جميلة") is None


def test_test_punctuation():
    """TA FAQ Q5/Q6. Only the Arabic changes; the Franco keeps its own punctuation."""
    assert to_test_punctuation("٥٠% اه, طب; انت فين? ١,٢٥٠,٠٠٠ و ٣.٧٥ 'ok' \"x\"") == \
        "٥٠٪ اه، طب؛ انت فين؟ ١،٢٥٠،٠٠٠ و ٣.٧٥ 'ok' \"x\""
    f, a = make_test_like("50% ah, tab?", "٥٠% اه, طب?")
    assert f == "50% ah, tab?"
    assert a == "٥٠٪ اه، طب؟"
