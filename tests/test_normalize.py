from no2ta.normalize import normalize_arabic, normalize_franco, to_arabic_digits


def test_franco_keeps_case_digits_and_arabic():
    s = "Ana 3ayez a2ra el Kitab ده ٣ marrat"
    assert normalize_franco(s) == s


def test_removes_tatweel_invisible_and_control():
    assert normalize_arabic("كـــده‏​\x07") == "كده"
    assert normalize_franco("ezayak﻿ 3amel eh؜") == "ezayak 3amel eh"


def test_spaces():
    assert normalize_franco("  ana \tro7t   el  gam3a \n el doctor ") == (
        "ana ro7t el gam3a\nel doctor"
    )


def test_keeps_newlines_and_blank_lines():
    s = "line one\n\nline two\nline three"
    assert normalize_franco(s) == s
    assert normalize_franco("a\r\nb\rc") == "a\nb\nc"


def test_arabic_keeps_hamza_taa_marbuta_diacritics_punctuation():
    s = "أنا رايح المدرسة، جداً! إزيك؟ مستشفى"
    assert normalize_arabic(s) == s


def test_digits_kept_by_cleaning_and_converted_on_request():
    assert normalize_arabic("سنة ٢٠٢٦ و 2026") == "سنة ٢٠٢٦ و 2026"
    assert normalize_franco("sanet 2026") == "sanet 2026"
    assert to_arabic_digits("سنة 2026، ۲۰۲۶") == "سنة ٢٠٢٦، ٢٠٢٦"
    assert to_arabic_digits("3.5%") == "٣.٥%"  # only digits change (TA default)


def test_emojis_removed_on_both_sides():
    assert normalize_franco("🙂 Ahim sabab ✅") == "Ahim sabab"
    assert normalize_arabic("أهم سبب 😅👍🏽") == "أهم سبب"
    assert normalize_arabic("😊") == ""


def test_presentation_forms():
    assert normalize_arabic("ﻟﺎ") == "لا"  # initial lam + final alef
    assert normalize_arabic("ﻻ") == "لا"  # lam-alef ligature
    assert normalize_arabic("ﷺ") == "ﷺ"  # phrase ligature left alone


def test_idempotent():
    for s in ["  كـده‏  ٣ \n\n x ", "Ana\t3ayez  \r\n"]:
        once = normalize_arabic(s)
        assert normalize_arabic(once) == once
        assert normalize_franco(normalize_franco(s)) == normalize_franco(s)
