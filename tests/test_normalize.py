from no2ta.normalize import normalize_arabic, normalize_franco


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


def test_indic_digits_only_in_arabic_targets():
    assert normalize_arabic("سنة ٢٠٢٦") == "سنة 2026"
    assert normalize_arabic("سنة ٢٠٢٦", unify_digits=False) == "سنة ٢٠٢٦"
    assert normalize_franco("sanet ٢٠٢٦") == "sanet ٢٠٢٦"


def test_presentation_forms():
    assert normalize_arabic("ﻟﺎ") == "لا"  # initial lam + final alef
    assert normalize_arabic("ﻻ") == "لا"  # lam-alef ligature
    assert normalize_arabic("ﷺ") == "ﷺ"  # phrase ligature left alone


def test_idempotent():
    for s in ["  كـده‏  ٣ \n\n x ", "Ana\t3ayez  \r\n"]:
        once = normalize_arabic(s)
        assert normalize_arabic(once) == once
        assert normalize_franco(normalize_franco(s)) == normalize_franco(s)
