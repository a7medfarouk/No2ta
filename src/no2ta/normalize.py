"""Light text cleaning ("normalization") for No2ta.

Rule of thumb: only remove or unify things the model could never predict
from the Franco input. Everything else is kept exactly, because CER compares
our output with the exact reference text.

What we change (both sides):
  - Windows/Mac line endings -> "\n"
  - invisible format characters (bidi marks, zero-width chars, BOM,
    emoji variation selectors) -> removed
  - control characters other than "\n" -> removed (tab becomes a space)
  - Arabic presentation forms (old "shaped" letters such as U+FEDF) -> the
    normal letter
  - tatweel (the stretching character in "كـــده") -> removed
  - unusual spaces -> normal space; runs of spaces -> one space;
    spaces at the start/end of a line or of the text -> removed

  - emojis -> removed (TA note: the hidden test has none)

Digits: the hidden test writes numbers in the Arabic with Arabic-Indic
digits (TA note, 6 December). to_arabic_digits() turns 0-9 into ٠-٩; the
special-case rules (special.py) call it on the Arabic side, after English
words are removed, so tokens such as "V2X" still match between both sides.

What we never change:
  - Franco letter case (no lowercasing)
  - digits in the Franco input (2, 3, 5, 7 are letters there; numbers stay 0-9)
  - hamza forms, ة, ى, diacritics (e.g. the tanween in "جداً"), punctuation
  - Arabic words that appear inside the Franco input
  - blank lines (deciding what a "line" is belongs to pieces.py)
"""

from __future__ import annotations

import re
import unicodedata

TATWEEL = "ـ"

# Invisible format characters: soft hyphen, zero-width space/joiners,
# left/right-to-left marks and embeddings, word joiner and invisible math
# operators, bidi isolates, Arabic letter mark, BOM, variation selectors.
_INVISIBLE = re.compile(
    "[­​-‏‪-‮⁠-⁤⁦-⁩"
    "؜﻿︀-️]"
)

# Control characters except "\n" and "\t" (tab is turned into a space below).
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")

# Tab and the unusual Unicode spaces (no-break, thin, narrow, ideographic...).
_ODD_SPACES = re.compile("[\t   -   　]")
_MULTI_SPACE = re.compile(" {2,}")
_LINE_EDGE_SPACES = re.compile(" *\n *")

# Emojis and pictographs (faces, hands, flags...), plus the older symbol
# blocks they also use (☀ ✓ ★ ⭐ ⌚). Joiners and variation selectors are
# already removed as invisible characters.
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2300-\u23FF]")

_TO_ARABIC_DIGITS = str.maketrans("0123456789۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩" * 2)


def _presentation_form_table() -> dict[int, str]:
    """Map Arabic presentation forms to normal letters.

    Only single letters and the lam-alef ligature (short results) are
    mapped; whole-phrase ligatures such as ﷺ are left alone.
    """
    table: dict[int, str] = {}
    for start, end in ((0xFB50, 0xFDCF), (0xFE70, 0xFEFC)):
        for cp in range(start, end + 1):
            ch = chr(cp)
            if unicodedata.category(ch) == "Cn":  # unassigned code point
                continue
            plain = unicodedata.normalize("NFKC", ch)
            if plain != ch and len(plain.strip()) <= 3:
                table[cp] = plain.strip()
    return table


_PRESENTATION_FORMS = _presentation_form_table()


def _clean(text: str) -> str:
    """Cleaning shared by the Franco and Arabic sides."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub("", text)
    text = text.translate(_PRESENTATION_FORMS)
    text = text.replace(TATWEEL, "")
    text = EMOJI.sub("", text)
    text = _ODD_SPACES.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _LINE_EDGE_SPACES.sub("\n", text)
    return text.strip()


def normalize_franco(text: str) -> str:
    """Clean a Franco (Arabizi) text. Case and digits are kept as they are."""
    return _clean(text)


def normalize_arabic(text: str) -> str:
    """Clean an Arabic-script text. Digits are left as written."""
    return _clean(text)


def to_arabic_digits(text: str) -> str:
    """Write every digit as an Arabic-Indic digit: 2026 -> ٢٠٢٦ (also ۲۰۲۶ -> ٢٠٢٦)."""
    return text.translate(_TO_ARABIC_DIGITS)
