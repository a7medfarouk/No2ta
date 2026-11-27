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

What we change only in Arabic training targets (optional flag):
  - Arabic-Indic digits ٠-٩ -> 0-9 (Western digits are ~90% of digits in
    the targets, and the Franco input rarely says which one a writer used)

What we never change:
  - Franco letter case (no lowercasing)
  - digits in the Franco input (2, 3, 5, 7 are letters there)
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

_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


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
    text = _ODD_SPACES.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _LINE_EDGE_SPACES.sub("\n", text)
    return text.strip()


def normalize_franco(text: str) -> str:
    """Clean a Franco (Arabizi) text. Case and digits are kept as they are."""
    return _clean(text)


def normalize_arabic(text: str, unify_digits: bool = True) -> str:
    """Clean an Arabic-script text.

    unify_digits=True (the default, used for training targets) also turns
    ٠-٩ into 0-9. Pass False to keep the digits as written.
    """
    text = _clean(text)
    if unify_digits:
        text = text.translate(_INDIC_DIGITS)
    return text
