"""Special cases, following the TA notes on the hidden test (6 December).

The hidden test has numbers in Arabic-Indic digits, no emojis, no Arabic
words in the Franco and no English words in the Arabic; otherwise it has
almost the same mix of cases as our data. The special-case EDA (5% sample)
measured each case; these rules follow from it.

For training pieces, apply_rules() either drops a piece or fixes it:

  drop (reason)            when                                   share
  arabic_in_franco         the Franco has Arabic letters             5.4%
  other_script             Hebrew, Hindi, Chinese, ... on a side     0.06%
  html                     HTML tags on a side                       0.03%
  english_franco           the Franco is plain English               0.09%
  number_as_words          a Franco number, no digits in the Arabic  <=0.4%
  vocalized                fully vocalized Arabic                    0.03%
  list_marker              a list marker on one side only            0.06%
  latin_not_in_franco      an English word in the Arabic that the
                           Franco doesn't have                       0.07%
  empty                    nothing left after the fixes

  fix                      what
  latin_removed            English words found on both sides are removed
                           from both                                 4.8%
  digits                   0-9 in the Arabic become ٠-٩              11.8%
  (emojis are already removed by normalize.py)

For the dev and test answer keys, make_test_like() applies the same
idea to whole documents, word by word, to look like the hidden test.

Punctuation (TA FAQ, Q5 and Q6): the hidden test's Arabic always writes
% , ; ? as ٪ ، ؛ ؟ (also the comma inside numbers: 1,250,000 -> ١،٢٥٠،٠٠٠;
a decimal point stays a dot; quotes stay as they are). Our training data
mixes both forms, so to_test_punctuation() is applied to the answer keys
(last step of make_test_like) and to every prediction (predict.py). The
training pieces keep the data's own mix; the model learns that, and the
rule converts its output.
"""

from __future__ import annotations

import re

from no2ta.normalize import EMOJI, to_arabic_digits

ARABIC_LETTER = re.compile(r"[ء-يٱ-ۓ]")
# A word in Arabic script, with its diacritics and tatweel.
ARABIC_RUN = re.compile(r"[ء-يٱ-ۓً-ْـ]+")
LATIN_LETTER = re.compile(r"[A-Za-z]")
# An English "word" in the Arabic: letters, digits and the symbols used in
# names, acronyms, e-mails and links (V2X, ISBN, firstname.lastname@x.org).
LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9'’&+._/@:=?#~%-]*[A-Za-z0-9]|[A-Za-z]")
OTHER_SCRIPT = re.compile(
    r"[Ͱ-ϿЀ-ӿ֐-׿ऀ-ॿ฀-๿"
    r"぀-ヿ一-鿿가-힯]")
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
DIACRITIC = re.compile(r"[ً-ْ]")
LIST_MARKER = re.compile(r"^\s*(?:\d+|[a-zA-Zء-ي])[.)]\s")
NUMBER = re.compile(r"(?<![A-Za-z0-9'’‘`])\d+(?:[.,]\d+)*(?![A-Za-z0-9'’‘`])")
ANY_DIGIT = re.compile(r"\d")  # any script's digits
# Words that only appear when the "Franco" is really English text.
ENGLISH_WORDS = {"the", "and", "of", "with", "that", "this", "from", "which", "were", "have",
                 "has", "for", "are", "was", "their", "there", "what", "when", "will", "would", "about"}
VOCALIZED_SHARE = 0.25
_EMPTY_BRACKETS = re.compile(r"\(\s*\)|\[\s*\]|\"\s*\"|«\s*»")
_SPACE_BEFORE_PUNCT = re.compile(r" +([.,:;!?؟،)\]])")
_SPACES = re.compile(r"[ \t]{2,}")
_CONTENT = re.compile(r"\w")


def _bounded(word: str) -> re.Pattern:
    """The word on its own, not inside a longer Latin word or number."""
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])", re.IGNORECASE)


def tidy(text: str) -> str:
    """Clean up after removing words: empty brackets, doubled or stray spaces.

    Works line by line, so line breaks (and blank lines) are kept.
    """
    lines = []
    for line in text.split("\n"):
        line = _EMPTY_BRACKETS.sub(" ", line)
        line = _SPACES.sub(" ", line)
        line = _SPACE_BEFORE_PUNCT.sub(r"\1", line)
        lines.append(line.strip())
    return "\n".join(lines).strip()


def drop_reason(franco: str, arabic: str) -> str | None:
    """Why a training piece should be dropped before any fix, or None."""
    if ARABIC_LETTER.search(franco):
        return "arabic_in_franco"
    if OTHER_SCRIPT.search(franco) or OTHER_SCRIPT.search(arabic):
        return "other_script"
    if HTML_TAG.search(franco) or HTML_TAG.search(arabic):
        return "html"
    if sum(w.lower().strip(".,:;()\"'") in ENGLISH_WORDS for w in franco.split()) >= 2:
        return "english_franco"
    if bool(LIST_MARKER.search(franco)) != bool(LIST_MARKER.search(arabic)):
        return "list_marker"
    if NUMBER.search(franco) and not ANY_DIGIT.search(arabic):
        return "number_as_words"
    letters = len(ARABIC_LETTER.findall(arabic))
    if letters and len(DIACRITIC.findall(arabic)) > VOCALIZED_SHARE * letters:
        return "vocalized"
    return None


def remove_shared_latin(franco: str, arabic: str) -> tuple[str, str] | None:
    """Remove the English words of the Arabic from both sides.

    Returns None if some English word of the Arabic is not in the Franco
    (then the two sides don't say the same thing, and the piece is dropped).
    """
    for word in sorted(set(LATIN_RUN.findall(arabic)), key=len, reverse=True):
        franco = _remove_from_franco(word, franco)
        if franco is None:
            return None
        arabic = arabic.replace(word, " ")
    return tidy(franco), tidy(arabic)


def _remove_from_franco(word: str, franco: str) -> str | None:
    """Remove an English word of the Arabic from the Franco (None if it isn't there).

    First as a whole word (any capitals); else, for words of 2+ characters,
    glued to a Franco prefix with the same capitals (elGSM -> el).
    """
    pattern = _bounded(word)
    if pattern.search(franco):
        return pattern.sub(" ", franco)
    if len(word) >= 2 and word in franco:
        return franco.replace(word, "")
    return None


def apply_rules(franco: str, arabic: str) -> tuple[str | None, str | None, str | None, tuple[str, ...]]:
    """Apply the special-case rules to one normalized training piece.

    Returns (franco, arabic, drop_reason, fixes): drop_reason is None when
    the piece is kept, and fixes names what was changed.
    """
    reason = drop_reason(franco, arabic)
    if reason:
        return None, None, reason, ()
    fixes = []
    if LATIN_LETTER.search(arabic):
        removed = remove_shared_latin(franco, arabic)
        if removed is None:
            return None, None, "latin_not_in_franco", ()
        franco, arabic = removed
        fixes.append("latin_removed")
    if not _CONTENT.search(franco) or not _CONTENT.search(arabic):
        return None, None, "empty", ()
    converted = to_arabic_digits(arabic)
    if converted != arabic:
        arabic = converted
        fixes.append("digits")
    return franco, arabic, None, tuple(fixes)


def mostly_arabic_franco(franco: str) -> bool:
    """True if at least half of the Franco's letters are Arabic."""
    arabic = len(ARABIC_LETTER.findall(franco))
    return arabic > 0 and arabic >= len(LATIN_LETTER.findall(franco))


_TEST_PUNCTUATION = str.maketrans({"%": "٪", ",": "،", ";": "؛", "?": "؟"})


def to_test_punctuation(arabic: str) -> str:
    """Write % , ; ? the way the hidden test's Arabic does: ٪ ، ؛ ؟ (TA FAQ Q5, Q6)."""
    return arabic.translate(_TEST_PUNCTUATION)


def make_test_like(franco: str, arabic: str) -> tuple[str, str]:
    """Make a raw (Franco, Arabic) document look like the hidden test, word by word.

    - emojis removed on both sides
    - Arabic words in the Franco removed, and the same words in the Arabic
    - English words in the Arabic removed, and the same words in the Franco
    - digits in the Arabic written as Arabic-Indic digits
    - % , ; ? in the Arabic written as ٪ ، ؛ ؟ (to_test_punctuation, the last step)
    Nothing else is cleaned: the Arabic stays as raw as the hidden answers.
    Documents whose Franco is mostly Arabic should be left out instead
    (see mostly_arabic_franco).
    """
    franco, arabic = EMOJI.sub("", franco), EMOJI.sub("", arabic)
    for word in sorted(set(ARABIC_RUN.findall(franco)), key=len, reverse=True):
        franco = franco.replace(word, " ")
        arabic = re.sub(r"(?<![ء-ي])" + re.escape(word) + r"(?![ء-ي])", " ", arabic)
    for word in sorted(set(LATIN_RUN.findall(arabic)), key=len, reverse=True):
        arabic = arabic.replace(word, " ")
        franco = _bounded(word).sub(" ", franco)
    return tidy(franco), to_test_punctuation(to_arabic_digits(tidy(arabic)))
