"""Which letters a message is written in, told from the letters alone (ADR-0507).

No model is asked and no language is guessed: English and Spanish look the same here, and that
is meant. It is enough to see that a person who wrote in one script now writes in another.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

#: Fewer words than this tell nothing: "ok thanks" is no change of language.
MIN_WORDS = 3
#: Scripts that put no space between words. Each letter counts as a word there.
_UNSPACED = frozenset({"CJK", "KANA", "HIRAGANA", "KATAKANA", "THAI", "LAO", "KHMER", "MYANMAR"})
#: A path, an address, a number or a name from code, which any language writes in Latin letters.
_CODE = re.compile(r"[/\\_@=<>`\d]|\w[.:]\w")
_NAMES = {"CJK": "Chinese characters", "KANA": "Japanese", "LATIN": "Latin letters"}


def letters_of(text: str) -> str | None:
    """The letters that *text* is in, as words for a sentence. None: too few words, or two scripts.

    "Translate this: ..." is written in one and holds the other, and which of them the person
    speaks cannot be told from the letters.
    """
    words: Counter[str] = Counter()
    before = ""
    for ch in re.sub(r"[!-~]+", lambda run: " " if _CODE.search(run[0]) else run[0], text):
        script = unicodedata.name(ch, "").partition(" ")[0] if ch.isalpha() else ""
        if script and (script != before or script in _UNSPACED):
            words[script] += 1
        before = script if script or ch != "'" else before
    kana = words.pop("HIRAGANA", 0) + words.pop("KATAKANA", 0)
    if kana:  # Japanese is written with Chinese characters too, Chinese never with kana
        words["KANA"] = kana + words.pop("CJK", 0)
    if not words:
        return None
    (script, count), *others = words.most_common()
    if count < MIN_WORDS or any(n >= (MIN_WORDS if s in _UNSPACED else 2) for s, n in others):
        return None
    return _NAMES.get(script, f"{script.capitalize()} letters")
