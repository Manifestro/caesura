"""Text normalisation, the same in training and at inference: one casing, numbers spelled out, one apostrophe,
single spaces; plus the clean-up the release applies before synthesis (quotes and apostrophes dropped,
exclamation marks read as statements, a final stop added)."""

import re

_INFLECT = None


def norm_text(t: str) -> str:
    """Text normalisation (option --norm, the same at inference): one casing (lower: Raon texts are lower case,
    NaturalVoices cased), numbers spelled out, one apostrophe, single spaces; punctuation kept."""
    global _INFLECT
    t = str(t).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    if re.search(r"\d", t):
        if _INFLECT is None:
            import inflect

            _INFLECT = inflect.engine()

        def num(m):
            x = m.group(0).replace(",", "")
            try:
                return " " + _INFLECT.number_to_words(x, andword="").replace("-", " ").replace(",", "") + " "
            except Exception:
                return " " + " ".join(x) + " "

        n_re = r"\d+(?:,\d{3})*(?:\.\d+)?"
        t = re.sub(r"\$(" + n_re + ")", lambda m: m.group(1) + " dollars", t)
        t = re.sub(r"%", " percent", t)
        try:
            t = _norm_ord(t)
        except Exception:
            pass
        t = re.sub(n_re, num, t)
    return " ".join(t.lower().split())


def _norm_ord(t: str) -> str:
    """Ordinals (1st -> first) and decades (1990s -> nineteen nineties) before the general number rule."""
    if True:
        t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: " " + _INFLECT.number_to_words(_INFLECT.ordinal(
            int(m.group(1))), andword="").replace("-", " ").replace(",", "") + " ", t)
        t = re.sub(r"\b(\d{2})(\d{2})s\b", lambda m: " " + _INFLECT.number_to_words(m.group(1)) + " "
                   + _INFLECT.plural(_INFLECT.number_to_words(m.group(2)).replace("-", " ")) + " ", t)
    return t




def clean_text(text: str) -> str:
    """Only the words go to the model: quotes and apostrophes are dropped, "!" becomes ".", and a text without a
    final stop gets one (without it the speech trails off as if more follows)."""
    t = re.sub("[\"'\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u00ab\u00bb`]", "", str(text))
    t = re.sub(r"\s+", " ", t).strip().replace("!", ".")
    if t and t[-1] not in ".?":
        t = t.rstrip(",;:-–— ") + "."
    return t
