"""Text normalisation, the same in training and at inference: one casing, numbers spelled out, one apostrophe,
single spaces; plus the clean-up the release applies before synthesis (quotes dropped, in-word apostrophes kept,
exclamation marks read as statements, a final stop added)."""

import re

_INFLECT = None
_LATIN_EXTRA = str.maketrans({"ß": "ss", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ł": "l",
                              "Ł": "L", "đ": "d", "Đ": "D", "þ": "th", "Þ": "Th", "ı": "i"})


def fold_latin(t: str) -> str:
    """Latin letters with diacritics as plain ones (Göbekli -> Gobekli, café -> cafe, Straße -> Strasse): the
    pronunciation lookup sees only a-z, and an "ö" used to split a word in two. Cyrillic is left as it is."""
    import unicodedata

    out = []
    for ch in unicodedata.normalize("NFD", str(t).translate(_LATIN_EXTRA)):
        if unicodedata.combining(ch) and out and "a" <= out[-1].lower() <= "z":
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def norm_text(t: str) -> str:
    """Text normalisation (option --norm, the same at inference): one casing (lower: Raon texts are lower case,
    NaturalVoices cased), numbers spelled out, one apostrophe, single spaces; punctuation kept."""
    global _INFLECT
    t = fold_latin(t)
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
        t = _norm_dates(t)
        t = re.sub(n_re, num, t)
    return " ".join(t.lower().split())


_MONTHS = ("january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr"
           "|jun|jul|aug|sep|sept|oct|nov|dec")


def _w(n: int) -> str:
    return _INFLECT.number_to_words(n, andword="").replace("-", " ").replace(",", "")


def _year(y: int) -> str:
    if 2000 <= y <= 2009:
        return _w(y)
    hi, lo = divmod(y, 100)
    if lo == 0:
        return _w(hi) + " hundred"
    return _w(hi) + (" oh " if lo < 10 else " ") + _w(lo)


def _norm_dates(t: str) -> str:
    """Times, years and dates as people say them: "9:07" -> "nine oh seven", "1998" -> "nineteen ninety eight",
    "March 14" -> "march fourteenth" (before, "9:07" became "nine : seven")."""
    def clock(m):
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 24 or mi > 59:
            return m.group(0)
        return " " + _w(h) + (" o'clock" if mi == 0 else (" oh " + _w(mi) if mi < 10 else " " + _w(mi))) + " "

    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", clock, t)
    t = re.sub(r"\b(" + _MONTHS + r")\.?\s+(\d{1,2})\b(?!:)", lambda m: m.group(1) + " " + _INFLECT.number_to_words(
        _INFLECT.ordinal(int(m.group(2))), andword="").replace("-", " "), t, flags=re.I)
    return re.sub(r"(?<![\d,.$])\b(1[1-9]\d\d|20\d\d)\b(?!,\d|\.\d)", lambda m: " " + _year(int(m.group(1))) + " ", t)


def _norm_ord(t: str) -> str:
    """Ordinals (1st -> first) and decades (1990s -> nineteen nineties) before the general number rule."""
    if True:
        t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: " " + _INFLECT.number_to_words(_INFLECT.ordinal(
            int(m.group(1))), andword="").replace("-", " ").replace(",", "") + " ", t)
        t = re.sub(r"\b(\d{2})(\d{2})s\b", lambda m: " " + _INFLECT.number_to_words(m.group(1)) + " "
                   + _INFLECT.plural(_INFLECT.number_to_words(m.group(2)).replace("-", " ")) + " ", t)
    return t




def clean_text(text: str) -> str:
    """Only the words go to the model: quotes are dropped, "!" becomes ".", and a text without a final stop gets one
    (without it the speech trails off as if more follows). Apostrophes inside a word stay (didn't, it's), as in the
    training texts: without them "didnt" is a word the model never saw."""
    t = str(text).replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
    t = re.sub(r"(?<=[^\W\d_])'(?=[^\W\d_])", "\x00", t)
    t = re.sub("[\"'\u201a\u201b\u201c\u201d\u201e\u00ab\u00bb`]", "", t).replace("\x00", "'")
    t = re.sub(r"\s+", " ", t).strip().replace("!", ".")
    # ";" and ":" between words are read as sentence / clause breaks: training transcripts almost never have them and
    # one-take errors cluster after them ("about: sleep" came out "about banish sleep"); times like 9:07 stay
    t = re.sub(r"\s*;\s*(\w)", lambda m: ". " + m.group(1).upper(), t)
    t = re.sub(r"(?<!\d)\s*:\s*(?!\d)", ", ", t)
    if t and t[-1] not in ".?":
        t = t.rstrip(",;:-–— ") + "."
    return t
