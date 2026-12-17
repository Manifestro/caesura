"""Pronunciation for the stage-2 text input (recipe s2-v3): every GPT-2 BPE token of the text also carries the ARPAbet
phonemes (with stress) of the word it belongs to, so rare words and names ("Kazakhstan") are read from how they
sound, not guessed from BPE pieces. Symbols: ARPAbet with stress.

G2P: CMUdict (nltk) for known words, g2p_en's neural model (Apache-2.0) for the rest, numbers spelled
with inflect first. g2p_en.__call__ (POS tagging, nltk tokenizers) is not used.

The text rows the model sees: [n_tokens, 1 + P]: column 0 the BPE id, columns 1.. the word's phoneme symbols (0 = pad;
tokens outside a word, e.g. punctuation, have none). The same function (token_words) maps tokens to words in training
(Data) and at inference (text_rows), so both see the same input.
"""

import re
from functools import lru_cache

import numpy as np

VOWELS = ["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"]
CONS = ["B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T", "TH", "V",
        "W", "Y", "Z", "ZH"]
SYMBOLS = ["<pad>", "<unk>"] + [v + s for v in VOWELS for s in "012"] + CONS
SID = {s: i for i, s in enumerate(SYMBOLS)}
PAD, UNK = 0, 1
N_SYM = len(SYMBOLS)
P = 24  # phonemes kept per word
VERSION = "phon-1"  # bump when the pronunciation rules change (Data's cache key)
DIGITS = "zero one two three four five six seven eight nine".split()
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*")
# 0.4 weights (en + ru + kk): a Kazakh / Russian Cyrillic word gets its letters as symbols (both orthographies are close
# to phonemic), appended after ARPAbet so the English ids stay; Latin words keep the rule above.
CYR = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя" + "әғқңөұүһі"
SYMBOLS_MULTI = SYMBOLS + ["c_" + ch for ch in CYR]
N_SYM_MULTI = len(SYMBOLS_MULTI)
_CYR_ID = {ch: N_SYM + i for i, ch in enumerate(CYR)}
WORD_RE_MULTI = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*|[" + CYR + CYR.upper() + r"]+")

_g2p = None
_inflect = None
_cmu = None


def _model():
    global _g2p, _inflect, _cmu
    if _g2p is None:
        import nltk

        try:
            nltk.data.find("corpora/cmudict")
        except LookupError:
            nltk.download("cmudict", quiet=True)
        from nltk.corpus import cmudict

        _cmu = cmudict.dict()
        from g2p_en import G2p

        _g2p = G2p()
        import inflect

        _inflect = inflect.engine()
    return _g2p


def key(word: str) -> str:
    return word.lower().replace("’", "'")


@lru_cache(maxsize=1_000_000)
def pron(word_key: str) -> tuple:
    """A lower-case word (letters, digits, inner apostrophes) -> phoneme symbol ids (<= P, never empty)."""
    g = _model()
    if any(ch.isdigit() for ch in word_key):
        parts = re.findall(r"[a-z']+|\d+", word_key)
        out = []
        for x in parts:
            if x.isdigit():
                try:
                    spelled = _inflect.number_to_words(x) if len(x) <= 15 else " ".join(DIGITS[int(c)] for c in x)
                except Exception:
                    spelled = " ".join(DIGITS[int(c)] for c in x)
                for w in re.findall(r"[a-z']+", spelled.lower()):
                    out += list(pron(w))
            else:
                out += list(pron(x))
        return tuple(out[:P]) or (UNK,)
    w = word_key.strip("'")
    if not w:
        return (UNK,)
    try:
        ph = _cmu[w][0] if w in _cmu else g.predict(w)
    except Exception:
        return (UNK,)
    ids = [SID.get(p.strip(), UNK) for p in ph if p.strip()]
    return tuple(ids[:P]) or (UNK,)


def pron_word(word_key: str, multi: bool = False) -> tuple:
    """pron(), and with multi a Cyrillic word as its letters."""
    if multi and word_key and word_key[0] in _CYR_ID:
        return tuple(_CYR_ID.get(ch, UNK) for ch in word_key[:P]) or (UNK,)
    return pron(word_key)


def token_words(text: str, offsets, multi: bool = False) -> list:
    """Per token (char span (s, e) in text) the index of the word (WORD_RE match) it overlaps most, or -1."""
    spans = [(m.start(), m.end()) for m in (WORD_RE_MULTI if multi else WORD_RE).finditer(text)]
    out, j = [], 0
    for s, e in offsets:
        while j < len(spans) and spans[j][1] <= s:
            j += 1
        best, best_ov = -1, 0
        for jj in range(j, min(j + 3, len(spans))):
            ws, we = spans[jj]
            if ws >= e:
                break
            ov = min(e, we) - max(s, ws)
            if ov > best_ov:
                best, best_ov = jj, ov
        out.append(best)
    return out


def words_of(text: str, multi: bool = False) -> list:
    return [key(m.group(0)) for m in (WORD_RE_MULTI if multi else WORD_RE).finditer(text)]


def text_rows(tok, text: str, max_text: int, multi: bool = False) -> np.ndarray:
    """Inference: " " + text -> rows [n, 1 + P] exactly as Data builds them in training. multi: the 0.4 weights
    (Cyrillic words as letters)."""
    t = " " + text
    enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"][:max_text], enc["offset_mapping"][:max_text]
    ws = words_of(t, multi)
    rows = np.zeros((len(ids), 1 + P), np.int64)
    rows[:, 0] = ids
    for r, w in enumerate(token_words(t, offs, multi)):
        if w >= 0:
            ph = pron_word(ws[w], multi)
            rows[r, 1 : 1 + len(ph)] = ph
    return rows


def _pron_chunk(words: list) -> list:
    return [pron(w) for w in words]


def build_table(words: list, procs: int = 8):
    """Unique word keys -> (table uint8 [n + 1, P], row 0 = no word; index dict word -> row)."""
    import multiprocessing as mp
    import os

    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    _model()  # load (and download cmudict) once before forking
    n = len(words)
    step = max(1, (n + procs * 8 - 1) // (procs * 8))
    chunks = [words[i : i + step] for i in range(0, n, step)]
    with mp.get_context("fork").Pool(procs) as pool:
        res = pool.map(_pron_chunk, chunks)
    table = np.zeros((n + 1, P), np.uint8)
    r = 1
    for part in res:
        for ph in part:
            table[r, : len(ph)] = ph
            r += 1
    return table, {w: i + 1 for i, w in enumerate(words)}
