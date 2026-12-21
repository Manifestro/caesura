"""Text tokens of the 1.2 weights (English + Kazakh + Russian): GPT-2 BPE for everything that is not a Cyrillic word
(English words, digits, punctuation: exactly GPT-2's ids for English text), and a BPE trained on Kazakh + Russian words
for Cyrillic words, its ids appended after GPT-2's. A Cyrillic word right after one space carries that space as a
leading '▁' (as GPT-2's 'Ġ'). Three language ids follow: the language tag the model sees as the first text row.

The BPE itself (JSON) ships in the weights' config.json; __call__ has the interface of a Hugging Face fast tokenizer
as text_rows uses it (input_ids, offset_mapping), len() is the vocabulary size.
"""

import re

KK_EXTRA = "әғқңөұүһі"
CYR = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя" + KK_EXTRA
CYR_RE = re.compile(f"[{CYR}{CYR.upper()}]+")
GPT2 = 50257
LANGS = ("en", "ru", "kk")
SPACE = "▁"


class MultiTok:
    def __init__(self, gpt2, bpe_json: str):
        from tokenizers import Tokenizer

        self.g = gpt2
        self.c = Tokenizer.from_str(bpe_json)
        self.nc = self.c.get_vocab_size()
        self.lang0 = GPT2 + self.nc

    def __len__(self) -> int:
        return self.lang0 + len(LANGS)

    def lang_id(self, lang: str) -> int:
        return self.lang0 + LANGS.index(lang)

    def _gpt(self, s: str, base: int, ids: list, offs: list) -> None:
        if not s:
            return
        e = self.g(s, add_special_tokens=False, return_offsets_mapping=True)
        ids += e["input_ids"]
        offs += [(a + base, b + base) for a, b in e["offset_mapping"]]

    def encode(self, text: str):
        ids, offs, prev = [], [], 0
        for m in CYR_RE.finditer(text):
            s, e = m.start(), m.end()
            sp = s > prev and text[s - 1] == " "
            self._gpt(text[prev : s - 1 if sp else s], prev, ids, offs)
            w = (SPACE if sp else "") + m.group(0).lower()
            base = s - 1 if sp else s
            enc = self.c.encode(w)
            ids += [GPT2 + i for i in enc.ids]
            offs += [(base + a, base + b) for a, b in enc.offsets]
            prev = e
        self._gpt(text[prev:], prev, ids, offs)
        return ids, offs

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offs = self.encode(text)
        return {"input_ids": ids, "offset_mapping": offs} if return_offsets_mapping else {"input_ids": ids}
