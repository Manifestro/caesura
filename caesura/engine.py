"""Caesura inference: text -> speech in a voice, with a manner level (0 calm, 1 lively, 2 very lively).
Kazakh, Russian and English (Kazakh with Russian words too); the language is detected from the text or given.

    from caesura import Caesura

    tts = Caesura.from_pretrained()  # weights from Hugging Face; the voice follows the text's language
    audio = tts.say("Сәлеметсіз бе! Бір минут, қазір бәрін тексеріп беремін.", voice="aruzhan", level=1)
    tts.save(audio, "out.wav")

A voice is a built-in name (caesura.voices()) or a 3-10 s clip of any speaker (WAV of any rate; with PyAV also MP3,
OGG / Opus, M4A): the model's voice prompt, so the voice is cloned with no training and no extra time.

    audio = tts.say("Здравствуйте! Чем могу помочь?", voice="my_voice.ogg")
"""

import json
import re
import warnings
import wave
from pathlib import Path

import numpy as np
import torch

from .pt_model import BOS, GAP, Cfg
from .s2_model import S2, T_PRM, T_TGT, T_TXT
from .text import EMOTIONS, LANGS, clean_text, detect_lang, norm_cyr, norm_text, spell_numbers
from .voices import DEFAULTS, REPO, REVISION, VOICES

K = 8  # Mimi codebooks used
FPS = 12.5  # Mimi frames per second
SR = 24000
LEN = 576  # the trained sequence length (prefix + speech)
MIMI = "kyutai/mimi"
MIMI_REV = "89091b3e466eb6a9d11e537bf26b144f194978f7"
TOKENIZER = "openai-community/gpt2"
PAUSE_RUN = 7  # at most 7 silent frames (0.56 s) in a row; the weights' config.json may set its own (1.2: 10, 0.8 s)
SILENCE = Path(__file__).resolve().parent / "silence_codes.json"


def _pcm_wav(path):
    """A PCM WAV -> (float samples [T, C], rate), or None when it is not one the wave module reads."""
    try:
        with wave.open(str(path), "rb") as f:
            sw, ch, sr = f.getsampwidth(), f.getnchannels(), f.getframerate()
            raw = f.readframes(f.getnframes())
    except (wave.Error, EOFError):
        return None
    if sw == 1:
        y = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif sw == 2:
        y = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        y = ((b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8 >> 8).astype(np.float32) / 8388608
    elif sw == 4:
        y = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    else:
        return None
    return y.reshape(-1, ch), sr


def _resample(y: np.ndarray, sr: int) -> np.ndarray:
    """Mono float at sr -> mono float at 24 kHz (PyAV's resampler)."""
    if sr == SR:
        return y
    try:
        import av
    except ImportError as e:
        raise ValueError(f"a {sr} Hz clip needs resampling to 24 kHz: pip install av") from e
    fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(y, np.float32)[None], format="flt", layout="mono")
    fr.sample_rate = sr
    rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
    out = [o.to_ndarray().reshape(-1) for o in rs.resample(fr)] + [o.to_ndarray().reshape(-1) for o in rs.resample(None)]
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def read_audio(path) -> np.ndarray:
    """Any audio file -> 24 kHz mono float: WAV of any rate, width and channel count; with PyAV also MP3, OGG / Opus
    (messenger voice notes), M4A, FLAC, WebM."""
    got = _pcm_wav(path)
    if got is not None:
        y, sr = got
        return _resample(y.mean(1), sr)
    try:
        import av
    except ImportError as e:
        raise ValueError(f"{path}: not a PCM WAV; other formats need PyAV: pip install av") from e
    parts = []
    with av.open(str(path)) as ic:
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for f in ic.decode(audio=0):
            parts += [o.to_ndarray().reshape(-1) for o in rs.resample(f)]
        parts += [o.to_ndarray().reshape(-1) for o in rs.resample(None)]
    if not parts:
        raise ValueError(f"{path}: no audio in the file")
    return np.concatenate(parts).astype(np.float32)


read_wav = read_audio  # the 0.1-0.3 name


def trim_silence(y: np.ndarray, floor_db: float = -40.0, pad: float = 0.1) -> np.ndarray:
    """Cut the silence before the first and after the last 20 ms frame within floor_db of the loudest one."""
    n = int(0.02 * SR)
    if len(y) < 2 * n:
        return y
    m = len(y) // n
    rms = np.sqrt((y[: m * n].reshape(m, n) ** 2).mean(1) + 1e-12)
    on = np.flatnonzero(rms > rms.max() * 10 ** (floor_db / 20))
    if not len(on):
        return y
    a, b = max(0, on[0] * n - int(pad * SR)), min(len(y), (on[-1] + 1) * n + int(pad * SR))
    return y[a:b]


def chunks(text: str, max_words: int) -> list:
    """Sentences grouped to <= max_words words; a longer sentence is split at commas, then by words."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    parts = []
    for s in sents:
        if len(s.split()) <= max_words:
            parts.append(s)
            continue
        cur = []
        for piece in re.split(r"(?<=,)\s+", s):
            w = piece.split()
            if cur and len(cur) + len(w) > max_words:  # flush first: a long piece must not jump ahead of it
                parts.append(" ".join(cur))
                cur = []
            while len(w) > max_words:
                parts.append(" ".join(w[:max_words]))
                w = w[max_words:]
            if cur and len(" ".join(cur + w).split()) > max_words:
                parts.append(" ".join(cur))
                cur = []
            cur += w
        if cur:
            parts.append(" ".join(cur))
    out, cur = [], ""
    for s in parts:
        if cur and len((cur + " " + s).split()) > max_words:
            out.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        out.append(cur)
    return out


def piece(x: np.ndarray) -> np.ndarray:
    """Raw codes [n, K] -> delayed rows [n + 1, K]: book 0 as is, books 1.. one frame late, END (GAP) in book 0."""
    n = len(x)
    d = np.empty((n + 1, K), np.int64)
    d[:n, 0] = x[:, 0]
    d[n, 0] = GAP
    d[0, 1:] = BOS
    d[1:, 1:] = x[:, 1:]
    return d


def build_prefix(prm: np.ndarray, tokens: np.ndarray, level: int | None = None):
    """[SEP prm][voice prompt] [SEP txt][text] [SEP tgt]; the manner level rides on the SEP tgt (sep = 2 + level).
    tokens: rows [n, 1 + P] (BPE id + the word's phonemes)."""
    w = tokens.shape[1]

    def off(n):  # text input of n non-text positions
        z = np.zeros((n, w), np.int64)
        z[:, 0] = -1
        return z

    inp, txt, typ, sep = [], [], [], []

    def put_sep(t):
        inp.append(np.full((1, K), BOS, np.int64))
        txt.append(off(1))
        typ.append(np.full(1, t, np.int64))
        sep.append(np.ones(1, bool))

    put_sep(T_PRM)
    d = piece(prm)
    inp.append(d)
    txt.append(off(len(d)))
    typ.append(np.full(len(d), T_PRM, np.int64))
    sep.append(np.zeros(len(d), bool))
    put_sep(T_TXT)
    inp.append(np.full((len(tokens), K), BOS, np.int64))
    txt.append(tokens.astype(np.int64))
    typ.append(np.full(len(tokens), T_TXT, np.int64))
    sep.append(np.zeros(len(tokens), bool))
    put_sep(T_TGT)
    out = [np.concatenate(x) for x in (inp, txt, typ, sep)]
    if level is not None:
        out[3] = out[3].astype(np.int64)
        out[3][-1] = 2 + int(level)
    return out


def _fetch(source: str, name: str, revision: str | None = None) -> str:
    """A file of the weights repo: from a local folder, else downloaded from Hugging Face (cached)."""
    local = Path(source) / name
    if local.is_file():
        return str(local)
    if Path(source).is_dir():
        raise FileNotFoundError(local)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(source, name, revision=revision)


class Caesura:
    def __init__(self, model: S2, vocab: int, phon: int, norm: bool, levels: int, device: torch.device,
                 text_guide: float = 1.0, bpe: str | None = None, norm_dates: bool = True, pause_run: int = PAUSE_RUN):
        """bpe: the Kazakh / Russian BPE of the 1.2 weights (None: English-only weights, GPT-2 tokens)."""
        from transformers import AutoTokenizer, MimiModel

        self.model, self.phon, self.norm, self.levels, self.dev = model, phon, norm, levels, device
        self.text_guide = float(text_guide)  # default text guidance (from config.json; the 0.3 / 1.2 weights: 1.5)
        self.norm_dates = bool(norm_dates)
        self.tok = AutoTokenizer.from_pretrained(TOKENIZER)
        self.multi = bpe is not None  # en + ru + kk, a language tag as the first text row
        if self.multi:
            from .mtok import MultiTok

            self.tok = MultiTok(self.tok, bpe)
        if len(self.tok) != vocab:
            raise ValueError(f"tokenizer {len(self.tok)} != checkpoint vocab {vocab}")
        self.mimi = MimiModel.from_pretrained(MIMI, revision=MIMI_REV, num_quantizers=K).to(device).eval()
        self.sil = (torch.as_tensor(json.loads(SILENCE.read_text())["codes"]), int(pause_run))
        self.voice = None
        self.source, self.revision = None, None  # where built-in voices are read from (a repo id or a folder)
        self._voices = {}

    @classmethod
    def from_pretrained(cls, repo: str = REPO, voice=None, device: str | None = None,
                        revision: str | None = None) -> "Caesura":
        """Weights (model.safetensors + config.json) and built-in voices from a Hugging Face repo or a local folder.
        voice: a built-in name, an audio file of any speaker, samples, or None: the default voice of each text's
        language (caesura.DEFAULTS). revision: for the default repo, the tag this package was released with."""
        from safetensors.torch import load_model

        if revision is None and repo == REPO:
            revision = REVISION
        cfg = json.loads(Path(_fetch(repo, "config.json", revision)).read_text())
        mt = cfg.get("mtok")
        model = S2(Cfg(**cfg["arch"]), cfg["vocab"], cfg["phon"], cfg["levels"], multi=mt is not None)
        load_model(model, _fetch(repo, "model.safetensors", revision))
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self = cls(model.to(dev).eval(), cfg["vocab"], cfg["phon"], bool(cfg["norm"]), cfg["levels"], dev,
                   float(cfg.get("text_guide", 1.0)), None if mt is None else mt["bpe"],
                   bool(cfg.get("norm_dates", True)), int(cfg.get("pause_run", PAUSE_RUN)))
        self.source, self.revision = repo, revision
        if voice is not None:
            self.set_voice(voice)
        return self

    @classmethod
    def from_checkpoint(cls, path, voice=None, device: str | None = None, text_guide: float = 1.0,
                        pause_run: int = PAUSE_RUN) -> "Caesura":
        """A training checkpoint (.pt, as in caesura-tts 0.1); built-in voice names are read from the default repo.
        text_guide: the default text guidance (2 for checkpoints trained with text dropout, 1 = off otherwise).
        A multilingual checkpoint (en + ru + kk) was trained with dates spelled as plain numbers."""
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(path, map_location="cpu", weights_only=False)
        phon, levels = int(ck.get("phon", 0)), int(ck.get("levels", 0))
        mt = ck.get("mtok")
        model = S2(Cfg(**ck["cfg"]), ck["vocab"], phon, levels, multi=bool(mt))
        model.load_state_dict(ck["model"])
        self = cls(model.to(dev).eval(), ck["vocab"], phon, bool(ck.get("norm", 0)), levels, dev, text_guide,
                   json.loads(mt)["bpe"] if mt else None, not mt, pause_run)
        self.source, self.revision = REPO, REVISION
        if voice is not None:
            self.set_voice(voice)
        return self

    def prompt(self, voice, max_sec: float = 10.0) -> np.ndarray:
        """A voice -> its prompt codes [n, K]: a built-in name, an audio file (read_audio), 24 kHz mono float samples,
        or (rate, samples) as Gradio gives them. Silence at the edges is cut; the last max_sec seconds are used."""
        if isinstance(voice, str) and voice in VOICES:
            if voice not in self._voices:
                codes = np.load(_fetch(self.source or REPO, f"voices/{voice}.npy", self.revision))
                self._voices[voice] = np.asarray(codes, np.int64)
            return self._voices[voice]
        sr = SR
        if isinstance(voice, (str, Path)):
            if not Path(voice).is_file():
                raise ValueError(f"voice {voice!r}: not a built-in voice ({', '.join(VOICES)}) and not a file")
            voice = read_audio(voice)
        elif isinstance(voice, tuple) and len(voice) == 2 and np.isscalar(voice[0]):
            sr, voice = int(voice[0]), voice[1]
        y = np.asarray(voice)
        if np.issubdtype(y.dtype, np.integer):
            y = y.astype(np.float32) / float(np.iinfo(y.dtype).max + 1)
        y = y.astype(np.float32)
        if y.ndim == 2:  # [T, C] (or [C, T] with few channels first)
            y = y.mean(0) if y.shape[0] < y.shape[1] and y.shape[0] <= 8 else y.mean(1)
        y = trim_silence(_resample(y, sr))
        if len(y) < 2 * SR:
            warnings.warn(f"the voice clip has {len(y) / SR:.1f} s of sound; 3-10 s of clear speech clones best")
        return self.encode(y[-int(max_sec * SR):])

    def set_voice(self, voice, max_sec: float = 10.0) -> None:
        """The default voice for say(): a built-in name, an audio file of any speaker, or samples (see prompt)."""
        self.voice = self.prompt(voice, max_sec)

    def speech_sec(self, text: str) -> float:
        """Seconds a piece needs: 175 spoken words/min or 11 letters/s, whichever is longer ("18,450" is one written
        word and five spoken ones), on the normalised text."""
        if self.norm:
            text = norm_text(text, self.norm_dates)
        letters = re.sub(r"[\W\d_]", "", text) if self.multi else re.sub(r"[^A-Za-z]", "", text)
        return max(len(text.split()) * 60 / 175, len(letters) / 11.0)

    def text_input(self, text: str, lang: str = "en", emotion: str | None = None) -> np.ndarray:
        """Text -> the model's text rows: normalised as in training, numbers in a Kazakh / Russian text as words; with
        the 1.2+ weights the first row is the language tag. emotion: its mark goes before the normalised text, as the
        1.3 weights were trained."""
        from .phon import text_rows

        if lang != "en":
            text = spell_numbers(text, lang)
        if self.norm:
            text = norm_text(text, self.norm_dates) if lang == "en" else norm_cyr(text)
        if emotion is not None:
            text = f"{EMOTIONS[emotion]} {text}"
        if not self.multi:
            return text_rows(self.tok, text, 96)
        rows = text_rows(self.tok, text, 95, multi=True)
        tag = np.zeros((1, rows.shape[1]), np.int64)
        tag[0, 0] = self.tok.lang_id(lang)
        return np.concatenate([tag, rows])

    def lang_of(self, text: str, lang: str | None = None) -> str:
        """The language a text is spoken in: lang if given, else detected (Kazakh letters -> kk, other Cyrillic -> ru,
        else en; mixed Kazakh with Russian words is kk). English-only weights speak only en."""
        if not self.multi:
            if lang not in (None, "en"):
                raise ValueError("these weights speak only English (lang='en')")
            return "en"
        lang = lang or detect_lang(text)
        if lang not in LANGS:
            raise ValueError(f"lang: one of {', '.join(LANGS)}")
        return lang

    @torch.no_grad()
    def encode(self, y: np.ndarray) -> np.ndarray:
        """24 kHz mono float -> raw Mimi codes [n, K], peak-normalised to -1 dBFS."""
        y = np.asarray(y, np.float32)
        y = y - y.mean()
        pk = float(np.abs(y).max()) if len(y) else 0.0
        if pk < 1e-3:
            raise ValueError("the voice clip is silent")
        x = torch.as_tensor(y / pk * 0.89, device=self.dev)[None, None]
        return self.mimi.encode(x, num_quantizers=K).audio_codes[0].T.long().cpu().numpy()

    @torch.no_grad()
    def decode(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0, np.float32)
        c = torch.as_tensor(np.asarray(x, np.int64), device=self.dev).clamp(0, 2047).T[None]
        return self.mimi.decode(c).audio_values[0, 0].float().cpu().numpy()

    @torch.no_grad()
    def say(self, text: str, level: int | None = 1, strength: float = 3.0, temperature: float = 0.8,
            topk: int = 250, seed: int | None = None, voice=None, text_strength: float | None = None,
            detail_temperature: float | None = 0.5, detail_topk: int | None = 50, end_hold: int = 3,
            lang: str | None = None, emotion: str | None = None) -> np.ndarray:
        """Text -> 24 kHz mono float audio. voice: a built-in name, an audio file of any speaker or samples (None:
        the voice set with set_voice / from_pretrained, else the default voice of the text's language).
        lang: en, ru or kk (None: from the text; Kazakh with Russian words is kk).
        emotion: happy, sad, angry, surprised or fearful pushes the delivery toward that emotion (1.3 weights;
        strongest in Kazakh, then Russian). None (the default): the model picks the emotion from the words itself.
        level: 0 calm, 1 lively, 2 very lively, None unconditioned.
        strength: guidance on the level (1 off; higher steers harder; runs in the same batch).
        text_strength: guidance on the text (fewer dropped or misread words; 1 off; None: the weights' default, 1.5
        in the 0.3 weights). Runs as a second stream in the same batch: little extra time.
        detail_temperature / detail_topk: sampling of the acoustic detail (Mimi books 1..7) apart from the content;
        a cooler draw avoids sudden high, metallic syllables (None: temperature / topk).
        end_hold: refuse the end of speech this many times before stopping, so the last word is finished (0: off).
        Long texts are spoken in pieces of <= 25 words at sentence boundaries, each continuing the previous one's
        audio, so intonation runs on across the boundary."""
        segs = self._segments(text, level, strength, temperature, topk, seed, voice, text_strength,
                              detail_temperature, detail_topk, end_hold, lang=lang, emotion=emotion)
        out = []
        for k, sg in enumerate(segs):
            if k:
                out.append(np.zeros(int(0.25 * SR), np.float32))
            out.append(self.decode(sg))
        return np.concatenate(out)

    def stream(self, text: str, level: int | None = 1, strength: float = 3.0, temperature: float = 0.8,
               topk: int = 250, seed: int | None = None, voice=None, text_strength: float | None = None,
               detail_temperature: float | None = 0.5, detail_topk: int | None = 50, end_hold: int = 3,
               chunk_frames: int = 6, first_frames: int = 6, context_frames: int = 250, lang: str | None = None,
               emotion: str | None = None):
        """say() as it is generated: yields 24 kHz mono float chunks of chunk_frames frames (480 ms), the first after
        first_frames frames (enough to play on without a gap where generation runs faster than real time). The same
        draws as say() with the same seed; each chunk is decoded with context_frames frames of the audio before it
        (250: Mimi's attention window), so the joined chunks match say()'s audio (CS-72: SNR 46-68 dB). Generation runs
        in a worker thread; leaving the loop early stops it at the next frame."""
        import queue
        import threading

        q: queue.Queue = queue.Queue()
        stop = threading.Event()

        class _Stop(Exception):
            pass

        def on_row(row):
            if stop.is_set():
                raise _Stop
            q.put(("row", row.cpu().numpy()))

        def work():
            try:
                with torch.no_grad():  # grad mode is per thread
                    self._segments(text, level, strength, temperature, topk, seed, voice, text_strength,
                                   detail_temperature, detail_topk, end_hold,
                                   on_piece=lambda cont: q.put(("piece", cont)), on_row=on_row, lang=lang,
                                   emotion=emotion)
                q.put(("end",))
            except _Stop:
                pass
            except BaseException as e:  # noqa: BLE001 - handed to the consumer
                q.put(("err", e))

        th = threading.Thread(target=work, daemon=True)
        seg: list = []  # raw frames [K] of the current segment
        done = 0  # frames of seg already sent
        b0 = None  # book 0 of the row before: its frame is complete once the next row brings books 1..
        first = True
        nseg = 0

        def audio(upto):  # seg frames [done, upto) as audio, decoded with context before them
            nonlocal done
            a = max(0, done - context_frames)
            y = self.decode(np.stack(seg[a:upto]))
            spf = len(y) // (upto - a)
            y = y[(done - a) * spf:]
            done = upto
            return y

        th.start()
        try:
            while True:
                ev = q.get()
                if ev[0] == "err":
                    raise ev[1]
                if ev[0] == "end":
                    if len(seg) > done:
                        yield audio(len(seg))
                    return
                if ev[0] == "piece":
                    if ev[1]:  # a continuation: the segment's last frame (held back) gets its books 1.. again
                        b0 = int(seg.pop()[0])
                    else:  # a fresh piece: a new segment, 0.25 s after the one before (as say(), empty ones too)
                        if len(seg) > done:
                            yield audio(len(seg))
                        if nseg:
                            yield np.zeros(int(0.25 * SR), np.float32)
                        seg, done, b0, nseg = [], 0, None, nseg + 1
                    continue
                row = ev[1]
                if b0 is not None:
                    fr = row.copy()
                    fr[0] = min(b0, GAP - 1)
                    seg.append(fr)
                b0 = None if int(row[0]) == GAP else int(row[0])
                if len(seg) - 1 - done >= (first_frames if first else chunk_frames):  # the last frame is held
                    first = False
                    yield audio(len(seg) - 1)
        finally:
            stop.set()
            th.join()  # the worker ends at its next frame: nothing runs on after the caller moves on

    def _segments(self, text, level, strength, temperature, topk, seed, voice, text_strength, detail_temperature,
                  detail_topk, end_hold, on_piece=None, on_row=None, lang=None, emotion=None) -> list:
        """say()'s generation: raw codes [f, K] per segment (a fresh piece starts a segment, a continuation extends
        the last one). on_piece(continuation: bool) before each piece, on_row(row [K]) after each drawn row."""
        lang = self.lang_of(text, lang)  # one language for the whole text
        prm = self.voice if voice is None else self.prompt(voice)
        if prm is None:
            if lang not in DEFAULTS or DEFAULTS[lang] not in VOICES:
                raise ValueError(f"no voice: pass voice= (one of {', '.join(VOICES)}, or a WAV path)")
            prm = self.prompt(DEFAULTS[lang])
        if not self.levels:  # a checkpoint without manner levels: the level is ignored
            level = None
        if level is not None and not 0 <= level < self.levels:
            raise ValueError(f"level: 0..{self.levels - 1}")
        if emotion is not None and emotion not in EMOTIONS:
            raise ValueError(f"emotion: one of {', '.join(EMOTIONS)} or None")
        text = clean_text(text)
        g = float(strength) if level is not None else 1.0
        tg = self.text_guide if text_strength is None else float(text_strength)
        base = len(build_prefix(prm, self.text_input("a", lang, emotion))[0]) - 1
        max_words = int(min(25, max(12, (LEN - 1 - base) / (1.4 + 6.9))))
        parts = chunks(text, max_words)
        if not parts:
            raise ValueError("empty text")
        if seed is not None:
            torch.manual_seed(seed)
        segs, prev_part, prev_codes = [], None, None
        for part in parts:
            sec = self.speech_sec(part)
            est = int(sec * FPS * 1.6) + 25
            need = int(sec * FPS * 1.3) + 15
            plan = None
            if (prev_codes is not None
                    and len(self.text_input(prev_part, lang, emotion)) + len(self.text_input(part, lang)) <= 94):
                pi = build_prefix(prm, self.text_input(prev_part + " " + part, lang, emotion), level)
                room = LEN - len(pi[0]) - len(prev_codes) - 1
                if room >= need:
                    plan = (pi, min(est, room), prev_codes)
            if plan is None:
                pi = build_prefix(prm, self.text_input(part, lang, emotion), level)
                mf = min(est, LEN - len(pi[0]) - 1)
                if mf < 12:
                    raise ValueError("the voice clip is too long for the model's window: use a shorter clip")
                plan = (pi, mf, None)
            pi, mf, tgt = plan
            if on_piece is not None:
                on_piece(tgt is not None)
            alt = None
            if tg != 1.0:  # the same prefix without the text rows (SEP txt kept): what text dropout trained
                alt = [torch.from_numpy(z[None]).to(self.dev) for z in build_prefix(prm, pi[1][:0], level)]
            gs = self.model.generate_n(*[torch.from_numpy(z[None]).to(self.dev) for z in pi], max_frames=mf,
                                       temp=temperature, topk=topk, n=1, sil=self.sil, lvl_guide=g,
                                       alt=alt, alt_guide=tg, depth_temp=detail_temperature,
                                       depth_topk=detail_topk, end_hold=int(end_hold),
                                       on_row=None if on_row is None else (lambda r_: on_row(r_[0])),
                                       tgt=None if tgt is None else torch.from_numpy(tgt).to(self.dev))
            g0 = gs[0].cpu().numpy()
            if tgt is None:
                new = g0
                segs.append(g0)
            else:  # g0 = previous frames (the last one's books 1.. drawn again) + new frames
                m = len(tgt)
                new = g0[m:]
                segs[-1] = np.concatenate([segs[-1][: len(segs[-1]) - 1], g0[m - 1:]])
            prev_part, prev_codes = part, (new if len(new) and len(new) < mf else None)
        return segs

    @staticmethod
    def save(audio: np.ndarray, path) -> None:
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(SR)
            f.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
