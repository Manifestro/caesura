<div align="center">

# Caesura

**Text-to-speech that sounds like a person talking, not reading.**

Caesura places fillers, pauses and hesitations on its own, and lets you turn the liveliness up or down with one dial.
Kazakh, Russian and English. Since 1.3 it also hears the emotion in your words, or takes one you ask for.

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/Manifestro/caesura/blob/main/LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Model](https://img.shields.io/badge/model-~620M-green.svg)
[![PyPI](https://img.shields.io/pypi/v/caesura-tts.svg)](https://pypi.org/project/caesura-tts/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.05410-b31b1b.svg)](https://arxiv.org/abs/2612.05410)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-caesura--0.6B-yellow.svg)](https://huggingface.co/manifestro/caesura-0.6B)
[![Try it on Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Spaces-try%20it-yellow.svg)](https://huggingface.co/spaces/manifestro/caesura)
[![Demo](https://img.shields.io/badge/demo-manifestro.io-purple.svg)](https://manifestro.io/models/caesura)

**[Paper](https://arxiv.org/abs/2612.05410) · [Try it](https://huggingface.co/spaces/manifestro/caesura) · [Listen](https://manifestro.io/models/caesura) · [Weights](https://huggingface.co/manifestro/caesura-0.6B)**

</div>

---

Most TTS systems speak every text like a newsreader. People don't: they say *um*, pause before a hard word, rush through
the easy part. Caesura is a speech language model trained on real, unscripted speech, so these come from the model
itself — nothing is inserted by rules or by an LLM rewriting your text.

You choose how lively the speech is:

| Level | Sounds like | Inserted fillers / 100 words | WER | UTMOS |
|---|---|---|---|---|
| `0` calm | a clear, composed speaker | 0.9 | 0.039 | 4.27 |
| `1` lively | everyday conversation | 6.2 | 0.017 | 4.25 |
| `2` very lively | thinking out loud | 8.7 | 0.023 | 4.19 |

<sub>English: 30 held-out texts, voice `emma`, one take each, package defaults (level guidance 3, text guidance 1.5);
fillers counted in a verbatim Whisper large-v3 transcript beyond those written in the text; WER by Whisper large-v3;
UTMOS22. For reference, two commercial TTS systems insert 0 fillers on the same texts.</sub>

Call-centre lines at level 1 (30 per language, two voices each, median WER):

| Language | WER | UTMOS | Fillers / 100 words |
|---|---|---|---|
| Kazakh | 0.111 | 2.91 | 0.3 |
| Russian | 0.000 | 3.32 | 2.1 |
| English | 0.000 | 4.12 | 7.3 |

<sub>Kazakh WER by abilmansplus/whisper-turbo-ksc2, Russian and English by Whisper large-v3. UTMOS22 is trained on
English speech and rates Kazakh and Russian lower than English of the same quality.</sub>

## What's new in 1.3

- **Emotion from the words.** The model was fine-tuned on emotional speech (KazEmoTTS, Russian emotional dialogues,
  NonverbalTTS): a happy, sad, angry or frightened line sounds that way on its own, in every voice.
- **`emotion=`** (`happy`, `sad`, `angry`, `surprised`, `fearful`) pushes the delivery toward that emotion; strongest in
  Kazakh, then Russian. Left out, the model decides from the text.
- **Russian questions rise** at the end (+2.9 semitones against the same words as a statement).
- English inserts somewhat fewer fillers at level 1 than 1.2 (6.2 vs 8.4 per 100 words). The 1.2 weights stay on
  Hugging Face under the tag `v1.2` for `caesura-tts` 1.2.0.

## Architecture

<p align="center"><img src="https://raw.githubusercontent.com/Manifestro/caesura/main/docs/architecture.svg" alt="Caesura architecture" width="900"></p>

Caesura generates [Mimi](https://huggingface.co/kyutai/mimi) codes (8 codebooks, 12.5 frames per second) one frame at a
time, conditioned on a single sequence:

```
[SEP] voice prompt  [SEP] text  [SEP + level]  speech …  [END]
```

- **Temporal transformer.** A looped transformer over frames: 2 prelude layers, a 4-layer core run 4 times with
  shared weights (the prelude output is injected at every loop), then 2 coda layers. Width 2048, 16 heads with
  4 key/value heads, rotary positions. It predicts codebook 0 of the next frame.
- **Depth transformer.** 6 layers of width 1024 predict codebooks 1–7 of the frame from the temporal state and the
  codebooks before them. Codebooks 1–7 run one frame behind codebook 0 (acoustic delay 1).
- **Text with pronunciation.** Each BPE token also carries the pronunciation of its word, encoded by a small
  transformer and added to the token embedding: ARPAbet phonemes for English (CMUdict, with a neural G2P for unknown
  words), the letters themselves for Kazakh and Russian. English uses the GPT-2 BPE, Kazakh and Russian a Cyrillic BPE,
  and a language tag tells the model which one it reads. Kazakh text with Russian words in it is read as Kazakh.
- **Manner level.** The level is a learned vector on the separator before the speech. It is dropped 20% of the time
  in training, so at inference the model can be pushed toward a level with classifier-free guidance:
  `logits = cond + (g − 1) · (cond − no level)`.
- **Pause limit.** Codebook-0 codes that decode to silence are masked after 10 silent frames in a row (0.8 s), which
  removes the long dead air that sampling otherwise produces, at the same WER.
- **Long texts** are spoken in pieces of up to 25 words at sentence boundaries. Each piece continues the previous
  one's audio, so intonation and tempo run on across the boundary instead of restarting.

## Training

1. **Audio-only pretraining** on conversational speech: the temporal and depth transformers learn to continue Mimi
   codes, with no text.
2. **Text-to-speech fine-tuning** on spontaneous speech in English, Russian and Kazakh (podcast and YouTube
   conversations, live dialogues), never read speech. The targets keep every *um*, repeat and restart, so the model
   learns where people actually hesitate.
3. **Manner levels.** Every training clip is labelled by how disfluent it is (fillers and repeats per 100 words in a
   verbatim transcript): level 0, 1 or 2.

## Quick start

```bash
pip install caesura-tts
```

```python
from caesura import Caesura

tts = Caesura.from_pretrained()  # downloads the weights from Hugging Face once

audio = tts.say("Honestly, I didn't expect that at all. But you know what, it kind of makes sense.", voice="emma")
tts.save(audio, "out.wav")  # 24 kHz mono

tts.save(tts.say("Здравствуйте! Я всё проверил, платёж прошёл."), "ru.wav")  # the language is detected
tts.save(tts.say("Сәлеметсіз бе! Төлеміңіз түсті, бәрі дұрыс.", voice="aigerim"), "kk.wav")
tts.save(tts.say("Ойбай, қандай керемет жаңалық!", emotion="happy"), "kk_happy.wav")  # optional emotion
```

Streaming: `stream()` takes the same arguments and yields 24 kHz chunks of 480 ms while the speech is generated;
with the same `seed` they join into the audio `say()` returns.

```python
for chunk in tts.stream("Okay, so here's the plan for tomorrow.", voice="grace", seed=1):
    player.write(chunk)  # any audio sink that takes float32 samples
```

From the command line:

```bash
caesura-say "So here's the thing about deadlines." --voice james --level 2 -o out.wav
caesura-say "Вот это да, я так рада вас слышать!" --emotion happy -o ru_happy.wav
```

### Voices

Every built-in voice was invented by the model itself and belongs to no real person. Each was born speaking one
language; any voice can speak every language.

| Language | Female | Male |
|---|---|---|
| Kazakh | `aigerim`, `dana`, `aruzhan` (default), `madina`, `zhanar` | `nurlan`, `yerlan`, `daulet` |
| Russian | `anna` | `ivan`, `dmitry` (default) |
| English | `emma`, `grace`, `chloe`, `hannah` | `james`, `ethan`, `daniel`, `owen` (default) |
| every language | `alina`, `sofia` | `timur`, `arman` |

`caesura.voices()` and `caesura-say --list-voices` list them. Set a default with `Caesura.from_pretrained(voice="anna")`
or pick one per call with `say(..., voice="anna")`. Without a voice, `say()` takes the default of the text's language.

**Your own voice.** Pass a 3–10 s clip of any speaker: `voice="my_voice.wav"`. WAV of any sample rate, width and
channel count works, and MP3, OGG / Opus voice notes and M4A too; silence at the edges is cut.

| Argument | Default | Meaning |
|---|---|---|
| `voice` | by language | a built-in voice or a clip to clone; `None` takes the default of the text's language |
| `lang` | `None` | `en`, `ru` or `kk`; `None` detects it from the text |
| `emotion` | `None` | `happy`, `sad`, `angry`, `surprised` or `fearful`; `None` lets the model read it from the words |
| `level` | `1` | `0` calm, `1` lively, `2` very lively, `None` unconditioned |
| `strength` | `3.0` | guidance on the level; `1` turns it off, higher steers harder |
| `text_strength` | `None` | guidance on the text: fewer dropped or misread words; `None` takes the weights' default (1.5), `1` turns it off |
| `temperature` | `0.8` | sampling temperature of the content |
| `detail_temperature` | `0.5` | sampling temperature of the acoustic detail (Mimi codebooks 1–7, top-k 50); a cooler draw avoids sudden high, metallic syllables |
| `end_hold` | `3` | refuse the end of speech this many times, so the last word is finished; `0` turns it off |
| `seed` | `None` | fix it to get the same take again |

Text is cleaned before synthesis: quotes are dropped (apostrophes inside words are kept), `!` is read as `.`, `;` and
`:` between words are read as breaks, and a missing final stop is added so the speech ends instead of trailing off.
In English, numbers, ordinals, currency and times (`9:30`) are spelled out the way people say them, and accented
Latin letters are folded (`José` → `Jose`). In Kazakh and Russian, numbers are written out as words, with the case
ending of a Kazakh number joined to it (`14-те` → `он төртте`).

A GPU is recommended: on one A10G (AWS g5), a second of speech takes about 0.75 s to generate with the default
guidance, and `stream()` starts playing after about 0.46 s, without gaps (RTX PRO 6000: 0.40 s and 0.24 s).

## Weights

The weights (~620M parameters, `model.safetensors` + `config.json`) and the built-in voices are on Hugging Face:
[manifestro/caesura-0.6B](https://huggingface.co/manifestro/caesura-0.6B). `from_pretrained` fetches them; pass a
local folder with the same files to run offline.

The text-free conversational pretrained model (515M parameters) the TTS starts from is at
[manifestro/caesura-0.5B-pretrain](https://huggingface.co/manifestro/caesura-0.5B-pretrain).

## Limitations

- Kazakh, Russian and English only.
- Long numbers (sums with cents, large figures) and rare proper names are the main source of errors.
- Kazakh at level 1 has almost no fillers: its liveliness comes from intonation and pauses.
- Liveliness comes mostly from fillers and pauses; pitch and tempo vary less than in real speech.

## License

Code: [Apache License 2.0](https://github.com/Manifestro/caesura/blob/main/LICENSE). Caesura uses the Mimi codec by Kyutai and the GPT-2 tokenizer at run time; see
[NOTICE](https://github.com/Manifestro/caesura/blob/main/NOTICE).

## Citation

The method and the evaluation are described in
[Learning to Speak Before Learning to Read: Conversational Speech Pretraining for Text-to-Speech](https://arxiv.org/abs/2612.05410).

```bibtex
@misc{karl2026caesura,
  title         = {Learning to Speak Before Learning to Read: Conversational Speech Pretraining for Text-to-Speech},
  author        = {Karl, Bagzhan},
  year          = {2026},
  eprint        = {2612.05410},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.05410},
  url           = {https://arxiv.org/abs/2612.05410}
}
```
