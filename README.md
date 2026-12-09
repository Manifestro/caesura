<div align="center">

# Caesura

**Text-to-speech that sounds like a person talking, not reading.**

Caesura places fillers, pauses and hesitations on its own, and lets you turn the liveliness up or down with one dial.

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
| `0` calm | a clear, composed speaker | 0.0 | 0.007 | 4.28 |
| `1` lively | everyday conversation | 3.8 | 0.015 | 4.24 |
| `2` very lively | thinking out loud | 7.7 | 0.013 | 4.17 |

<sub>30 held-out texts, voice `leo`, one take each, package defaults (level guidance 3, text guidance 1.5); fillers
counted in a verbatim Whisper large-v3 transcript beyond those written in the text; WER by Whisper large-v3; UTMOS22.
0.2 on the same texts: WER 0.022 / 0.079 / 0.078, UTMOS 4.09 / 3.95 / 3.99, fillers 0 / 3.4 / 9.0. For reference, two
commercial TTS systems insert 0 fillers on the same texts.</sub>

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
- **Text with pronunciation.** Each GPT-2 BPE token also carries the ARPAbet phonemes of its word (CMUdict, with a
  neural G2P for unknown words), encoded by a small transformer and added to the token embedding. Rare words and
  names are read from how they sound, not guessed from BPE pieces.
- **Manner level.** The level is a learned vector on the separator before the speech. It is dropped 20% of the time
  in training, so at inference the model can be pushed toward a level with classifier-free guidance:
  `logits = cond + (g − 1) · (cond − no level)`.
- **Pause limit.** Codebook-0 codes that decode to silence are masked after 7 silent frames in a row (0.56 s), which
  removes the long dead air that sampling otherwise produces, at the same WER.
- **Long texts** are spoken in pieces of up to 25 words at sentence boundaries. Each piece continues the previous
  one's audio, so intonation and tempo run on across the boundary instead of restarting.

## Training

1. **Audio-only pretraining** on conversational speech: the temporal and depth transformers learn to continue Mimi
   codes, with no text.
2. **Text-to-speech fine-tuning** on spontaneous speech (podcast and YouTube conversations), never read speech. The
   targets keep every *um*, repeat and restart, so the model learns where people actually hesitate.
3. **Manner levels.** Every training clip is labelled by how disfluent it is (fillers and repeats per 100 words in a
   verbatim transcript): level 0, 1 or 2.

## Quick start

```bash
pip install caesura-tts
```

```python
from caesura import Caesura

tts = Caesura.from_pretrained()  # downloads the weights from Hugging Face once

audio = tts.say("Honestly, I didn't expect that at all. But you know what, it kind of makes sense.", voice="nora")
tts.save(audio, "out.wav")  # 24 kHz mono
```

Streaming: `stream()` takes the same arguments and yields 24 kHz chunks of 480 ms while the speech is generated;
with the same `seed` they join into the audio `say()` returns.

```python
for chunk in tts.stream("Okay, so here's the plan for tomorrow.", voice="ivy", seed=1):
    player.write(chunk)  # any audio sink that takes float32 samples
```

From the command line:

```bash
caesura-say "So here's the thing about deadlines." --voice arthur --level 2 -o out.wav
```

### Voices

| Voice | |
|---|---|
| `leo` | male, the default |
| `arthur` | male |
| `ivy` | female |
| `nora` | female |

`caesura.voices()` and `caesura-say --list-voices` list them. Set a default with `Caesura.from_pretrained(voice="ivy")`
or pick one per call with `say(..., voice="ivy")`. Any 3–10 s clip (24 kHz mono 16-bit WAV) works too:
`voice="my_voice.wav"`; the built-in voices sound best.

| Argument | Default | Meaning |
|---|---|---|
| `voice` | `leo` | a built-in voice or a WAV path |
| `level` | `1` | `0` calm, `1` lively, `2` very lively, `None` unconditioned |
| `strength` | `3.0` | guidance on the level; `1` turns it off, higher steers harder |
| `text_strength` | `None` | guidance on the text: fewer dropped or misread words; `None` takes the weights' default (1.5), `1` turns it off |
| `temperature` | `0.8` | sampling temperature of the content |
| `detail_temperature` | `0.5` | sampling temperature of the acoustic detail (Mimi codebooks 1–7, top-k 50); a cooler draw avoids sudden high, metallic syllables |
| `end_hold` | `3` | refuse the end of speech this many times, so the last word is finished; `0` turns it off |
| `seed` | `None` | fix it to get the same take again |

Text is cleaned before synthesis: quotes are dropped (apostrophes inside words are kept), `!` is read as `.`, `;` and
`:` between words are read as breaks, and a missing final stop is added so the speech ends instead of trailing off.
With the released checkpoint (trained on normalised text), numbers, ordinals, currency, times (`9:30`), years and dates
are spelled out the way people say them, and accented Latin letters are folded (`José` → `Jose`).

A GPU is recommended: on one A10G (AWS g5), a second of speech takes about 0.72 s to generate with the default
guidance, and `stream()` starts playing after about 0.46 s, without gaps.

## Weights

The weights (~620M parameters, `model.safetensors` + `config.json`) and the built-in voices are on Hugging Face:
[manifestro/caesura-0.6B](https://huggingface.co/manifestro/caesura-0.6B). `from_pretrained` fetches them; pass a
local folder with the same files to run offline.

The text-free conversational pretrained model (515M parameters) the TTS starts from is at
[manifestro/caesura-0.5B-pretrain](https://huggingface.co/manifestro/caesura-0.5B-pretrain).

## Limitations

- English only.
- The built-in voices work best; zero-shot voice cloning is not part of this release.
- Liveliness comes mostly from fillers and pauses; pitch and tempo vary less than in real speech.
- Rare proper names are still the main source of errors.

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
