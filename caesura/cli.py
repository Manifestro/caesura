"""caesura-say "Сәлеметсіз бе! Сізге қалай көмектесе аламын?" --voice aruzhan --level 1 -o out.wav"""

import argparse

from .voices import DEFAULTS, REPO, VOICES


def main() -> None:
    names = "; ".join(f"{k}: {v}" for k, v in VOICES.items())
    ap = argparse.ArgumentParser(prog="caesura-say", description="Text to speech with a manner level.")
    ap.add_argument("text", nargs="?")
    ap.add_argument("--voice", default=None, help=f"a built-in voice ({names}) or a 3-10 s clip of any speaker to clone (WAV; MP3 / OGG / M4A with PyAV) "
                    f"(default: by the text's language, {DEFAULTS})")
    ap.add_argument("--lang", default=None, choices=["en", "ru", "kk"], help="the text's language (default: detected)")
    ap.add_argument("--emotion", default=None, choices=["happy", "sad", "angry", "surprised", "fearful"],
                    help="push the delivery toward an emotion (default: the model reads it from the words)")
    ap.add_argument("--list-voices", action="store_true", help="print the built-in voices and exit")
    ap.add_argument("--level", default="1", choices=["0", "1", "2", "none"], help="0 calm, 1 lively, 2 very lively")
    ap.add_argument("--strength", type=float, default=3.0, help="guidance on the level (1 = off)")
    ap.add_argument("--text-strength", type=float, default=None,
                    help="guidance on the text (1 = off; default: the weights' own, 1.5)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--detail-temperature", type=float, default=0.5,
                    help="sampling temperature of the acoustic detail (lower: fewer metallic syllables)")
    ap.add_argument("--end-hold", type=int, default=3, help="refuse the end of speech N times (0: off)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--model", default=REPO, help="Hugging Face repo or local folder with model.safetensors")
    ap.add_argument("--ckpt", default=None, help="a .pt checkpoint instead of --model")
    ap.add_argument("--device", default=None)
    ap.add_argument("-o", "--out", default="out.wav")
    a = ap.parse_args()
    if a.list_voices:
        for k, v in VOICES.items():
            print(f"{k:8s} {v}")
        return
    if not a.text:
        ap.error("the text is required")
    from .engine import Caesura

    if a.ckpt:
        tts = Caesura.from_checkpoint(a.ckpt, voice=a.voice, device=a.device)
    else:
        tts = Caesura.from_pretrained(a.model, voice=a.voice, device=a.device)
    level = None if a.level == "none" else int(a.level)
    audio = tts.say(a.text, level=level, strength=a.strength, temperature=a.temperature, seed=a.seed,
                    text_strength=a.text_strength, detail_temperature=a.detail_temperature,
                    end_hold=a.end_hold, lang=a.lang, emotion=a.emotion)
    Caesura.save(audio, a.out)
    print(a.out)


if __name__ == "__main__":
    main()
