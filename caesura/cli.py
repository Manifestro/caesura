"""caesura-say "text" --ckpt caesura.pt --voice voice.wav --level 1 -o out.wav"""

import argparse

from .engine import Caesura


def main() -> None:
    ap = argparse.ArgumentParser(prog="caesura-say", description="Text to speech with a manner level.")
    ap.add_argument("text")
    ap.add_argument("--ckpt", required=True, help="model checkpoint (.pt)")
    ap.add_argument("--voice", required=True, help="3-10 s voice clip, 24 kHz mono 16-bit WAV")
    ap.add_argument("--level", default="1", choices=["0", "1", "2", "none"], help="0 calm, 1 lively, 2 very lively")
    ap.add_argument("--strength", type=float, default=3.0, help="guidance on the level (1 = off)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("-o", "--out", default="out.wav")
    a = ap.parse_args()
    tts = Caesura.from_checkpoint(a.ckpt, voice=a.voice, device=a.device)
    level = None if a.level == "none" else int(a.level)
    audio = tts.say(a.text, level=level, strength=a.strength, temperature=a.temperature, seed=a.seed)
    Caesura.save(audio, a.out)
    print(a.out)


if __name__ == "__main__":
    main()
