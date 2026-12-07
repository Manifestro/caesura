"""Caesura demo: text -> speech in a built-in voice, with the manner level on a dial."""

import spaces  # noqa: F401  (ZeroGPU: must come before torch)
import gradio as gr
import numpy as np

from caesura import VOICES, Caesura

MAX_CHARS = 600
tts = Caesura.from_pretrained(voice="leo")

EXAMPLES = [
    ["Wait, you planned all of this for me? I thought we were just going out for dinner. This is wonderful.", "leo", 1],
    ["So, honestly, I wasn't sure it would work at first. But we tried it anyway, and you know what? "
     "It turned out way better than any of us expected.", "nora", 1],
    ["Okay, so here's the thing about deadlines. Nobody actually believes them, but everybody plans around them.",
     "arthur", 2],
    ["The meeting is moved to Thursday at ten. Please bring the quarterly numbers and the draft of the proposal.",
     "ivy", 0],
]


@spaces.GPU(duration=60)
def speak(text: str, voice: str, level: int, strength: float, seed: int):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Type some text.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"At most {MAX_CHARS} characters in the demo.")
    y = tts.say(text, voice=voice, level=int(level), strength=float(strength),
                seed=None if seed is None or int(seed) < 0 else int(seed))
    return 24000, (np.clip(y, -1, 1) * 32767).astype(np.int16)


with gr.Blocks(title="Caesura") as demo:
    gr.Markdown(
        "# Caesura\n"
        "Text-to-speech that sounds like a person talking, not reading: fillers, pauses and hesitations come from the "
        "model itself. **Level** sets how lively it is: 0 calm, 1 lively, 2 very lively.\n\n"
        "[Paper](https://arxiv.org/abs/2612.05410) · [GitHub](https://github.com/Manifestro/caesura) · "
        "[Weights](https://huggingface.co/manifestro/caesura-0.6B) · `pip install caesura-tts`"
    )
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Text", lines=4, max_length=MAX_CHARS,
                              value="Honestly, I didn't expect that at all. But you know what, it kind of makes sense.")
            voice = gr.Dropdown(list(VOICES), value="leo", label="Voice",
                                info=", ".join(f"{k}: {v}" for k, v in VOICES.items()))
            level = gr.Radio([0, 1, 2], value=1, label="Level", info="0 calm, 1 lively, 2 very lively")
            with gr.Accordion("More", open=False):
                strength = gr.Slider(1.0, 3.0, value=2.0, step=0.5, label="Level strength",
                                     info="1 turns the level guidance off; higher steers harder")
                seed = gr.Number(value=-1, precision=0, label="Seed", info="-1: a new take every time")
            btn = gr.Button("Speak", variant="primary")
        with gr.Column():
            out = gr.Audio(label="Speech", type="numpy", autoplay=True)
    gr.Examples(EXAMPLES, inputs=[text, voice, level])
    btn.click(speak, [text, voice, level, strength, seed], out)

if __name__ == "__main__":
    demo.queue(max_size=20).launch()
