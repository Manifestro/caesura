"""Caesura demo: Kazakh, Russian or English text -> speech in a built-in voice or a cloned one (any 3-10 s clip),
with the manner level on a dial."""

import spaces  # noqa: F401  (ZeroGPU: must come before torch)
import gradio as gr
import numpy as np

from caesura import DEFAULTS, VOICES, Caesura

MAX_CHARS = 600
tts = Caesura.from_pretrained()
AUTO = "auto (by the language)"

EXAMPLES = [
    ["Сәлеметсіз бе! Тапсырысыңыз қабылданды, курьер ертең сағат 14-те келеді.", "aruzhan", 1],
    ["Короче, мен сізге объяснить етейін, карточкаңыз временно заблокирован болып тұр.", "nurlan", 1],
    ["Здравствуйте! Подскажите, пожалуйста, удобно ли вам сейчас говорить? Это займёт буквально минуту.", "anna", 1],
    ["Так, смотрите, ваш платёж прошёл, но деньги поступят на счёт только завтра утром.", "dmitry", 2],
    ["Honestly, I didn't expect that at all. But you know what, it kind of makes sense.", "owen", 1],
    ["The meeting is moved to Thursday at ten. Please bring the quarterly numbers and the draft of the proposal.",
     "james", 0],
]

# warm-up on the CPU at start: the built-in voices, the tokenizers, the G2P and its NLTK data are fetched here, not
# inside the first GPU call (a cold start spent its 60 s GPU slot on downloads and failed)
for _v in VOICES:
    tts.prompt(_v)
for _t, _v, _ in EXAMPLES:
    tts.text_input(_t, tts.lang_of(_t))


@spaces.GPU(duration=60)
def speak(text: str, voice: str, clip, level: int, emotion: str, strength: float, seed: int):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Type some text.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"At most {MAX_CHARS} characters in the demo.")
    v = clip if clip else (None if voice == AUTO else voice)
    try:
        y = tts.say(text, voice=v, level=int(level), strength=float(strength),
                    emotion=None if emotion == AUTO else emotion,
                    seed=None if seed is None or int(seed) < 0 else int(seed))
    except ValueError as e:
        raise gr.Error(str(e))
    return 24000, (np.clip(y, -1, 1) * 32767).astype(np.int16)


with gr.Blocks(title="Caesura") as demo:
    gr.Markdown(
        "# Caesura\n"
        "Text-to-speech that sounds like a person talking, not reading: fillers, pauses and hesitations come from the "
        "model itself. Kazakh, Russian and English, and Kazakh mixed with Russian; the language is detected from the "
        "text. **Level** sets how lively it is: 0 calm, 1 lively, 2 very lively. **Your voice**: upload or record "
        "3-10 s of anyone speaking and Caesura talks in that voice, with no training and no extra time. **Emotion**: the "
        "model reads it from the words; pick one to push the delivery toward it (strongest in Kazakh).\n\n"
        "[Paper](https://arxiv.org/abs/2612.05410) · [GitHub](https://github.com/Manifestro/caesura) · "
        "[Weights](https://huggingface.co/manifestro/caesura-0.6B) · `pip install caesura-tts`"
    )
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Text", lines=4, max_length=MAX_CHARS,
                              value="Сәлеметсіз бе! Тапсырысыңыз қабылданды, курьер ертең сағат 14-те келеді.")
            voice = gr.Dropdown([AUTO] + list(VOICES), value=AUTO, label="Voice",
                                info="auto: " + ", ".join(f"{k} {v}" for k, v in DEFAULTS.items()) + "; "
                                     + ", ".join(f"{k}: {v}" for k, v in VOICES.items()))
            clip = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Your voice (optional): 3-10 s of clear speech; replaces the voice above")
            level = gr.Radio([0, 1, 2], value=1, label="Level", info="0 calm, 1 lively, 2 very lively")
            emotion = gr.Dropdown([AUTO, "happy", "sad", "angry", "surprised", "fearful"], value=AUTO,
                                  label="Emotion", info="auto: from the words")
            with gr.Accordion("More", open=False):
                strength = gr.Slider(1.0, 3.0, value=3.0, step=0.5, label="Level strength",
                                     info="1 turns the level guidance off; higher steers harder")
                seed = gr.Number(value=-1, precision=0, label="Seed", info="-1: a new take every time")
            btn = gr.Button("Speak", variant="primary")
        with gr.Column():
            out = gr.Audio(label="Speech", type="numpy", autoplay=True)
    gr.Examples(EXAMPLES, inputs=[text, voice, level])
    btn.click(speak, [text, voice, clip, level, emotion, strength, seed], out)

if __name__ == "__main__":
    demo.queue(max_size=20).launch()
