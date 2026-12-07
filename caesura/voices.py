"""Built-in voices: a name -> the voice prompt as Mimi codes, stored in the weights repo as voices/<name>.npy
(int16 [frames, 8]). Pass the name as voice=, or a path to your own 3-10 s WAV."""

REPO = "manifestro/caesura-0.6B"
DEFAULT = "leo"

VOICES = {
    "leo": "male (default)",
    "arthur": "male",
    "ivy": "female",
    "nora": "female",
}


def voices() -> dict:
    """The built-in voices: name -> description."""
    return dict(VOICES)
