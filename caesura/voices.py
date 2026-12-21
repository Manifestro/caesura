"""Built-in voices: a name -> the voice prompt as Mimi codes, stored in the weights repo as voices/<name>.npy
(int16 [frames, 8]). Pass the name as voice=, or a path to your own 3-10 s WAV.

Every built-in voice was invented by the model itself (no voice prompt, a new speaker per seed) and belongs to no real
person. Each was born speaking one language and is listed under it; any voice can speak every language.
"""

REPO = "manifestro/caesura-0.6B"
REVISION = "v1.2"  # the weights this package version was released with (a tag of REPO)

VOICES = {
    # Kazakh
    "aigerim": "kk, female",
    "dana": "kk, female",
    "aruzhan": "kk, female",
    "madina": "kk, female",
    "zhanar": "kk, female",
    "nurlan": "kk, male",
    "yerlan": "kk, male",
    "daulet": "kk, male",
    # Russian
    "anna": "ru, female",
    "ivan": "ru, male",
    "dmitry": "ru, male",
    # English
    "emma": "en, female",
    "grace": "en, female",
    "chloe": "en, female",
    "hannah": "en, female",
    "james": "en, male",
    "ethan": "en, male",
    "daniel": "en, male",
    "owen": "en, male",
    # every language
    "alina": "kk / ru / en, female",
    "sofia": "kk / ru / en, female",
    "timur": "kk / ru / en, male",
    "arman": "kk / ru / en, male",
}

# the voice say() uses when none is given, by the text's language
DEFAULTS = {"kk": "aruzhan", "ru": "dmitry", "en": "owen"}
DEFAULT = DEFAULTS["en"]


def voices() -> dict:
    """The built-in voices: name -> description (the language it was born in, gender)."""
    return dict(VOICES)
