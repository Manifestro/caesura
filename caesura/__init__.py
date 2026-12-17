"""Caesura: text-to-speech that sounds like a person talking, not reading. Kazakh, Russian and English."""

from .engine import Caesura
from .voices import DEFAULT, DEFAULTS, VOICES, voices

__all__ = ["Caesura", "voices", "VOICES", "DEFAULT", "DEFAULTS"]
__version__ = "0.4.0"
