"""tbshortcuts: reactive voice-activity rules that commit end-of-turn and interruption events causally."""

from .vad import FRAME_S, binarise, silero_probs
from .rules import eot_events, eot_events_from_probs, int_events
from .sample import random_vad, random_eot, random_int, with_vap_eot, with_vap_int

__version__ = "0.1.0"

__all__ = [
    "FRAME_S",
    "binarise",
    "silero_probs",
    "eot_events",
    "eot_events_from_probs",
    "int_events",
    "random_vad",
    "random_eot",
    "random_int",
    "with_vap_eot",
    "with_vap_int",
]
