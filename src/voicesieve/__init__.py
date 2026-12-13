"""voicesieve: keep only the parts of a recording spoken by one given person.

>>> from voicesieve import enroll, extract
>>> profile = enroll(["me_1.wav", "me_2.wav"])          # doctest: +SKIP
>>> segments = extract("meeting.wav", None, profile)   # doctest: +SKIP
"""

from .config import TurnConfig, UtteranceConfig
from .embedders import EcapaEmbedder, Embedder
from .pipeline import Extraction, extract, extract_detailed
from .profile import Candidate, Profile, discover, enroll
from .scoring import VoiceGroups
from .segments import Segment
from .threshold import suggest_threshold
from .vad import SileroVAD

__version__ = "0.1.0"

__all__ = [
    "Candidate",
    "EcapaEmbedder",
    "Embedder",
    "Extraction",
    "Profile",
    "Segment",
    "SileroVAD",
    "TurnConfig",
    "UtteranceConfig",
    "VoiceGroups",
    "discover",
    "enroll",
    "extract",
    "extract_detailed",
    "suggest_threshold",
]
