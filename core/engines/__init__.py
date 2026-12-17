"""All engines, in the order shown in the GUI."""

from core.engines.ai import AIEngine
from core.engines.base import Choice, Engine, Progress, no_progress
from core.engines.classic import ClassicEngine
from core.engines.pixelart import PixelArtEngine
from core.engines.vectorize import VectorizeEngine

ENGINES: dict[str, Engine] = {e.key: e for e in (
    AIEngine(), PixelArtEngine(), VectorizeEngine(), ClassicEngine(),
)}

__all__ = ["ENGINES", "Engine", "Choice", "Progress", "no_progress"]
