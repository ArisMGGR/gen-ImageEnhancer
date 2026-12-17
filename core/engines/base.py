"""Common interface for every upscaling engine."""

from dataclasses import dataclass, field
from typing import Callable

from PIL import Image

Progress = Callable[[float, str], None]  # (0..1, message)


def no_progress(_fraction: float, _message: str = "") -> None:
    pass


@dataclass(frozen=True)
class Choice:
    """One option of an engine's sub-choice dropdown (an AI model, a pixel-art method ...)."""
    key: str
    name: str
    hint: str = ""


@dataclass
class Engine:
    key: str
    name: str
    description: str
    choices: list[Choice] = field(default_factory=list)  # empty: no sub-choice
    choice_label: str = ""                               # label of the sub-choice dropdown

    def availability(self) -> tuple[bool, str]:
        """(usable, reason when not)."""
        return True, ""

    def upscale(self, img: Image.Image, scale: int, choice: str = "",
                progress: Progress = no_progress) -> Image.Image:
        """RGBA in, RGBA out, exactly `scale` times larger."""
        raise NotImplementedError
