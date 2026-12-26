"""Classic resize: Lanczos + unsharp mask. No AI, instant, always available."""

from PIL import Image

from core.engines.base import Choice, Engine, Progress, no_progress
from core.imageops import lanczos, merge_alpha, split_alpha, unsharp


class ClassicEngine(Engine):
    def __init__(self):
        super().__init__(
            key="classic",
            name="Classic (Lanczos + sharpen)",
            description="Plain high-quality resize with a little sharpening. Fallback and reference.",
            choices=[Choice("sharpen", "Lanczos + sharpen"), Choice("plain", "Lanczos only")],
            choice_label="Method",
        )

    def upscale(self, img: Image.Image, scale: int, choice: str = "",
                progress: Progress = no_progress) -> Image.Image:
        progress(0.1, "Resizing")
        w, h = img.size
        # Colors and alpha apart: sharpening must not see the black of transparent pixels.
        rgb, alpha = split_alpha(img.convert("RGBA"))
        out = lanczos(rgb, (w * scale, h * scale))
        if choice != "plain":
            out = unsharp(out, radius=max(1.0, scale / 3), percent=70)
        out = merge_alpha(out, alpha)
        progress(1.0, "Done")
        return out
