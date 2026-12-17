"""Pixel-art scalers: Scale2x / Scale3x (AdvMAME) and crisp nearest-neighbour.

Pure NumPy. They never invent new colors, so the palette of the sprite stays
exactly the same; only staircase diagonals are smoothed.
"""

import numpy as np
from PIL import Image

from core.engines.base import Choice, Engine, Progress, no_progress


def _pack(img: Image.Image) -> np.ndarray:
    """RGBA image -> HxW uint32 array (one value per color, for fast equality)."""
    return np.asarray(img.convert("RGBA"), dtype=np.uint8).copy().view(np.uint32)[..., 0]


def _unpack(arr: np.ndarray) -> Image.Image:
    rgba = np.ascontiguousarray(arr, dtype=np.uint32).view(np.uint8).reshape(arr.shape + (4,))
    return Image.fromarray(rgba, "RGBA")


def _neighbours(p: np.ndarray):
    """3x3 neighbourhood of every pixel, edges replicated. Returns A..I (E = centre)."""
    q = np.pad(p, 1, mode="edge")
    h, w = p.shape
    s = lambda dy, dx: q[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return (s(-1, -1), s(-1, 0), s(-1, 1),
            s(0, -1), p, s(0, 1),
            s(1, -1), s(1, 0), s(1, 1))


def scale2x(p: np.ndarray) -> np.ndarray:
    _, b, _, d, e, f, _, h, _ = _neighbours(p)
    core = (b != h) & (d != f)
    e0 = np.where(core & (d == b), d, e)
    e1 = np.where(core & (b == f), f, e)
    e2 = np.where(core & (d == h), d, e)
    e3 = np.where(core & (h == f), f, e)
    out = np.empty((p.shape[0] * 2, p.shape[1] * 2), dtype=p.dtype)
    out[0::2, 0::2], out[0::2, 1::2] = e0, e1
    out[1::2, 0::2], out[1::2, 1::2] = e2, e3
    return out


def scale3x(p: np.ndarray) -> np.ndarray:
    a, b, c, d, e, f, g, h, i = _neighbours(p)
    core = (b != h) & (d != f)
    db, bf, dh, hf = d == b, b == f, d == h, h == f
    pick = lambda cond, val: np.where(core & cond, val, e)
    blocks = [
        [pick(db, d), pick((db & (e != c)) | (bf & (e != a)), b), pick(bf, f)],
        [pick((db & (e != g)) | (dh & (e != a)), d), e, pick((bf & (e != i)) | (hf & (e != c)), f)],
        [pick(dh, d), pick((dh & (e != i)) | (hf & (e != g)), h), pick(hf, f)],
    ]
    out = np.empty((p.shape[0] * 3, p.shape[1] * 3), dtype=p.dtype)
    for y in range(3):
        for x in range(3):
            out[y::3, x::3] = blocks[y][x]
    return out


def _factor(scale: int) -> list[int]:
    """Split a scale into 2x/3x steps; a leftover factor is returned last (done with nearest)."""
    steps = []
    while scale % 2 == 0:
        steps.append(2)
        scale //= 2
    while scale % 3 == 0:
        steps.append(3)
        scale //= 3
    if scale > 1:
        steps.append(-scale)  # negative: nearest-neighbour step
    return steps


class PixelArtEngine(Engine):
    def __init__(self):
        super().__init__(
            key="pixel",
            name="Pixel art",
            description="For sprites: keeps the exact palette and smooths only the staircase diagonals.",
            choices=[
                Choice("scalex", "Scale2x / Scale3x (smooth diagonals)",
                       "Rounds off jagged diagonals while keeping hard pixel edges"),
                Choice("nearest", "Nearest neighbour (crisp blocks)",
                       "Every pixel becomes a sharp square; the classic pixel look"),
            ],
            choice_label="Method",
        )

    def upscale(self, img: Image.Image, scale: int, choice: str = "",
                progress: Progress = no_progress) -> Image.Image:
        w, h = img.size
        if choice == "nearest":
            progress(1.0, "Done")
            return img.convert("RGBA").resize((w * scale, h * scale), Image.Resampling.NEAREST)

        p = _pack(img)
        steps = _factor(scale)
        for n, step in enumerate(steps, 1):
            progress((n - 1) / len(steps), f"Pixel scaler pass {n}/{len(steps)}")
            if step == 2:
                p = scale2x(p)
            elif step == 3:
                p = scale3x(p)
            else:
                p = np.repeat(np.repeat(p, -step, axis=0), -step, axis=1)
        progress(1.0, "Done")
        return _unpack(p)
