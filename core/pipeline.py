"""load -> (undo nearest blow-up) -> (JPEG cleanup) -> engine -> exact size."""

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from core.engines import ENGINES, no_progress
from core.flatten import find_palette, flatten_colors
from core.imageops import fit_to_box, fitted_box, split_alpha, to_rgba

log = logging.getLogger(__name__)

MAX_OUTPUT_SIDE = 16384
FLATTEN_ENGINES = ("ai", "classic")  # pixel art and vectorize are already flat


@dataclass
class Job:
    engine: str
    choice: str = ""
    mode: str = "scale"                  # "scale" or "size"
    scale: int = 4
    size: tuple[int, int] = (256, 256)
    jpeg_cleanup: bool = False
    native_scale: int = 1                # from analyze(): undo a nearest-neighbour blow-up first
    flatten: bool = False                # snap colors back to the palette (flat logos)


@dataclass
class Result:
    image: Image.Image
    seconds: float
    notes: list[str] = field(default_factory=list)
    cutout: object | None = None         # background.Cutout, made on request
    content: tuple[int, int, int, int] | None = None   # area inside the padding; None: no padding


def load_image(path: str | Path) -> tuple[Image.Image, str]:
    """Open an image file -> (RGBA image, format name such as 'PNG' or 'JPEG')."""
    with Image.open(path) as im:
        fmt = im.format or ""  # .ico: Pillow already opens the largest size stored
        im = ImageOps.exif_transpose(im)
        return to_rgba(im), fmt


def target_size(src: tuple[int, int], job: Job) -> tuple[int, int]:
    if job.mode == "size":
        return max(1, job.size[0]), max(1, job.size[1])
    return src[0] * job.scale, src[1] * job.scale


def _quantize_palette(img: Image.Image) -> Image.Image:
    """Snap JPEG-noisy pixel art back to a small palette, keeping alpha."""
    alpha = img.getchannel("A").point(lambda a: 255 if a >= 128 else 0)
    rgb = img.convert("RGB")
    colors = len(np.unique(np.asarray(rgb.quantize(64, Image.Quantize.MEDIANCUT))))
    snapped = rgb.quantize(max(2, colors), Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGBA")
    snapped.putalpha(alpha)
    return snapped


def _cleanup(img: Image.Image, job: Job, factor: int, progress) -> tuple[Image.Image, str]:
    if job.engine == "pixel":
        return _quantize_palette(img), "JPEG cleanup: palette snapped"
    if job.engine == "ai" and factor > 1:   # factor 1: the upscaler itself does not run
        return img, "JPEG cleanup: done by the AI model itself"
    ai = ENGINES["ai"]
    if ai.ready():
        return ai.cleanup(img, progress), "JPEG cleanup: AI pre-pass"
    # split_alpha: the filter must not see the black of transparent pixels.
    rgb = split_alpha(img)[0].filter(ImageFilter.MedianFilter(3))
    rgb.putalpha(img.getchannel("A"))
    return rgb, "JPEG cleanup: median filter (no AI model available)"


def run(src: Image.Image, job: Job, progress=no_progress) -> Result:
    started = time.perf_counter()
    notes: list[str] = []
    engine = ENGINES[job.engine]
    ok, why = engine.availability()
    if not ok:
        raise RuntimeError(f"{engine.name} is not available: {why}")

    img = src.convert("RGBA")
    out_w, out_h = target_size(img.size, job)
    if max(out_w, out_h) > MAX_OUTPUT_SIDE:
        raise ValueError(f"Output would be {out_w}x{out_h}; the limit is {MAX_OUTPUT_SIDE} px per side.")

    if job.native_scale > 1:
        img = img.resize((img.width // job.native_scale, img.height // job.native_scale),
                         Image.Resampling.NEAREST)
        notes.append(f"Reduced to native pixel size {img.width}x{img.height} first")

    # The smaller ratio: fit_to_box fits the image inside the output size.
    factor = max(1, math.ceil(min(out_w / img.width, out_h / img.height) - 1e-9))
    if job.jpeg_cleanup:
        img, note = _cleanup(img, job, factor, progress)
        notes.append(note)

    log.info("Enhancing %dx%d -> %dx%d with %s/%s (engine factor x%d)",
             src.width, src.height, out_w, out_h, job.engine, job.choice or "-", factor)

    big = engine.upscale(img, factor, job.choice, progress) if factor > 1 else img
    if job.flatten and job.engine in FLATTEN_ENGINES:
        progress(0.95, "Flattening colors")
        palette = find_palette(big)
        big = flatten_colors(big, palette)
        if len(palette) >= 2:   # fewer: flatten_colors leaves the image unchanged
            notes.append(f"Colors flattened to {len(palette)} main colors")
    nearest = job.engine == "pixel" and job.choice == "nearest"
    content = None
    if big.size != (out_w, out_h):
        box = fitted_box(big.size, (out_w, out_h))
        content = box if box != (0, 0, out_w, out_h) else None
        big = fit_to_box(big, (out_w, out_h), nearest=nearest)

    seconds = time.perf_counter() - started
    log.info("Finished in %.2f s", seconds)
    return Result(big, seconds, notes, content=content)
