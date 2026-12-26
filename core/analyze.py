"""Guess what kind of image this is, so the right engine is pre-selected.

Cheap NumPy heuristics, no AI:
  pixel  - few colors, hard edges, neighbouring pixels mostly identical
  flat   - few dominant colors with large flat areas (logos, emblems)
  shaded - gradients and soft shading (painted game items)
and separately whether it looks JPEG-damaged (8x8 block edges, color noise).
It also detects pixel art that was already blown up with nearest-neighbour
(every pixel a 2x2, 3x3 ... block) and reports the native pixel size.
"""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

PIXEL, FLAT, SHADED = "pixel", "flat", "shaded"

KIND_NAMES = {PIXEL: "Pixel art", FLAT: "Flat icon / logo", SHADED: "Shaded item"}


@dataclass
class Analysis:
    kind: str
    confidence: float          # 0..1
    jpeg_damage: bool
    native_scale: int          # >1: image is pixel art already upscaled by this factor
    engine: str                # suggested engine key
    choice: str                # suggested model / method
    stats: dict = field(default_factory=dict)
    flatten: bool = False      # suggest snapping colors back to the palette (flat art)

    @property
    def label(self) -> str:
        text = KIND_NAMES[self.kind]
        if self.native_scale > 1:
            text += f" (blown up x{self.native_scale})"
        if self.jpeg_damage:
            text += ", JPEG artifacts"
        return text


def _channel_diffs(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Max abs difference over RGBA to the right / lower neighbour."""
    dx = np.abs(np.diff(arr, axis=1)).max(axis=-1)
    dy = np.abs(np.diff(arr, axis=0)).max(axis=-1)
    return dx, dy


def detect_block_scale(img: Image.Image, max_scale: int = 16) -> tuple[int, bool]:
    """Find pixel art that was blown up with nearest-neighbour.

    Returns (k, exact): the image is made of k x k blocks. exact=False means the
    blocks are only approximately uniform (e.g. JPEG-saved afterwards): almost
    every strong edge lies on the k-pixel grid, spread over many grid lines (the
    straight frame of a shaded icon only touches a few).
    """
    arr = np.array(img.convert("RGBA"), dtype=np.int16)
    arr[arr[..., 3] == 0] = 0   # the hidden color of transparent pixels does not matter
    h, w = arr.shape[:2]
    candidates = [k for k in range(max_scale, 1, -1)
                  if h % k == 0 and w % k == 0 and h // k >= 4 and w // k >= 4]
    for k in candidates:
        small = arr[::k, ::k]
        if np.array_equal(np.repeat(np.repeat(small, k, axis=0), k, axis=1), arr):
            return k, True

    dx, dy = _channel_diffs(arr)
    sx, sy = dx > 40, dy > 40
    total = int(sx.sum() + sy.sum())
    if total < 24:
        return 1, True
    for k in candidates:
        gx, gy = sx[:, k - 1::k], sy[k - 1::k, :]
        used = int(gx.any(axis=0).sum() + gy.any(axis=1).sum())
        if (gx.sum() + gy.sum()) / total >= 0.95 and used >= 0.25 * (gx.shape[1] + gy.shape[0]):
            return k, False
    return 1, True


def _soft_interior(rgba: np.ndarray, opaque: np.ndarray) -> float:
    """Share of pixels away from edges that still change gently (= shading/gradients).

    Anti-aliased outlines of flat logos change gently too, so everything within
    one pixel of a strong edge or a transparent border is ignored.
    """
    dx, dy = _channel_diffs(rgba)
    h, w = opaque.shape
    grad = np.zeros((h, w), dtype=np.int16)
    grad[:, :-1] = np.maximum(grad[:, :-1], dx)
    grad[:, 1:] = np.maximum(grad[:, 1:], dx)
    grad[:-1, :] = np.maximum(grad[:-1, :], dy)
    grad[1:, :] = np.maximum(grad[1:, :], dy)
    edge = (grad > 48) | (rgba[..., 3] < 250)
    near = edge.copy()
    for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        near |= np.roll(edge, (oy, ox), axis=(0, 1))
    interior = opaque & ~near
    n = int(interior.sum())
    if n < 16:
        return 0.5  # too small to tell
    return float(((grad >= 2) & interior).sum() / n)


def _blockiness(gray: np.ndarray) -> float:
    """Ratio of gradient strength on 8-pixel grid lines vs elsewhere (JPEG blocks > ~1.3)."""
    h, w = gray.shape
    if h < 24 or w < 24:
        return 1.0
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    cols = np.arange(dx.shape[1])
    rows = np.arange(dy.shape[0])
    on = np.concatenate([dx[:, cols % 8 == 7].ravel(), dy[rows % 8 == 7, :].ravel()])
    off = np.concatenate([dx[:, cols % 8 != 7].ravel(), dy[rows % 8 != 7, :].ravel()])
    # Only count gentle changes: real edges are strong everywhere.
    on, off = on[on < 40], off[off < 40]
    if off.size == 0 or off.mean() < 0.3:
        return 1.0
    return float(on.mean() / off.mean())


def _gray(rgba: np.ndarray, opaque: np.ndarray) -> np.ndarray:
    gray = rgba[..., :3].mean(axis=-1)
    return np.where(opaque, gray, gray[opaque].mean() if opaque.any() else 0)


def analyze(img: Image.Image, source_format: str = "") -> Analysis:
    rgba = img.convert("RGBA")
    full = np.asarray(rgba, dtype=np.int32)
    fmt = (source_format or "").upper()
    blockiness = _blockiness(_gray(full, full[..., 3] > 16))

    native, exact = detect_block_scale(rgba)
    if native > 1:
        # BOX averages each block, which also removes most JPEG noise inside it.
        rgba = rgba.resize((rgba.width // native, rgba.height // native),
                           Image.Resampling.NEAREST if exact else Image.Resampling.BOX)

    arr = np.asarray(rgba, dtype=np.int32)
    opaque = arr[..., 3] > 16
    n_opaque = int(opaque.sum())
    if n_opaque < 4:
        return Analysis(FLAT, 0.3, False, native, "ai", "animevideo", {"reason": "almost empty"})

    rgb = arr[..., :3]
    packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    colors_exact = len(np.unique(packed[opaque]))
    jpeg = (fmt in ("JPEG", "JPG") and colors_exact > 64) or blockiness > 1.35 or (native > 1 and not exact)

    # Look through JPEG noise: features are measured on a median-filtered copy.
    feat = rgba
    if jpeg:
        feat = rgba.convert("RGB").filter(ImageFilter.MedianFilter(5)).convert("RGBA")
        feat.putalpha(rgba.getchannel("A"))
    farr = np.asarray(feat, dtype=np.int32)
    frgb = farr[..., :3]

    # Colors after coarse quantization (4 bits per channel) and how much the top ones cover.
    coarse = ((frgb[..., 0] >> 4) << 8) | ((frgb[..., 1] >> 4) << 4) | (frgb[..., 2] >> 4)
    _, counts = np.unique(coarse[opaque], return_counts=True)
    counts = np.sort(counts)[::-1]
    top_cover = float(counts[:12].sum() / n_opaque)
    # Same with 3 bits per channel: how much the 6 main color families cover.
    coarse3 = ((frgb[..., 0] >> 5) << 6) | ((frgb[..., 1] >> 5) << 3) | (frgb[..., 2] >> 5)
    _, counts3 = np.unique(coarse3[opaque], return_counts=True)
    top6_cover = float(np.sort(counts3)[::-1][:6].sum() / n_opaque)

    # Neighbour steps inside the opaque area (on the unfiltered image).
    steps = []
    for a, b, both in ((rgb[:, 1:], rgb[:, :-1], opaque[:, 1:] & opaque[:, :-1]),
                       (rgb[1:, :], rgb[:-1, :], opaque[1:, :] & opaque[:-1, :])):
        steps.append(np.abs(a - b).max(axis=-1)[both])
    diff = np.concatenate(steps)
    changed = max(1, int((diff > 0).sum()))
    soft_of_changed = float(((diff > 0) & (diff <= 24)).sum() / changed)
    soft_interior = _soft_interior(farr, opaque)

    side = max(rgba.size)
    stats = {
        "size": rgba.size, "colors": colors_exact, "top12_cover": round(top_cover, 3),
        "top6_cover": round(top6_cover, 3), "soft_of_changed": round(soft_of_changed, 3),
        "soft_interior": round(soft_interior, 3), "blockiness": round(blockiness, 2),
        "native_scale": native, "native_exact": exact,
    }

    # ---- decide
    if native > 1:
        kind, conf = PIXEL, 0.95 if exact else 0.8
    elif side <= 256 and colors_exact <= 96 and soft_of_changed < 0.25 and not jpeg:
        kind, conf = PIXEL, 0.65 + 0.3 * (colors_exact <= 32)
    elif top6_cover >= 0.9 or (soft_interior < 0.15 and top_cover >= 0.8):
        kind, conf = FLAT, 0.55 + max(top6_cover - 0.9, 0) * 4 + max(0.15 - soft_interior, 0) * 2
    else:
        kind, conf = SHADED, 0.55 + min(soft_interior, 0.6) * 0.7
    conf = min(0.95, conf)

    if kind == PIXEL:
        engine, choice = "pixel", "scalex"
    elif kind == FLAT:
        # Very few colors and big enough to trace well -> vectorize; else the fast AI model.
        if not jpeg and side >= 48 and top6_cover >= 0.95:
            engine, choice = "vector", "smooth"
        else:
            # Anime 6B restores JPEG damage far better than the fast model.
            engine, choice = "ai", "anime6b"
    else:
        engine, choice = "ai", "anime6b"

    return Analysis(kind, round(float(conf), 2), bool(jpeg), native, engine, choice, stats,
                    flatten=kind == FLAT)
