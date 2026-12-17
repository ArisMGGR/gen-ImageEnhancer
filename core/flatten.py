"""Flatten colors: snap a flat logo back onto its few real colors.

JPEG stores color at half resolution, so red/white edges carry pink, green or
dark fringes, and upscalers keep (or exaggerate) them. A flat logo really has
only a handful of colors, and every edge pixel is a blend of two of them. So:

1. find the main colors (the palette) from the flat areas of the image;
2. for every pixel, find the two palette colors whose blend comes closest, and
   replace the pixel by that exact blend.

Edges stay smooth (the blend amount is kept), but any color that is not a mix
of two real colors, i.e. a fringe or a tint, disappears.
"""

import numpy as np
from PIL import Image, ImageFilter

_MERGE_DISTANCE = 28       # palette colors closer than this are the same color
_MIN_SHARE = 0.004         # colors covering less of the flat area are ignored
_CHUNK = 1 << 20           # pixels per block, keeps memory use bounded


def find_palette(img: Image.Image, max_colors: int = 12) -> np.ndarray:
    """Main colors (N x 3 float array) taken from the flat, non-edge areas."""
    rgb = img.convert("RGB").filter(ImageFilter.MedianFilter(5))
    arr = np.asarray(rgb, dtype=np.int16)
    alpha = np.asarray(img.convert("RGBA").getchannel("A"))

    # Flat = no strong change to any neighbour.
    grad = np.zeros(arr.shape[:2], dtype=np.int16)
    dx = np.abs(np.diff(arr, axis=1)).max(axis=-1)
    dy = np.abs(np.diff(arr, axis=0)).max(axis=-1)
    grad[:, :-1] = np.maximum(grad[:, :-1], dx)
    grad[:-1, :] = np.maximum(grad[:-1, :], dy)
    flat = (grad < 6) & (alpha > 250)
    if flat.sum() < 64:
        flat = alpha > 250
    pixels = arr[flat].astype(np.uint8)
    if len(pixels) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    sample = Image.fromarray(pixels.reshape(1, -1, 3), "RGB")
    q = sample.quantize(max_colors * 2, Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.array(q.getpalette()[: max_colors * 2 * 3], dtype=np.float32).reshape(-1, 3)
    counts = np.bincount(np.asarray(q).ravel(), minlength=len(pal)).astype(np.float64)

    # Merge near-duplicates (weighted by how much they cover), biggest first.
    order = np.argsort(counts)[::-1]
    merged, weights = [], []
    for i in order:
        if counts[i] == 0:
            continue
        for j, c in enumerate(merged):
            if np.linalg.norm(c - pal[i]) < _MERGE_DISTANCE:
                w = weights[j] + counts[i]
                merged[j] = (c * weights[j] + pal[i] * counts[i]) / w
                weights[j] = w
                break
        else:
            merged.append(pal[i].copy())
            weights.append(counts[i])
    total = sum(weights)
    keep = [c for c, w in zip(merged, weights) if w / total >= _MIN_SHARE]
    return np.array(keep[:max_colors], dtype=np.float32)


def flatten_colors(img: Image.Image, palette: np.ndarray | None = None) -> Image.Image:
    """Replace every pixel by the closest blend of two palette colors."""
    rgba = img.convert("RGBA")
    if palette is None:
        palette = find_palette(rgba)
    if len(palette) < 2:
        return rgba

    arr = np.asarray(rgba, dtype=np.float32)
    rgb = arr[..., :3].reshape(-1, 3)
    out = np.empty_like(rgb)
    pairs = [(i, j) for i in range(len(palette)) for j in range(i + 1, len(palette))]

    for start in range(0, len(rgb), _CHUNK):
        px = rgb[start:start + _CHUNK]
        # Single palette colors first (t = 0).
        d = ((px[:, None, :] - palette[None, :, :]) ** 2).sum(-1)
        best_err = d.min(1)
        best = palette[d.argmin(1)]
        for i, j in pairs:
            a, b = palette[i], palette[j]
            ab = b - a
            t = np.clip(((px - a) @ ab) / max(float(ab @ ab), 1e-6), 0.0, 1.0)
            proj = a + t[:, None] * ab
            err = ((px - proj) ** 2).sum(-1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best[better] = proj[better]
        out[start:start + _CHUNK] = best

    result = np.dstack([out.reshape(arr.shape[:2] + (3,)), arr[..., 3]])
    return Image.fromarray(np.clip(result + 0.5, 0, 255).astype(np.uint8), "RGBA")
