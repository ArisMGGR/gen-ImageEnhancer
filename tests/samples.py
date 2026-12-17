"""Synthetic test icons of each kind (no files needed)."""

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def pixel_sprite() -> Image.Image:
    """16x16 sword-like sprite, 5 colors, transparent background."""
    rows = [
        "..............KK",
        ".............KWK",
        "............KWGK",
        "...........KWGK.",
        "..........KWGK..",
        ".........KWGK...",
        "..KK....KWGK....",
        "..KYK..KWGK.....",
        "...KYKKWGK......",
        "....KYKGK.......",
        "....KKYK........",
        "...KBBKYK.......",
        "..KBBK.KYK......",
        ".KBBK...KK......",
        ".KKK............",
        "................",
    ]
    pal = {".": (0, 0, 0, 0), "K": (20, 20, 30, 255), "W": (240, 240, 250, 255),
           "G": (150, 160, 180, 255), "Y": (220, 180, 40, 255), "B": (120, 60, 30, 255)}
    arr = np.array([[pal[c] for c in r] for r in rows], dtype=np.uint8)
    return Image.fromarray(arr, "RGBA")


def flat_logo(size: int = 96) -> Image.Image:
    """Flat emblem: red circle, white star-ish square, anti-aliased (drawn at 4x, reduced)."""
    big = Image.new("RGBA", (size * 4, size * 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    s = size * 4
    d.ellipse((s * 0.06, s * 0.06, s * 0.94, s * 0.94), fill=(211, 47, 47, 255))
    d.polygon([(s * 0.5, s * 0.2), (s * 0.78, s * 0.5), (s * 0.5, s * 0.8), (s * 0.22, s * 0.5)],
              fill=(250, 250, 250, 255))
    d.ellipse((s * 0.42, s * 0.42, s * 0.58, s * 0.58), fill=(30, 30, 30, 255))
    return big.resize((size, size), Image.Resampling.LANCZOS)


def shaded_item(size: int = 64) -> Image.Image:
    """Potion-like item with a radial gradient and soft highlight."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy, r = size * 0.5, size * 0.58, size * 0.38
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / r
    inside = np.clip((1 - dist) * r, 0, 1)
    shade = np.clip(1.15 - dist, 0, 1)
    hl = np.exp(-(((x - cx * 0.8) ** 2 + (y - cy * 0.75) ** 2) / (size * 0.9)))
    rgb = np.stack([60 + 150 * shade + 60 * hl, 20 + 60 * shade + 80 * hl, 120 + 120 * shade + 60 * hl], -1)
    arr = np.dstack([np.clip(rgb, 0, 255), inside * 255]).astype(np.uint8)
    img = Image.fromarray(arr, "RGBA")
    return img.filter(ImageFilter.SMOOTH)


def jpeg_damaged(img: Image.Image, quality: int = 25) -> Image.Image:
    buf = io.BytesIO()
    flat = Image.new("RGB", img.size, (255, 255, 255))
    flat.paste(img, mask=img.getchannel("A"))
    flat.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")
