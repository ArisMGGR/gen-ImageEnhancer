"""Small image helpers shared by the engines and the pipeline."""

import numpy as np
from PIL import Image, ImageFilter


def to_rgba(img: Image.Image) -> Image.Image:
    """Any Pillow image -> 8-bit RGBA (palette transparency included)."""
    if img.mode == "RGBA":
        return img.copy()
    if img.mode in ("P", "PA") or "transparency" in img.info:
        return img.convert("RGBA")
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        img = Image.fromarray((np.clip(arr, 0, 65535) / 65535 * 255).round().astype(np.uint8))
    elif img.mode == "F":   # floating point: 0.0 = black, 1.0 = white
        arr = np.asarray(img, dtype=np.float64)
        img = Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8))
    return img.convert("RGBA")


def has_transparency(img: Image.Image) -> bool:
    if img.mode != "RGBA":
        return False
    return img.getchannel("A").getextrema()[0] < 255


def bleed_colors(img: Image.Image, passes: int = 16) -> Image.Image:
    """Fill fully transparent pixels with the colors of their opaque neighbours.

    Upscalers look at RGB only. Transparent pixels are often black, which would
    bleed into the edges of the icon as a dark halo. Spreading the edge colors
    outward first keeps the outline clean. Alpha is left unchanged.
    """
    arr = np.asarray(img, dtype=np.float32).copy()
    rgb, alpha = arr[..., :3], arr[..., 3]
    known = alpha > 0
    if known.all() or not known.any():
        return img.copy()

    rgb = rgb * known[..., None]
    for _ in range(passes):
        if known.all():
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            k = np.roll(known, (dy, dx), axis=(0, 1))
            acc += np.roll(rgb, (dy, dx), axis=(0, 1)) * k[..., None]
            cnt += k
        grow = (~known) & (cnt > 0)
        rgb[grow] = acc[grow] / cnt[grow][:, None]
        known = known | grow

    # Whatever is still unknown (far from any pixel) gets the average color.
    if not known.all():
        rgb[~known] = rgb[known].mean(axis=0)
    out = np.dstack([rgb, alpha]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def clean_alpha(alpha: Image.Image) -> Image.Image:
    """Snap almost-transparent / almost-opaque alpha values after upscaling."""
    arr = np.asarray(alpha, dtype=np.int16)
    arr = np.where(arr < 8, 0, arr)
    arr = np.where(arr > 247, 255, arr)
    return Image.fromarray(arr.astype(np.uint8), "L")


def lanczos(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """High-quality resize that does not darken transparent edges."""
    if img.size == size:
        return img.copy()
    if img.mode == "RGBA" and has_transparency(img):
        # Resize premultiplied, then un-premultiply.
        pre = img.convert("RGBa").resize(size, Image.Resampling.LANCZOS)
        return pre.convert("RGBA")
    return img.resize(size, Image.Resampling.LANCZOS)


def unsharp(img: Image.Image, radius: float = 1.2, percent: int = 80) -> Image.Image:
    rgb = img.convert("RGB").filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=2))
    if img.mode == "RGBA":
        rgb.putalpha(img.getchannel("A"))
    return rgb


def split_alpha(img: Image.Image) -> tuple[Image.Image, Image.Image | None]:
    """RGBA -> (RGB with bled colors, alpha) ; alpha is None when fully opaque."""
    if not has_transparency(img):
        return img.convert("RGB"), None
    bled = bleed_colors(img)
    return bled.convert("RGB"), img.getchannel("A")


def merge_alpha(rgb: Image.Image, alpha: Image.Image | None) -> Image.Image:
    out = rgb.convert("RGBA")
    if alpha is not None:
        if alpha.size != rgb.size:
            alpha = alpha.resize(rgb.size, Image.Resampling.LANCZOS)
        out.putalpha(clean_alpha(alpha))
    return out


def fit_to_box(img: Image.Image, size: tuple[int, int], nearest: bool = False) -> Image.Image:
    """Resize to fit inside size keeping aspect ratio, pad with transparency."""
    tw, th = size
    w, h = img.size
    ratio = min(tw / w, th / h)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    if nearest:
        resized = img.resize((nw, nh), Image.Resampling.NEAREST)
    else:
        resized = lanczos(img.convert("RGBA"), (nw, nh))
    if (nw, nh) == (tw, th):
        return resized.convert("RGBA")
    canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    canvas.paste(resized.convert("RGBA"), ((tw - nw) // 2, (th - nh) // 2))
    return canvas
