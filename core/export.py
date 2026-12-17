"""Save the result as PNG, multi-size Windows .ico, WebP or JPG."""

from pathlib import Path

from PIL import Image

from core.imageops import fit_to_box, lanczos

FORMATS = {
    # key: (label, extension)
    "PNG": ("PNG (lossless, transparent)", ".png"),
    "ICO": ("Windows icon .ico (16-256 px)", ".ico"),
    "WEBP": ("WebP (lossless, transparent)", ".webp"),
    "JPEG": ("JPG (no transparency)", ".jpg"),
}

ICO_SIZES = [16, 24, 32, 48, 64, 128, 256]

# Suffixes that are replaced by the chosen format's; any other suffix (a dot in
# the name, e.g. "logo.v2") is kept and the extension appended.
_IMAGE_SUFFIXES = {".png", ".ico", ".webp", ".jpg", ".jpeg", ".bmp", ".gif", ".tga", ".tif", ".tiff"}


def _ico_frames(img: Image.Image) -> list[Image.Image]:
    square = fit_to_box(img.convert("RGBA"), (max(img.size),) * 2)
    return [lanczos(square, (s, s)) if square.width != s else square for s in ICO_SIZES]


def save(img: Image.Image, path: str | Path, fmt: str, jpg_background=(255, 255, 255),
         jpg_quality: int = 95) -> Path:
    path = Path(path)
    fmt = fmt.upper()
    ext = FORMATS[fmt][1]
    if path.suffix.lower() not in (ext, ".jpeg" if fmt == "JPEG" else ext):
        if path.suffix.lower() in _IMAGE_SUFFIXES:
            path = path.with_suffix(ext)
        else:
            path = path.with_name(path.name + ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = img.convert("RGBA")

    if fmt == "PNG":
        img.save(path, "PNG", optimize=True)
    elif fmt == "WEBP":
        img.save(path, "WEBP", lossless=True, quality=100, method=6)
    elif fmt == "JPEG":
        flat = Image.new("RGB", img.size, jpg_background)
        flat.paste(img, mask=img.getchannel("A"))
        flat.save(path, "JPEG", quality=jpg_quality, subsampling=0, optimize=True)
    elif fmt == "ICO":
        frames = _ico_frames(img)
        largest = frames[-1]
        largest.save(path, "ICO", sizes=[f.size for f in frames], append_images=frames[:-1])
    else:
        raise ValueError(f"Unknown format {fmt}")
    return path
