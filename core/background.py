"""Background removal for the enhanced image.

Two methods, picked automatically:

* **Color**: when the image border is one plain color (a logo saved on white,
  an icon on a colored square). Only background connected to the border is
  removed, so same-colored details inside the icon (eyes, highlights, the
  hole in an "O") are kept. Edge pixels get partial transparency and the old
  background tint is un-mixed from them, so the icon sits cleanly on any color.
* **AI**: BiRefNet (ONNX Runtime, GPU when available) for busy backgrounds and
  for images whose border is already transparent.
"""

import importlib.util
import logging
import threading
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from config import settings
from core.engines.base import Progress, no_progress
from core.imageops import bleed_colors, has_transparency
from core.models import CUTOUT_MODEL, is_downloaded, model_path

log = logging.getLogger(__name__)

RING = 2                 # border width (px) inspected to find the background color
PLAIN_SHARE = 0.75       # share of the border that must match one color
MATCH_DIST = 28.0        # RGB distance for a border pixel to "match" that color
AI_SIZE = 1024           # BiRefNet input size
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class Cutout:
    image: Image.Image     # RGBA with the background removed
    method: str            # "color" or "ai"
    note: str              # one line for the status text


@dataclass
class Border:
    plain: bool
    color: tuple[int, int, int] | None   # background color when plain
    tolerance: float                     # color distance still counted as background
    transparent: bool                    # border is mostly transparent already


# ---------------------------------------------------------------- analysis

def _ring_mask(h: int, w: int, width: int = RING) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    width = max(1, min(width, h // 2, w // 2))
    m[:width, :] = m[-width:, :] = True
    m[:, :width] = m[:, -width:] = True
    return m


def inspect_border(img: Image.Image) -> Border:
    """Is the image border one plain color? Which color, and how noisy?"""
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32)
    ring = _ring_mask(*arr.shape[:2])
    alpha = arr[..., 3][ring]
    opaque = alpha >= 250
    if opaque.mean() < 0.5:
        return Border(False, None, 0.0, transparent=True)

    px = arr[..., :3][ring][opaque]
    color = np.median(px, axis=0)
    dist = np.linalg.norm(px - color, axis=1)
    match = dist <= MATCH_DIST
    if match.mean() < PLAIN_SHARE:
        return Border(False, None, 0.0, transparent=False)
    # Clean flat backgrounds get a tight tolerance; JPEG noise widens it.
    tol = float(np.clip(2.5 * np.percentile(dist[match], 95), 10.0, 40.0))
    return Border(True, tuple(int(round(c)) for c in color), tol, transparent=False)


# ---------------------------------------------------------------- color method

def _nearby_alpha(rgb: np.ndarray, bg: np.ndarray, region: np.ndarray, todo: np.ndarray,
                  radius: int, max_off: float) -> np.ndarray:
    """Alpha of the `todo` pixels, measured against the color right next to them.

    For thin outlines and lines whose color differs from the icon's solid parts:
    a pixel is semi-transparent only when a nearby pixel lies further away from
    the background in the same color direction; otherwise it is opaque.
    """
    h, w = region.shape
    ys, xs = np.nonzero(todo)
    diff = rgb[ys, xs] - bg
    alpha = np.ones(len(ys), dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ny, nx = np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)
            other = rgb[ny, nx] - bg
            t = (diff * other).sum(1) / np.maximum((other * other).sum(1), 1e-6)
            off = np.linalg.norm(diff - t[:, None] * other, axis=1)
            ok = ~region[ny, nx] & (off <= max_off) & (t > 0)
            alpha = np.where(ok, np.minimum(alpha, t), alpha)
    return alpha


def remove_by_color(img: Image.Image, color: tuple[int, int, int], tolerance: float) -> Image.Image:
    """Remove the background color connected to the image border, with soft edges."""
    from scipy import ndimage  # not at the top: a blocked scipy must not stop the whole app

    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    rgb, alpha = arr[..., :3], arr[..., 3] / 255.0
    h, w = alpha.shape
    bg = np.array(color, dtype=np.float32)

    # 1. Background region: close to the color (or already transparent) AND
    #    connected to the border. 4-connectivity so it cannot leak through the
    #    diagonal gaps of an anti-aliased outline.
    dist = np.linalg.norm(rgb - bg, axis=2)
    candidate = (dist <= tolerance) | (alpha < 0.02)
    labels, _n = ndimage.label(candidate)
    seeds = np.unique(labels[_ring_mask(h, w, 1) & candidate])
    seeds = seeds[seeds > 0]
    region = np.isin(labels, seeds)
    if not region.any():
        return rgba.copy()

    # 2. Edge band next to the removed area: pixels there are a mix of the icon
    #    color F and the background B. Estimate F from the nearby solid pixels,
    #    then alpha = how far the pixel is from B towards F.
    radius = int(np.clip(round(max(h, w) / 256), 2, 6))
    near = ndimage.binary_dilation(region, structure=np.ones((3, 3), bool), iterations=radius)
    band = near & ~region
    core = ~near
    known = np.dstack([rgb, np.where(core, 255.0, 0.0)]).astype(np.uint8)
    fg = np.asarray(bleed_colors(Image.fromarray(known, "RGBA"), passes=radius + 2),
                    dtype=np.float32)[..., :3]

    d_fb = fg - bg
    denom = np.einsum("ijk,ijk->ij", d_fb, d_fb)
    proj = np.einsum("ijk,ijk->ij", rgb - bg, d_fb) / np.maximum(denom, 1e-6)
    # Foreground almost the same color as the background: keep it opaque.
    a = np.where(denom < tolerance ** 2, 1.0, np.clip(proj, 0.0, 1.0))
    # Not a mix of B and F at all: a thin outline or line in another color.
    off = np.linalg.norm(rgb - bg - a[..., None] * d_fb, axis=2)
    other = band & (denom >= tolerance ** 2) & (proj < 1.0) & (off > max(tolerance, MATCH_DIST))
    if other.any():
        a[other] = _nearby_alpha(rgb, bg, region, other, radius, tolerance)
    a = np.where(a < 0.04, 0.0, a)
    a = np.where(a > 0.96, 1.0, a)

    new_alpha = np.where(region, 0.0, np.where(band, a, 1.0)) * alpha
    # Un-mix the background tint: P = a*C + (1-a)*B  ->  C = B + (P-B)/a
    safe = np.maximum(a, 1e-3)[..., None]
    unmixed = np.clip(bg + (rgb - bg) / safe, 0, 255)
    out_rgb = np.where((band & (a > 0) & (a < 1))[..., None], unmixed, rgb)
    out = np.dstack([out_rgb, new_alpha * 255.0]).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


# ---------------------------------------------------------------- AI method

class _BiRefNet:
    def __init__(self):
        self._session = None
        self._lock = threading.Lock()

    def availability(self) -> tuple[bool, str]:
        if importlib.util.find_spec("onnxruntime") is None:
            return False, "Missing package: onnxruntime-gpu"
        if not is_downloaded(settings.models_dir, CUTOUT_MODEL):
            return False, f"{CUTOUT_MODEL.file} is not downloaded; run Install.bat again"
        return True, ""

    def _load(self):
        if self._session is not None:
            return self._session
        try:
            import torch  # noqa: F401  (ONNX Runtime reuses PyTorch's CUDA / cuDNN DLLs)
        except (ImportError, OSError):  # OSError: e.g. Smart App Control blocked its DLLs
            pass
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if settings.device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        started = time.perf_counter()
        path = model_path(settings.models_dir, CUTOUT_MODEL)
        self._session = ort.InferenceSession(str(path), opts, providers=providers)
        log.info("Loaded %s on %s in %.1f s", path.name, self._session.get_providers()[0],
                 time.perf_counter() - started)
        return self._session

    def device(self) -> str:
        if self._session is None:
            return ""
        return "GPU" if self._session.get_providers()[0] == "CUDAExecutionProvider" else "CPU"

    def mask(self, rgb: Image.Image) -> Image.Image:
        """RGB image -> L mask (255 = keep), same size."""
        with self._lock:
            session = self._load()
            small = rgb.convert("RGB").resize((AI_SIZE, AI_SIZE), Image.Resampling.LANCZOS)
            x = (np.asarray(small, dtype=np.float32) / 255.0 - _MEAN) / _STD
            x = x.transpose(2, 0, 1)[None]
            inp = session.get_inputs()[0].name
            logits = session.run(None, {inp: x})[0][0, 0]
        pred = 1.0 / (1.0 + np.exp(-logits))
        m = Image.fromarray((pred * 255).round().astype(np.uint8), "L")
        return m.resize(rgb.size, Image.Resampling.BICUBIC)


BIREFNET = _BiRefNet()


def remove_by_ai(img: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    old_a = arr[..., 3] / 255.0
    # The network sees RGB only: show transparent areas as white.
    flat = arr[..., :3] * old_a[..., None] + 255.0 * (1 - old_a[..., None])
    mask = np.asarray(BIREFNET.mask(Image.fromarray(flat.round().astype(np.uint8), "RGB")),
                      dtype=np.float32) / 255.0
    a = np.clip(mask, 0, 1) * old_a
    a = np.where(a < 0.03, 0.0, a)
    a = np.where(a > 0.97, 1.0, a)

    # Semi-transparent edge pixels still carry the old background's color:
    # replace it with the color of the nearest solid pixels.
    solid = np.dstack([arr[..., :3], np.where(a >= 0.95, 255.0, 0.0)]).astype(np.uint8)
    fg = np.asarray(bleed_colors(Image.fromarray(solid, "RGBA"), passes=6), dtype=np.float32)[..., :3]
    soft = ((a > 0) & (a < 0.95))[..., None]
    rgb = np.where(soft, fg, arr[..., :3])
    out = np.dstack([rgb, a * 255.0]).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


# ---------------------------------------------------------------- entry point

def ai_available() -> tuple[bool, str]:
    return BIREFNET.availability()


def remove_background(img: Image.Image, progress: Progress = no_progress,
                      content: tuple[int, int, int, int] | None = None) -> Cutout:
    """`content`: the area inside transparent padding (Result.content), if any. The
    padding is left out, or it would hide the real border of the image. Not for an
    image with transparency of its own: its border may be the icon, not a background."""
    inner = img.crop(content) if content is not None else None
    if inner is not None and not has_transparency(inner):
        cut = remove_background(inner, progress)
        canvas = Image.new("RGBA", img.size, (0, 0, 0, 0))
        canvas.paste(cut.image, content[:2])
        cut.image = canvas
        return cut

    started = time.perf_counter()
    progress(0.05, "Checking the background")
    border = inspect_border(img)

    if border.plain:
        progress(0.3, "Removing background by color")
        out = remove_by_color(img, border.color, border.tolerance)
        r, g, b = border.color
        note = f"Background removed by color (#{r:02x}{g:02x}{b:02x})"
        method = "color"
    else:
        ok, why = ai_available()
        if not ok:
            reason = ("the border is already transparent" if border.transparent
                      else "the background is not one plain color")
            raise RuntimeError(f"Cannot remove the background: {reason}, and the AI model "
                               f"is unavailable ({why}).")
        progress(0.2, "Removing background with AI (first time loads the model)")
        out = remove_by_ai(img)
        note = f"Background removed by AI (BiRefNet, {BIREFNET.device()})"
        method = "ai"

    seconds = time.perf_counter() - started
    log.info("%s in %.2f s", note, seconds)
    progress(1.0, "Done")
    return Cutout(out, method, f"{note} in {seconds:.2f} s")
