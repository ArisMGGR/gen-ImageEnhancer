"""Vectorize: trace the image into shapes (vtracer), then render them at the new size.

Gives razor-sharp edges at any size, which suits flat logos and emblems.
Gradients and soft shading are lost, so it is a poor choice for shaded items.
The SVG is rendered with Qt's own SVG renderer; no .svg file is saved.
"""

import numpy as np
import re

from PIL import Image

from core.engines.base import Choice, Engine, Progress, no_progress
from core.imageops import bleed_colors, clean_alpha, has_transparency, lanczos

_TRACE_MIN_SIDE = 384

_PRESETS = {
    # key: (vtracer mode, color_precision, layer_difference, corner_threshold)
    "smooth": ("spline", 6, 16, 60),
    "detailed": ("spline", 7, 8, 45),
    "polygon": ("polygon", 6, 16, 60),
}


def _ensure_qt():
    """QPainter needs a Qt application object; the GUI already has one."""
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None:
        _ensure_qt.app = QGuiApplication([])


def trace(img: Image.Image, preset: str = "smooth", binary: bool = False) -> str:
    import vtracer

    rgba = img.convert("RGBA")
    mode, precision, layer_diff, corner = _PRESETS.get(preset, _PRESETS["smooth"])
    side = max(rgba.size)
    # Ignore specks smaller than ~0.4% of the image: they are anti-aliasing leftovers.
    speckle = max(2, min(24, side // 48))
    config = vtracer.Config(
        clustering="binary" if binary else "color-cluster",
        hierarchical="stacked",      # shapes stacked on each other: no hairline gaps
        mode=mode,
        filter_speckle=speckle,
        color_precision=precision,
        layer_difference=layer_diff,
        corner_threshold=corner,
        length_threshold=4.0,
        splice_threshold=45,
        path_precision=3,
    )
    return config.convert_pixels(rgba.tobytes(), rgba.width, rgba.height)


def _restore_colors(big: Image.Image, src: Image.Image) -> Image.Image:
    """The AI model shifts flat colors by a few levels (a logo's red comes out
    redder). Add back the low-frequency difference to the source, so areas keep
    their exact colors while the AI's sharp edges stay."""
    ref = np.asarray(bleed_colors(src).convert("RGB"), dtype=np.float32)
    back = np.asarray(big.convert("RGB").resize(src.size, Image.Resampling.BOX), dtype=np.float32)
    diff = ref - back
    up = np.dstack([np.asarray(Image.fromarray(diff[..., c], "F").resize(big.size, Image.Resampling.BILINEAR))
                    for c in range(3)])
    rgb = (np.asarray(big.convert("RGB"), dtype=np.float32) + up).round().clip(0, 255).astype(np.uint8)
    out = Image.fromarray(rgb, "RGB").convert("RGBA")
    out.putalpha(big.getchannel("A"))
    return out


def _snap_fills(svg: str, src: Image.Image, max_dist: float = 6.0) -> str:
    """Replace each traced fill color by the nearest color of the source image,
    when one is that close: tracing averages a region, which can be a level off."""
    rgba = np.asarray(src.convert("RGBA"))
    colors = np.unique(rgba[rgba[..., 3] >= 250][:, :3], axis=0).astype(np.float32)
    if len(colors) == 0:
        return svg

    def snap(m):
        c = np.array([int(m.group(1)[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)
        d = np.linalg.norm(colors - c, axis=1)
        i = int(d.argmin())
        if d[i] > max_dist:
            return m.group(0)
        r, g, b = (int(v) for v in colors[i])
        return f'fill="#{r:02X}{g:02X}{b:02X}"'
    return re.sub(r'fill="#([0-9A-Fa-f]{6})"', snap, svg)


def _enlarge_for_tracing(img: Image.Image, progress: Progress) -> Image.Image:
    """Trace a bigger, smoother copy: curves fit far better than on 32-64 px pixels.
    Uses the AI model when available (sharp edges), otherwise Lanczos."""
    side = min(img.size)
    if side >= _TRACE_MIN_SIDE:
        return img
    from core.engines.ai import AIEngine
    from core.engines import ENGINES
    ai: AIEngine = ENGINES["ai"]  # type: ignore[assignment]
    factor = min(16, -(-_TRACE_MIN_SIDE // side))  # ceil
    model = next((m for m in ("anime6b", "animevideo") if ai.model_available(m)), None)
    if model and ai.ready():
        progress(0.05, "Enlarging with AI before tracing")
        return _restore_colors(ai.upscale(img, factor, model), img)
    return lanczos(img, (img.width * factor, img.height * factor))


def _is_translucent(img: Image.Image) -> bool:
    """Does the image have areas (not just edges) that are partly transparent?"""
    alpha = np.asarray(img.getchannel("A"), dtype=np.int16)
    if min(alpha.shape) < 3:
        return False
    # Highest minus lowest alpha of every 3x3 square: large on anti-aliased edges.
    squares = np.lib.stride_tricks.sliding_window_view(alpha, (3, 3))
    spread = squares.max(axis=(2, 3)) - squares.min(axis=(2, 3))
    middle = alpha[1:-1, 1:-1]
    area = int(((spread <= 32) & (middle >= 16) & (middle < 240)).sum())
    return area >= max(4, 0.002 * alpha.size)


def render_svg(svg: str, size: tuple[int, int], view: tuple[int, int]) -> Image.Image:
    """Render SVG text to an RGBA image of `size`; `view` is the traced image size."""
    from PySide6.QtCore import QByteArray, QRectF
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    _ensure_qt()
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    if not renderer.isValid():
        raise RuntimeError("The traced SVG could not be rendered.")
    renderer.setViewBox(QRectF(0, 0, view[0], view[1]))

    w, h = size
    qimg = QImage(w, h, QImage.Format.Format_RGBA8888_Premultiplied)
    qimg.fill(0)
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0, 0, w, h))
    painter.end()

    qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    data = bytes(qimg.constBits())[: qimg.bytesPerLine() * h]
    return Image.frombuffer("RGBA", (w, h), data, "raw", "RGBA", qimg.bytesPerLine(), 1).copy()


class VectorizeEngine(Engine):
    def __init__(self):
        super().__init__(
            key="vector",
            name="Vectorize (sharp shapes)",
            description="Traces the image into vector shapes and redraws them larger. "
                        "Razor-sharp for flat logos; loses gradients.",
            choices=[
                Choice("smooth", "Smooth curves", "Best for logos and emblems"),
                Choice("detailed", "Detailed curves", "Keeps more small color areas"),
                Choice("polygon", "Straight edges", "Keeps corners crisp; good for pixel-art outlines"),
            ],
            choice_label="Style",
        )

    def availability(self) -> tuple[bool, str]:
        try:
            import vtracer  # noqa: F401
            from PySide6 import QtSvg  # noqa: F401
        except ImportError as exc:
            return False, f"Missing package: {exc.name}"
        return True, ""

    def upscale(self, img: Image.Image, scale: int, choice: str = "",
                progress: Progress = no_progress) -> Image.Image:
        w, h = img.size
        out_size = (w * scale, h * scale)
        src = _enlarge_for_tracing(img.convert("RGBA"), progress)

        # Colors: trace a fully opaque copy (transparent areas filled with the
        # edge colors), so semi-transparent outline pixels don't become shapes.
        progress(0.4, "Tracing shapes")
        opaque = bleed_colors(src)
        opaque.putalpha(255)
        svg = _snap_fills(trace(opaque, choice or "smooth"), img)
        out = render_svg(svg, out_size, src.size)

        # Transparency: trace the outline separately as one black/white mask.
        if _is_translucent(img.convert("RGBA")):
            # A black/white mask would make these areas vanish or turn opaque.
            alpha = src.getchannel("A").resize(out_size, Image.Resampling.LANCZOS)
            out.putalpha(clean_alpha(alpha))
        elif has_transparency(src):
            progress(0.7, "Tracing outline")
            mask = src.getchannel("A").point(lambda a: 0 if a >= 128 else 255)
            mask_rgba = Image.merge("RGBA", (mask, mask, mask, Image.new("L", src.size, 255)))
            alpha = render_svg(trace(mask_rgba, choice or "smooth", binary=True), out_size, src.size)
            # Black shapes = inside the icon. Render is black on transparent.
            out.putalpha(alpha.getchannel("A"))
        progress(1.0, "Done")
        return out
