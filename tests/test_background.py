import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import background as bgm  # noqa: E402
from core.export import save  # noqa: E402
from tests import samples  # noqa: E402


def on_color(img: Image.Image, color=(255, 255, 255)) -> Image.Image:
    """Flatten a transparent sample onto a solid background (like a logo saved as JPG)."""
    flat = Image.new("RGBA", img.size, color + (255,))
    flat.alpha_composite(img.convert("RGBA"))
    return flat


def ring_with_hole(size=128) -> Image.Image:
    """Red ring on white with an enclosed white center, anti-aliased."""
    big = Image.new("RGB", (size * 4, size * 4), "white")
    d = ImageDraw.Draw(big)
    s = size * 4
    d.ellipse((s * 0.12, s * 0.12, s * 0.88, s * 0.88), fill=(200, 30, 30))
    d.ellipse((s * 0.38, s * 0.38, s * 0.62, s * 0.62), fill="white")
    return big.resize((size, size), Image.Resampling.LANCZOS).convert("RGBA")


def test_plain_border_detected():
    b = bgm.inspect_border(on_color(samples.flat_logo(), (40, 90, 200)))
    assert b.plain and not b.transparent
    assert max(abs(c - t) for c, t in zip(b.color, (40, 90, 200))) <= 2


def test_busy_border_is_not_plain():
    rng = np.random.default_rng(1)
    noisy = Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).convert("RGBA")
    b = bgm.inspect_border(noisy)
    assert not b.plain and not b.transparent


def test_transparent_border_detected():
    b = bgm.inspect_border(samples.flat_logo())
    assert b.transparent and not b.plain


def test_color_removal_keeps_inner_hole_and_cleans_edges():
    cut = bgm.remove_background(ring_with_hole())
    assert cut.method == "color"
    a = np.asarray(cut.image)
    assert a[0, 0, 3] == 0                 # outside: removed
    assert a[64, 64, 3] == 255             # enclosed white center: kept
    assert a[64, 30, 3] == 255             # the ring itself: kept
    soft = (a[..., 3] > 0) & (a[..., 3] < 255)
    assert soft.sum() > 50                 # smooth, anti-aliased edges
    # Edge pixels no longer carry the white background tint.
    assert a[soft][:, 1].mean() < 60 and a[soft][:, 0].mean() > 170


def test_color_removal_handles_jpeg_noise():
    noisy = samples.jpeg_damaged(on_color(samples.flat_logo(96)), quality=40)
    cut = bgm.remove_background(noisy)
    a = np.asarray(cut.image)
    assert cut.method == "color"
    border = np.concatenate([a[:3].reshape(-1, 4), a[-3:].reshape(-1, 4)])
    assert (border[:, 3] == 0).mean() > 0.97
    assert a[48, 20, 3] == 255             # red disc kept


def test_pixel_art_edges_stay_hard():
    sprite = on_color(samples.pixel_sprite(), (0, 255, 0)).resize((64, 64), Image.Resampling.NEAREST)
    a = np.asarray(bgm.remove_background(sprite).image)
    alpha = a[..., 3]
    assert ((alpha > 0) & (alpha < 255)).mean() < 0.02
    assert (alpha == 0).any() and (alpha == 255).any()


def test_save_jpg_of_cutout_has_white_background(tmp_path):
    cut = bgm.remove_background(ring_with_hole()).image
    out = save(cut, tmp_path / "x.jpg", "JPEG")
    px = Image.open(out).convert("RGB").getpixel((0, 0))
    assert min(px) > 245


@pytest.mark.skipif(not bgm.ai_available()[0], reason="BiRefNet model or onnxruntime missing")
def test_ai_removal_on_busy_background():
    rng = np.random.default_rng(0)
    img = Image.fromarray((rng.random((256, 256, 3)) * 255).astype(np.uint8)).convert("RGBA")
    ImageDraw.Draw(img).ellipse((64, 64, 192, 192), fill=(30, 120, 220, 255))
    cut = bgm.remove_background(img)
    a = np.asarray(cut.image)
    assert cut.method == "ai"
    assert a[5, 5, 3] == 0 and a[128, 128, 3] == 255


def test_no_ai_and_busy_background_raises(monkeypatch):
    monkeypatch.setattr(bgm, "ai_available", lambda: (False, "test"))
    rng = np.random.default_rng(2)
    img = Image.fromarray((rng.random((32, 32, 3)) * 255).astype(np.uint8)).convert("RGBA")
    with pytest.raises(RuntimeError, match="not one plain color"):
        bgm.remove_background(img)
