import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import analyze as an  # noqa: E402
from core.engines import ENGINES  # noqa: E402
from core.export import ICO_SIZES, save  # noqa: E402
from core.imageops import bleed_colors  # noqa: E402
from core.pipeline import Job, run  # noqa: E402
from tests import samples  # noqa: E402


# ---------------------------------------------------------------- classifier

def test_detects_pixel_art():
    a = an.analyze(samples.pixel_sprite())
    assert a.kind == an.PIXEL and a.engine == "pixel"


def test_detects_blown_up_pixel_art():
    big = samples.pixel_sprite().resize((64, 64), Image.Resampling.NEAREST)
    a = an.analyze(big)
    assert a.kind == an.PIXEL and a.native_scale == 4


def test_detects_flat_logo():
    a = an.analyze(samples.flat_logo())
    assert a.kind == an.FLAT, a.stats


def test_detects_shaded_item():
    a = an.analyze(samples.shaded_item())
    assert a.kind == an.SHADED, a.stats


def test_detects_jpeg_damage():
    a = an.analyze(samples.jpeg_damaged(samples.flat_logo(128)), "JPEG")
    assert a.jpeg_damage, a.stats
    # Without the format name (e.g. pasted), the 8x8 block edges must give it away.
    a = an.analyze(samples.jpeg_damaged(samples.shaded_item(128)))
    assert a.jpeg_damage, a.stats


# ---------------------------------------------------------------- helpers

def test_bleed_fills_transparent_pixels_without_touching_alpha():
    img = samples.pixel_sprite()
    out = bleed_colors(img)
    a, b = np.asarray(img), np.asarray(out)
    assert (a[..., 3] == b[..., 3]).all()
    transparent = a[..., 3] == 0
    assert (b[transparent][:, :3].sum(axis=1) > 0).any()  # no longer all black


# ---------------------------------------------------------------- engines

@pytest.mark.parametrize("engine,choice", [
    ("classic", "sharpen"), ("pixel", "scalex"), ("pixel", "nearest"), ("vector", "smooth"),
])
@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_non_ai_engines_exact_scale(engine, choice, scale):
    img = samples.flat_logo(48)
    out = ENGINES[engine].upscale(img, scale, choice)
    assert out.size == (48 * scale, 48 * scale) and out.mode == "RGBA"


def test_pixel_scaler_keeps_palette():
    img = samples.pixel_sprite()
    out = ENGINES["pixel"].upscale(img, 4, "scalex")
    before = {tuple(c) for c in np.asarray(img).reshape(-1, 4)}
    after = {tuple(c) for c in np.asarray(out).reshape(-1, 4)}
    assert after <= before
    nearest = ENGINES["pixel"].upscale(img, 4, "nearest")
    assert not np.array_equal(np.asarray(out), np.asarray(nearest))  # diagonals are smoothed


def test_vectorize_keeps_transparent_background():
    out = ENGINES["vector"].upscale(samples.flat_logo(64), 4, "smooth")
    alpha = np.asarray(out.getchannel("A"))
    assert alpha[0, 0] == 0 and alpha[128, 128] == 255


ai_ok = ENGINES["ai"].ready()   # also False when PyTorch is installed but blocked


@pytest.mark.skipif(not ai_ok, reason="AI engine or models not available")
@pytest.mark.parametrize("model", ["anime6b", "animevideo", "general"])
def test_ai_engine(model):
    out = ENGINES["ai"].upscale(samples.shaded_item(32), 4, model)
    assert out.size == (128, 128)
    alpha = np.asarray(out.getchannel("A"))
    assert alpha[0, 0] < 10 and alpha[70, 64] > 240


@pytest.mark.skipif(not ai_ok, reason="AI engine or models not available")
def test_ai_two_passes_for_8x():
    out = ENGINES["ai"].upscale(samples.flat_logo(24), 8, "animevideo")
    assert out.size == (192, 192)


def test_flatten_removes_fringes_keeps_edge_blends():
    from core.flatten import find_palette, flatten_colors
    red, white = np.array([136, 42, 41]), np.array([253, 253, 253])
    arr = np.zeros((64, 64, 3), dtype=np.float32)
    arr[:, :32], arr[:, 32:] = red, white
    arr[:, 31] = (red + white) / 2                # anti-aliased edge: a real blend
    arr[:, 30] = [150, 80, 140]                   # pink/purple JPEG fringe: not a blend
    img = Image.fromarray(arr.astype(np.uint8), "RGB")
    pal = find_palette(img)
    assert len(pal) == 2
    out = np.asarray(flatten_colors(img, pal), dtype=np.int16)[..., :3]
    assert np.abs(out[0, 31] - (red + white) / 2).max() <= 2     # blend kept
    fringe = out[0, 30]                                           # now on the red-white line
    t = ((fringe - red) @ (white - red)) / ((white - red) @ (white - red))
    assert np.abs(fringe - (red + t * (white - red))).max() <= 2


def test_flat_jpeg_logo_suggests_anime6b_and_flatten():
    a = an.analyze(samples.jpeg_damaged(samples.flat_logo(128)), "JPEG")
    assert a.kind == an.FLAT and a.choice == "anime6b" and a.flatten


# ---------------------------------------------------------------- pipeline + export

def test_pipeline_exact_size_pads_non_square():
    img = samples.flat_logo(64).crop((0, 0, 64, 40))
    res = run(img, Job(engine="classic", mode="size", size=(256, 256)))
    assert res.image.size == (256, 256)
    assert res.image.getpixel((128, 2))[3] == 0  # padded with transparency


def test_pipeline_undoes_nearest_blowup():
    big = samples.pixel_sprite().resize((64, 64), Image.Resampling.NEAREST)
    res = run(big, Job(engine="pixel", choice="scalex", scale=2, native_scale=4))
    assert res.image.size == (128, 128)
    assert "Reduced to native pixel size 16x16 first" in res.notes


def test_pipeline_rejects_huge_output():
    with pytest.raises(ValueError):
        run(samples.flat_logo(64), Job(engine="classic", mode="size", size=(40000, 40000)))


@pytest.mark.parametrize("fmt,ext", [("PNG", ".png"), ("ICO", ".ico"), ("WEBP", ".webp"), ("JPEG", ".jpg")])
def test_export_formats(tmp_path, fmt, ext):
    img = samples.flat_logo(300)
    path = save(img, tmp_path / "out", fmt)
    assert path.suffix == ext and path.stat().st_size > 0
    with Image.open(path) as back:
        if fmt == "ICO":
            assert set(back.info["sizes"]) == {(s, s) for s in ICO_SIZES}
        else:
            assert back.size == (300, 300)
