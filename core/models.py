"""AI model registry and downloader.

Standard library only: setup_wizard.py imports this before the venv's
packages are importable, to download the models during installation.
"""

import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases/download"


@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str          # shown in the GUI
    file: str          # file name inside models/
    url: str
    sha256: str
    scale: int         # native upscale factor of the network
    good_for: str      # short hint shown in the GUI


MODELS = [
    ModelInfo(
        key="anime6b",
        name="Real-ESRGAN Anime 6B (x4)",
        file="RealESRGAN_x4plus_anime_6B.pth",
        url=f"{_RELEASES}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        sha256="f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
        scale=4,
        good_for="Shaded items and illustrations; also cleans JPEG artifacts",
    ),
    ModelInfo(
        key="animevideo",
        name="Real-ESRGAN AnimeVideo v3 (x4, fast)",
        file="realesr-animevideov3.pth",
        url=f"{_RELEASES}/v0.2.5.0/realesr-animevideov3.pth",
        sha256="b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        scale=4,
        good_for="Flat icons and logos with clean lines; very fast",
    ),
    ModelInfo(
        key="general",
        name="Real-ESRGAN General v3 (x4)",
        file="realesr-general-x4v3.pth",
        url=f"{_RELEASES}/v0.2.5.0/realesr-general-x4v3.pth",
        sha256="8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        scale=4,
        good_for="Noisy or textured items that look odd with the anime models",
    ),
]

MODELS_BY_KEY = {m.key: m for m in MODELS}

# Background removal (not an upscaler): BiRefNet, exported to ONNX by its author.
CUTOUT_MODEL = ModelInfo(
    key="birefnet",
    name="BiRefNet general",
    file="BiRefNet-general-epoch_244.onnx",
    url="https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-epoch_244.onnx",
    sha256="58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c",
    scale=1,
    good_for="Cuts the subject out of busy backgrounds",
)

ALL_DOWNLOADS = MODELS + [CUTOUT_MODEL]


def model_path(models_dir: Path, info: ModelInfo) -> Path:
    return Path(models_dir) / info.file


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_downloaded(models_dir: Path, info: ModelInfo) -> bool:
    return model_path(models_dir, info).is_file()


def download(models_dir: Path, info: ModelInfo, say=print) -> None:
    """Download one model into models_dir and verify its SHA-256 hash."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    target = model_path(models_dir, info)
    if target.is_file():
        if not info.sha256 or sha256_of(target) == info.sha256:
            say(f"  {info.file}: already downloaded")
            return
        say(f"  {info.file}: hash mismatch, downloading again")

    part = target.with_suffix(target.suffix + ".part")
    say(f"  {info.file}: downloading ...")
    request = urllib.request.Request(info.url, headers={"User-Agent": "gen-ImageEnhancer-setup"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done, shown = 0, 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            # Big files (the ~1 GB cut-out model) report progress every 10 %.
            if total > 100_000_000 and done * 10 // total > shown:
                shown = done * 10 // total
                say(f"    {shown * 10}% of {total / 1e6:.0f} MB")

    if info.sha256:
        actual = sha256_of(part)
        if actual != info.sha256:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{info.file}: SHA-256 mismatch (got {actual}); the download was discarded.")
    part.replace(target)
    say(f"  {info.file}: OK ({target.stat().st_size / 1e6:.0f} MB)")


def download_all(models_dir: Path, say=print) -> list[str]:
    """Download every model; return a list of error messages (empty if all OK)."""
    errors = []
    for info in ALL_DOWNLOADS:
        try:
            download(models_dir, info, say)
        except Exception as exc:  # keep going with the other models
            errors.append(f"{info.file}: {exc}")
    return errors


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    problems = download_all(root / "models")
    for p in problems:
        print(p)
    sys.exit(1 if problems else 0)
