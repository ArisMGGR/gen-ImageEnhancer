"""All settings, read from conf.env in one place."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONF_FILE = ROOT / "conf.env"

APP_NAME = "gen-ImageEnhancer"
APP_ID = "gen-ImageEnhancer.App"  # same as SHORTCUT_APP_ID in setup_wizard.py


def _bool(value: str, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _int(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    device: str = "auto"          # auto | cuda | cpu
    use_fp16: bool = True
    tile_size: int = 512          # 0 = no tiling
    models_dir: Path = ROOT / "models"
    default_output_dir: str = ""
    default_scale: int = 4


def _decode(raw: bytes) -> str:
    """conf.env may be edited by hand: UTF-8, else Notepad's UTF-16 or ANSI."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")   # -sig: a BOM must not become part of the first key
    except UnicodeDecodeError:
        return raw.decode("mbcs" if os.name == "nt" else "latin-1", errors="replace")


def read_conf(path: Path) -> dict[str, str]:
    """KEY=value lines; one pair of surrounding quotes is removed, nothing else
    (no escapes: Windows paths stay literal). Same rules as read_conf in setup_wizard.py."""
    values = {}
    if path.exists():
        for line in _decode(path.read_bytes()).splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                if not key.strip():   # "=value": no key, and an empty name is illegal in os.environ
                    continue
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                values[key.strip()] = value
    return values


def load_settings() -> Settings:
    # Environment variables win over conf.env, as before.
    for key, value in read_conf(CONF_FILE).items():
        os.environ.setdefault(key, value)

    models = Path(os.getenv("MODELS_DIR", "models") or "models")
    if not models.is_absolute():
        models = ROOT / models

    device = (os.getenv("DEVICE", "auto") or "auto").strip().lower()
    if device not in ("auto", "cuda", "cpu"):
        device = "auto"

    return Settings(
        device=device,
        use_fp16=_bool(os.getenv("USE_FP16"), True),
        tile_size=max(0, _int(os.getenv("TILE_SIZE"), 512)),
        models_dir=models,
        default_output_dir=(os.getenv("DEFAULT_OUTPUT_DIR") or "").strip(),
        default_scale=min(8, max(2, _int(os.getenv("DEFAULT_SCALE"), 4))),
    )


settings = load_settings()
