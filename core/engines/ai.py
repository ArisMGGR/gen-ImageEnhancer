"""AI upscaling with PyTorch + spandrel (Real-ESRGAN family models).

Runs on the NVIDIA GPU (CUDA, half precision) when available, else on the CPU.
Models are loaded once and kept in memory. Large images are processed in
overlapping tiles so they fit in GPU memory.
"""

import importlib.util
import logging
import math
import threading
import time

import numpy as np
from PIL import Image

from config import settings
from core.engines.base import Choice, Engine, Progress, no_progress
from core.imageops import lanczos, merge_alpha, split_alpha
from core.models import MODELS, MODELS_BY_KEY, is_downloaded, model_path

log = logging.getLogger(__name__)

_TILE_OVERLAP = 16


class AIEngine(Engine):
    def __init__(self):
        super().__init__(
            key="ai",
            name="AI upscaler",
            description="Neural network trained on illustrations; adds real detail and "
                        "removes blur and JPEG artifacts.",
            choices=[Choice(m.key, m.name, m.good_for) for m in MODELS],
            choice_label="Model",
        )
        self._cache: dict[str, object] = {}
        self._lock = threading.Lock()
        self._torch_error = ""

    # ------------------------------------------------------------ environment

    def _torch(self):
        try:
            import torch
        except (ImportError, OSError) as exc:  # OSError: e.g. Smart App Control blocked its DLLs
            self._torch_error = str(exc) or exc.__class__.__name__
            raise
        return torch

    def ready(self) -> bool:
        """Like availability(), but also imports PyTorch (slow: call from a worker thread)."""
        if not self.availability()[0]:
            return False
        try:
            self._torch()
        except (ImportError, OSError):
            return False
        return True

    def device_name(self) -> str:
        try:
            torch = self._torch()
        except (ImportError, OSError):
            return "unavailable"
        if self._device() == "cuda":
            return torch.cuda.get_device_name(0)
        return "CPU"

    def _device(self) -> str:
        torch = self._torch()
        if settings.device == "cpu":
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def availability(self) -> tuple[bool, str]:
        # find_spec instead of import: importing torch takes seconds, and this
        # is called from the GUI thread.
        for pkg in ("torch", "spandrel"):
            if importlib.util.find_spec(pkg) is None:
                return False, f"Missing package: {pkg}"
        if self._torch_error:
            return False, f"PyTorch could not be loaded: {self._torch_error}"
        if not any(is_downloaded(settings.models_dir, m) for m in MODELS):
            return False, "No AI models downloaded; run Install.bat again"
        return True, ""

    def model_available(self, key: str) -> bool:
        info = MODELS_BY_KEY.get(key)
        return info is not None and is_downloaded(settings.models_dir, info)

    # ------------------------------------------------------------ model loading

    def _load(self, key: str):
        self._torch()  # import PyTorch first, so a blocked import is cached for availability()
        from spandrel import ImageModelDescriptor, ModelLoader

        if key in self._cache:
            return self._cache[key]
        info = MODELS_BY_KEY[key]
        path = model_path(settings.models_dir, info)
        if not path.is_file():
            raise FileNotFoundError(f"Model file {path.name} is missing; run Install.bat again.")

        device = self._device()
        started = time.perf_counter()
        model = ModelLoader(device=device).load_from_file(str(path))
        if not isinstance(model, ImageModelDescriptor):
            raise RuntimeError(f"{path.name} is not an image upscaling model.")
        model.eval()
        if device == "cuda" and settings.use_fp16 and model.supports_half:
            model.half()
        log.info("Loaded %s (%s, x%d) on %s in %.1f s", path.name, model.architecture.name,
                 model.scale, device, time.perf_counter() - started)
        self._cache[key] = model
        return model

    # ------------------------------------------------------------ inference

    def _infer(self, model, rgb: Image.Image, tile: int) -> Image.Image:
        torch = self._torch()
        device = self._device()
        dtype = torch.float16 if (device == "cuda" and settings.use_fp16 and model.supports_half) else torch.float32

        arr = np.asarray(rgb.convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
        s = model.scale
        _, _, h, w = x.shape

        with torch.inference_mode():
            if tile <= 0 or (h <= tile and w <= tile):
                y = model(x)
            else:
                y = torch.zeros((1, 3, h * s, w * s), device=device, dtype=dtype)
                for y0 in range(0, h, tile):
                    for x0 in range(0, w, tile):
                        y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                        ya, xa = max(y0 - _TILE_OVERLAP, 0), max(x0 - _TILE_OVERLAP, 0)
                        yb, xb = min(y1 + _TILE_OVERLAP, h), min(x1 + _TILE_OVERLAP, w)
                        part = model(x[:, :, ya:yb, xa:xb])
                        oy, ox = (y0 - ya) * s, (x0 - xa) * s
                        y[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = \
                            part[:, :, oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s]
            out = y.float().clamp_(0, 1).mul_(255).round_().byte()
            out = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(out, "RGB")

    def _infer_safe(self, model, rgb: Image.Image) -> Image.Image:
        """Run inference; on GPU out-of-memory, retry with smaller tiles."""
        torch = self._torch()
        tile = settings.tile_size
        while True:
            try:
                return self._infer(model, rgb, tile)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                tile = (min(rgb.size) // 2) if tile <= 0 else tile // 2
                if tile < 64:
                    raise
                log.warning("GPU out of memory; retrying with %d px tiles", tile)

    def _one_pass(self, model, img: Image.Image) -> Image.Image:
        rgb, alpha = split_alpha(img)
        out_rgb = self._infer_safe(model, rgb)
        out_alpha = None
        if alpha is not None:
            # The alpha mask goes through the same network as a grey image, which
            # keeps the outline as sharp as the colors.
            out_alpha = self._infer_safe(model, alpha.convert("RGB")).convert("L")
        return merge_alpha(out_rgb, out_alpha)

    def upscale(self, img: Image.Image, scale: int, choice: str = "",
                progress: Progress = no_progress) -> Image.Image:
        key = choice if choice in MODELS_BY_KEY else MODELS[0].key
        if not self.model_available(key):
            downloaded = [m.key for m in MODELS if self.model_available(m.key)]
            if not downloaded:
                raise FileNotFoundError("No AI models found in models/. Run Install.bat again.")
            key = downloaded[0]

        with self._lock:
            progress(0.05, "Loading AI model")
            model = self._load(key)
            passes = max(1, math.ceil(math.log(scale, model.scale) - 1e-9))
            out = img.convert("RGBA")
            for n in range(passes):
                progress(0.1 + 0.8 * n / passes, f"AI pass {n + 1}/{passes} on {self.device_name()}")
                out = self._one_pass(model, out)
            w, h = img.size
            if out.size != (w * scale, h * scale):
                out = lanczos(out, (w * scale, h * scale))
            progress(1.0, "Done")
            return out

    def cleanup(self, img: Image.Image, progress: Progress = no_progress) -> Image.Image:
        """Remove JPEG artifacts without changing the size: upscale x4, then
        downscale back. The network was trained to undo compression damage."""
        key = "anime6b" if self.model_available("anime6b") else next(
            (m.key for m in MODELS if self.model_available(m.key)), None)
        if key is None:
            raise FileNotFoundError("No AI model available for cleanup.")
        with self._lock:
            progress(0.05, "Cleaning JPEG artifacts")
            model = self._load(key)
            big = self._one_pass(model, img.convert("RGBA"))
        return lanczos(big, img.size)
