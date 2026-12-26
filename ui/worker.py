"""Background threads so the window never freezes."""

import logging

from PySide6.QtCore import QThread, Signal

from core import background, pipeline

log = logging.getLogger(__name__)


class EnhanceWorker(QThread):
    progress = Signal(float, str)
    succeeded = Signal(object)    # pipeline.Result
    failed = Signal(str)

    def __init__(self, image, job: pipeline.Job, remove_background: bool = False, parent=None):
        super().__init__(parent)
        self.image = image
        self.job = job
        self.remove_background = remove_background

    def run(self):
        report = lambda f, m="": self.progress.emit(f, m)  # noqa: E731
        try:
            result = pipeline.run(self.image, self.job, report)
        except Exception as exc:
            log.exception("Enhance failed")
            self.failed.emit(str(exc) or exc.__class__.__name__)
            return
        if self.remove_background:
            # A failed removal still shows the enhanced image.
            try:
                result.cutout = background.remove_background(result.image, report, result.content)
            except Exception as exc:
                log.exception("Background removal failed")
                result.notes.append(f"Background removal failed: {exc}")
        self.succeeded.emit(result)


class BackgroundWorker(QThread):
    """Removes the background of an already enhanced image."""
    progress = Signal(float, str)
    succeeded = Signal(object)    # background.Cutout
    failed = Signal(str)

    def __init__(self, image, content=None, parent=None):
        super().__init__(parent)
        self.image = image
        self.content = content    # Result.content

    def run(self):
        try:
            cut = background.remove_background(self.image, lambda f, m="": self.progress.emit(f, m),
                                               self.content)
        except Exception as exc:
            log.exception("Background removal failed")
            self.failed.emit(str(exc) or exc.__class__.__name__)
        else:
            self.succeeded.emit(cut)


class WarmupWorker(QThread):
    """Imports PyTorch in the background at startup and reports the device."""
    ready = Signal(str)

    def run(self):
        try:
            from core.engines import ENGINES
            ai = ENGINES["ai"]
            ok, why = ai.availability()
            text = f"AI: {ai.device_name()}" if ok else f"AI unavailable: {why}"
            if ok and ai.device_name() == "CPU":
                text += " (no CUDA GPU found; AI runs slower)"
        except Exception as exc:  # never let the warm-up crash the app
            log.exception("AI warm-up failed")
            text = f"AI unavailable: {exc}"
        log.info(text)
        self.ready.emit(text)
