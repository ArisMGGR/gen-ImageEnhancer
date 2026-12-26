"""Main window: toolbar, before/after view, settings panel, status bar."""

import logging
from contextlib import contextmanager
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QActionGroup, QIcon, QImage, QKeySequence
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QScrollArea, QToolBar, QWidget)

from config import APP_NAME, ROOT, settings
from core.analyze import analyze
from core.export import FORMATS, output_path, save
from core.pipeline import Result, load_image
from ui.compare_view import SIDE_BY_SIDE, SLIDER, CompareView
from ui.settings_panel import SettingsPanel
from ui.worker import BackgroundWorker, EnhanceWorker, WarmupWorker

log = logging.getLogger(__name__)

OPEN_FILTER = "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif *.ico *.tga *.tif *.tiff);;All files (*)"


def pil_to_qimage(img: Image.Image) -> QImage:
    rgba = img.convert("RGBA")
    data = rgba.tobytes()
    return QImage(data, rgba.width, rgba.height, rgba.width * 4, QImage.Format.Format_RGBA8888).copy()


def qimage_to_pil(qimg: QImage) -> Image.Image:
    qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h, bpl = qimg.width(), qimg.height(), qimg.bytesPerLine()
    return Image.frombuffer("RGBA", (w, h), bytes(qimg.constBits())[: bpl * h], "raw", "RGBA", bpl, 1).copy()


@contextmanager
def wait_cursor():
    """Busy mouse cursor: opening a very large image takes seconds."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        icon = ROOT / "assets" / "app.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1280, 800)
        self.setAcceptDrops(True)

        self.prefs = QSettings("ArisMGGR", APP_NAME)
        self.source: Image.Image | None = None
        self.source_path: Path | None = None
        self.result: Result | None = None
        self.worker: EnhanceWorker | BackgroundWorker | None = None
        self._stale = False
        self._job_engine = ""     # engine and describe_job() of the running job ...
        self._job_name = ""
        self._result_name = ""    # ... and of the job that made self.result

        # ---- central area
        central = QWidget()
        central.setObjectName("central")
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.view = CompareView()
        self.panel = SettingsPanel()
        scroll = QScrollArea()
        scroll.setWidget(self.panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(self.panel.width() + 10)
        row.addWidget(self.view, 1)
        row.addWidget(scroll)
        self.setCentralWidget(central)

        self._build_toolbar()

        # ---- status bar
        self.device_label = QLabel("AI: starting ...")
        self.zoom_label = QLabel("")
        self.statusBar().addWidget(self.device_label, 1)
        self.statusBar().addPermanentWidget(self.zoom_label)

        # ---- wiring
        self.panel.enhanceRequested.connect(self.enhance)
        self.panel.saveRequested.connect(self.save_as)
        self.panel.settingsChanged.connect(self._settings_changed)
        self.panel.backgroundToggled.connect(self._background_toggled)
        self.view.zoomChanged.connect(lambda z: self.zoom_label.setText(f"Zoom {z * 100:.0f}%"))

        fmt = self.prefs.value("format", "PNG")
        if fmt in FORMATS:
            self.panel.set_output_format(fmt)
        mode = self.prefs.value("view_mode", SLIDER)
        (self.act_side if mode == SIDE_BY_SIDE else self.act_slider).trigger()

        self.warmup = WarmupWorker(self)
        self.warmup.ready.connect(self._warmed_up)
        self.warmup.start()

    def _warmed_up(self, text: str):
        self.device_label.setText(text)
        if not (self.worker and self.worker.isRunning()):   # else _set_idle does it
            self.panel.refresh_engines()

    # ------------------------------------------------------------ toolbar

    def _action(self, text, slot, shortcut=None, tip=None, checkable=False):
        act = QAction(text, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        act.setToolTip(f"{tip or text}" + (f"  ({QKeySequence(shortcut).toString()})" if shortcut else ""))
        act.setCheckable(checkable)
        act.triggered.connect(slot)
        self.addAction(act)
        return act

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(tb)

        tb.addAction(self._action("Open...", self.open_dialog, QKeySequence.StandardKey.Open, "Open an image"))
        tb.addAction(self._action("Paste", self.paste, QKeySequence.StandardKey.Paste, "Paste an image"))
        self.act_save = self._action("Save as...", self.save_as, QKeySequence.StandardKey.Save, "Save the result")
        tb.addAction(self.act_save)
        tb.addSeparator()

        group = QActionGroup(self)
        self.act_slider = self._action("Slider", lambda: self._set_mode(SLIDER),
                                       tip="Before/after with a draggable divider", checkable=True)
        self.act_side = self._action("Side by side", lambda: self._set_mode(SIDE_BY_SIDE),
                                     tip="Before and after next to each other", checkable=True)
        for a in (self.act_slider, self.act_side):
            group.addAction(a)
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self._action("Fit", self.view.fit, "F", "Fit to window (or double-click)"))
        tb.addAction(self._action("1:1", self.view.actual_size, "1", "Actual pixels"))
        tb.addAction(self._action("Zoom +", lambda: self.view.zoom_by(1.25), QKeySequence.StandardKey.ZoomIn))
        tb.addAction(self._action("Zoom -", lambda: self.view.zoom_by(0.8), QKeySequence.StandardKey.ZoomOut))
        self._action("Enhance", self.enhance, "Ctrl+E")
        self._action("Enhance", self.enhance, "Ctrl+Return")
        self._action("Remove background", self._toggle_background, "Ctrl+B")
        self.act_save.setEnabled(False)

    def _set_mode(self, mode):
        self.view.set_mode(mode)
        self.prefs.setValue("view_mode", mode)

    # ------------------------------------------------------------ loading

    def open_dialog(self):
        start = self.prefs.value("open_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open image", start, OPEN_FILTER)
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path):
        try:
            with wait_cursor():
                img, fmt = load_image(path)
        except Exception as exc:
            log.exception("Could not open %s", path)
            QMessageBox.warning(self, APP_NAME, f"Could not open {path.name}:\n{exc}")
            return
        self.prefs.setValue("open_dir", str(path.parent))
        self._set_source(img, path.name, fmt, path)

    def paste(self):
        qimg = QApplication.clipboard().image()
        if qimg.isNull():
            urls = QApplication.clipboard().mimeData().urls()
            if urls and urls[0].isLocalFile():
                self.open_path(Path(urls[0].toLocalFile()))
            else:
                self.panel.set_status("The clipboard holds no image.", error=True)
            return
        self._set_source(qimage_to_pil(qimg), "Pasted image", "", None)

    def _set_source(self, img: Image.Image, name: str, fmt: str, path: Path | None):
        if self.worker and self.worker.isRunning():
            self.panel.set_status("Wait for the current job to finish.", error=True)
            return
        self.source, self.source_path, self.result = img, path, None
        with wait_cursor():
            analysis = analyze(img, fmt)
        log.info("Opened %s (%dx%d, %s): %s %s", name, img.width, img.height, fmt or "-",
                 analysis.label, analysis.stats)
        self.panel.set_image(name, img.size, analysis)
        self.panel.set_can_save(False)
        self.act_save.setEnabled(False)
        self.view.set_images(pil_to_qimage(img), None, refit=True)
        self.enhance()  # icons are small: show a result straight away

    # ------------------------------------------------------------ enhancing

    def _start(self, worker: EnhanceWorker | BackgroundWorker):
        self.worker = worker
        worker.finished.connect(self._worker_finished)
        self.panel.set_busy(True)
        self.act_save.setEnabled(False)
        worker.start()

    def _worker_finished(self):
        worker = self.sender()
        if worker is self.worker:
            self.worker = None
        worker.deleteLater()   # a child of the window: would keep its image forever

    def _set_idle(self):
        self.panel.set_busy(False)
        self.act_save.setEnabled(self.result is not None)
        self.view.set_busy("")
        self.panel.refresh_engines()   # the job may have shown that an engine is blocked

    def enhance(self):
        if self.source is None or (self.worker and self.worker.isRunning()):
            return
        job = self.panel.job()
        self._job_engine, self._job_name = job.engine, self.panel.describe_job()
        worker = EnhanceWorker(self.source, job, self.panel.remove_background(), self)
        worker.progress.connect(self._progress)
        worker.succeeded.connect(self._done)
        worker.failed.connect(self._failed)
        self.panel.set_status("Working ...")
        self.view.set_busy("Enhancing ...")
        self._start(worker)

    def _progress(self, fraction: float, message: str):
        self.panel.set_progress(fraction, message)
        if message:
            self.view.set_busy(message + " ...")

    def _done(self, result: Result):
        self.result = result
        self._result_name = self._job_name
        self._stale = False
        self._set_idle()
        if result.cutout is None:
            self.panel.set_remove_background(False)   # removal failed: show the enhanced image
        self._show_result()
        w, h = result.image.size
        notes = list(result.notes) + ([result.cutout.note] if result.cutout else [])
        notes = ("\n" + "\n".join(notes)) if notes else ""
        self.panel.set_status(f"Done in {result.seconds:.2f} s: {w} x {h} px{notes}")
        self.panel.set_can_save(True)

    def _shown_image(self) -> Image.Image | None:
        """The image on the After side: the cut-out when the box is ticked."""
        if self.result is None:
            return None
        if self.panel.remove_background() and self.result.cutout is not None:
            return self.result.cutout.image
        return self.result.image

    def _show_result(self):
        self.view.set_images(pil_to_qimage(self.source), pil_to_qimage(self._shown_image()))

    # ------------------------------------------------------------ background

    def _toggle_background(self):
        if self.panel.bg_check.isEnabled():
            self.panel.bg_check.toggle()

    def _background_toggled(self, on: bool):
        if self.result is None or (self.worker and self.worker.isRunning()):
            return
        if not on or self.result.cutout is not None:
            self._show_result()
            if self.result.cutout is not None:
                self.panel.set_status(self.result.cutout.note if on else "Background restored.")
            return
        worker = BackgroundWorker(self.result.image, self.result.content, self)
        worker.progress.connect(self._progress)
        worker.succeeded.connect(self._background_done)
        worker.failed.connect(self._background_failed)
        self.panel.set_status("Removing background ...")
        self.view.set_busy("Removing background ...")
        self._start(worker)

    def _background_done(self, cutout):
        self._set_idle()
        if self.result is not None:
            self.result.cutout = cutout
            self._show_result()
        self.panel.set_status(cutout.note)

    def _background_failed(self, message: str):
        self._set_idle()
        self.panel.set_remove_background(False)
        self.panel.set_status(f"Background removal failed: {message}", error=True)

    def _failed(self, message: str):
        self._set_idle()
        self.panel.set_status(f"Failed: {message}", error=True)
        # The engine turned out to be blocked and the panel moved on to Classic
        # (here or in _warmed_up): show a first result with that instead.
        if self.result is None and self.panel.job().engine != self._job_engine:
            if self.worker:
                self.worker.wait()   # it is just returning from run()
            self.enhance()

    def _settings_changed(self):
        if self.result is not None:
            self._stale = True
            self.panel.set_status("Settings changed: press ENHANCE to update the result.")

    # ------------------------------------------------------------ saving

    def save_as(self):
        if self.result is None or not self.act_save.isEnabled():   # not enabled: a job is running
            return
        fmt = self.panel.output_format()
        image = self._shown_image()
        if fmt == "JPEG" and image is not self.result.image:
            fmt = self._ask_jpg_with_cutout()
            if fmt is None:
                return
            self.panel.set_output_format(fmt)
        label, ext = FORMATS[fmt]
        stem = self.source_path.stem if self.source_path else "pasted"
        folder = (settings.default_output_dir or self.prefs.value("save_dir", "")
                  or (str(self.source_path.parent) if self.source_path else str(Path.home())))
        suggestion = str(Path(folder) / f"{stem}_{self._result_name}{ext}")
        path, _ = QFileDialog.getSaveFileName(self, "Save enhanced image", suggestion, f"{label} (*{ext})")
        if not path:
            return
        if self._stale:
            answer = QMessageBox.question(
                self, APP_NAME, "The settings changed since this result was made.\n"
                                "Save the result shown anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        final = output_path(path, fmt)
        if final != Path(path) and final.exists():   # the dialog only asked about `path`
            answer = QMessageBox.question(self, APP_NAME, f"{final.name} already exists.\nReplace it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            out = save(image, path, fmt)
        except Exception as exc:
            log.exception("Save failed")
            QMessageBox.warning(self, APP_NAME, f"Could not save:\n{exc}")
            return
        self.prefs.setValue("save_dir", str(Path(path).parent))
        self.prefs.setValue("format", fmt)
        log.info("Saved %s", out)
        self.panel.set_status(f"Saved {out.name}")

    def _ask_jpg_with_cutout(self) -> str | None:
        """JPG cannot store transparency: suggest PNG. Returns the format or None."""
        box = QMessageBox(self)
        box.setWindowTitle(APP_NAME)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("JPG cannot keep a transparent background.")
        box.setInformativeText("Save as PNG instead, to keep the background removed?\n"
                               "As JPG, the removed background becomes white.")
        png = box.addButton("Save as PNG", QMessageBox.ButtonRole.AcceptRole)
        jpg = box.addButton("Save as JPG (white)", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(png)
        box.exec()
        clicked = box.clickedButton()
        if clicked is png:
            return "PNG"
        if clicked is jpg:
            return "JPEG"
        return None

    # ------------------------------------------------------------ drag & drop

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasImage():
            e.acceptProposedAction()

    def dropEvent(self, e):
        md = e.mimeData()
        if md.hasUrls() and md.urls()[0].isLocalFile():
            self.open_path(Path(md.urls()[0].toLocalFile()))
        elif md.hasImage():
            self._set_source(qimage_to_pil(QImage(md.imageData())), "Dropped image", "", None)
        else:
            self.panel.set_status("The dropped item holds no image.", error=True)

    def closeEvent(self, e):
        # A QThread destroyed while running aborts the process: let both finish.
        for thread in (self.worker, self.warmup):
            if thread and thread.isRunning():
                thread.wait()
        super().closeEvent(e)
