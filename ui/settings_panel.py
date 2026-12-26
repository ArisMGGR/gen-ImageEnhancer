"""Right-hand panel: detected type, engine, size, cleanup, format, buttons."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QRadioButton, QSpinBox, QVBoxLayout, QWidget)

from config import settings
from core.analyze import Analysis
from core.engines import ENGINES
from core.export import FORMATS
from core.pipeline import FLATTEN_ENGINES, Job, target_size

SCALES = [2, 3, 4, 6, 8]
PRESETS = [64, 128, 256, 512, 1024]


def _section(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("section")
    return lbl


def _hint(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("hint")
    lbl.setWordWrap(True)
    return lbl


class SettingsPanel(QWidget):
    enhanceRequested = Signal()
    saveRequested = Signal()
    settingsChanged = Signal()
    backgroundToggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(330)
        self._src_size = (0, 0)
        self._analysis: Analysis | None = None
        self._suggested_engine = ""
        self._suggested_choice = ""
        self._loading = False
        self._can_save = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 14)
        lay.setSpacing(6)

        # ---- image info
        lay.addWidget(_section("Image"))
        self.file_label = QLabel("No image loaded")
        self.file_label.setObjectName("title")
        self.file_label.setWordWrap(True)
        lay.addWidget(self.file_label)
        self.size_label = _hint("")
        lay.addWidget(self.size_label)
        self.detected = QLabel("Detected: -")
        self.detected.setObjectName("detected")
        self.detected.setWordWrap(True)
        lay.addWidget(self.detected)

        # ---- engine
        lay.addWidget(_section("Engine"))
        self.engine_combo = QComboBox()
        for e in ENGINES.values():
            self.engine_combo.addItem(e.name, e.key)
        lay.addWidget(self.engine_combo)
        self.engine_hint = _hint()
        lay.addWidget(self.engine_hint)
        self.choice_label = QLabel("Model")
        self.choice_label.setObjectName("muted")
        lay.addWidget(self.choice_label)
        self.choice_combo = QComboBox()
        lay.addWidget(self.choice_combo)
        self.choice_hint = _hint()
        lay.addWidget(self.choice_hint)
        self.cleanup_check = QCheckBox("Clean up JPEG artifacts")
        self.cleanup_check.setToolTip("Removes blocky compression noise before upscaling. "
                                      "Ticked automatically when the image looks JPEG-damaged.")
        lay.addWidget(self.cleanup_check)
        self.flatten_check = QCheckBox("Flatten colors (remove color fringes)")
        self.flatten_check.setToolTip("For flat logos: snaps every pixel back onto the logo's few real colors, "
                                      "removing pink/green fringes and tints along edges while keeping them smooth.\n"
                                      "Ticked automatically for flat icons. Not used by Pixel art / Vectorize.")
        lay.addWidget(self.flatten_check)

        # ---- size
        lay.addWidget(_section("Output size"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        self.scale_radio = QRadioButton("Scale")
        self.size_radio = QRadioButton("Exact size")
        group = QButtonGroup(self)
        group.addButton(self.scale_radio)
        group.addButton(self.size_radio)
        self.scale_combo = QComboBox()
        for s in SCALES:
            self.scale_combo.addItem(f"{s}x", s)
        self.preset_combo = QComboBox()
        for p in PRESETS:
            self.preset_combo.addItem(f"{p} x {p}", p)
        self.preset_combo.addItem("Custom", 0)
        self.w_spin, self.h_spin = QSpinBox(), QSpinBox()
        for sp in (self.w_spin, self.h_spin):
            sp.setRange(8, 16384)
            sp.setSuffix(" px")
            sp.setValue(256)
        grid.addWidget(self.scale_radio, 0, 0)
        grid.addWidget(self.scale_combo, 0, 1, 1, 3)
        grid.addWidget(self.size_radio, 1, 0)
        grid.addWidget(self.preset_combo, 1, 1, 1, 3)
        grid.addWidget(self.w_spin, 2, 1)
        times = QLabel("x")
        times.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grid.addWidget(times, 2, 2)
        grid.addWidget(self.h_spin, 2, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        lay.addLayout(grid)
        self.output_label = _hint()
        lay.addWidget(self.output_label)

        # Nearest available scale; a tie goes to the larger one (DEFAULT_SCALE=5 -> 6, 7 -> 8).
        default_scale = min(SCALES, key=lambda s: (abs(s - settings.default_scale), -s))
        self.scale_combo.setCurrentIndex(SCALES.index(default_scale))
        self.preset_combo.setCurrentIndex(PRESETS.index(256))
        self.scale_radio.setChecked(True)

        lay.addSpacing(6)
        self.enhance_btn = QPushButton("ENHANCE")
        self.enhance_btn.setObjectName("primary")
        self.enhance_btn.setToolTip("Ctrl+E")
        lay.addWidget(self.enhance_btn)
        self.bg_check = QCheckBox("Remove background")
        self.bg_check.setToolTip("Cuts the icon out of its background (Ctrl+B).\n"
                                 "Plain-color backgrounds are removed by color; busy ones by AI (BiRefNet).\n"
                                 "Untick to bring the background back. Save as saves what is shown.")
        lay.addWidget(self.bg_check)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        self.progress.hide()
        lay.addWidget(self.progress)
        self.status_hint = _hint()
        lay.addWidget(self.status_hint)

        # ---- save
        lay.addWidget(_section("Save"))
        row = QHBoxLayout()
        self.format_combo = QComboBox()
        for key, (label, _ext) in FORMATS.items():
            self.format_combo.addItem(label, key)
        row.addWidget(self.format_combo, 1)
        lay.addLayout(row)
        self.save_btn = QPushButton("Save as...")
        self.save_btn.setToolTip("Ctrl+S")
        lay.addWidget(self.save_btn)
        lay.addStretch(1)

        # ---- wiring
        self.engine_combo.currentIndexChanged.connect(self._engine_changed)
        self.choice_combo.currentIndexChanged.connect(self._choice_changed)
        self.cleanup_check.toggled.connect(self._changed)
        self.flatten_check.toggled.connect(self._changed)
        self.scale_radio.toggled.connect(self._mode_changed)
        self.scale_combo.currentIndexChanged.connect(self._changed)
        self.preset_combo.currentIndexChanged.connect(self._preset_changed)
        self.w_spin.valueChanged.connect(self._spin_changed)
        self.h_spin.valueChanged.connect(self._spin_changed)
        self.enhance_btn.clicked.connect(self.enhanceRequested)
        self.save_btn.clicked.connect(self.saveRequested)
        self.bg_check.toggled.connect(self.backgroundToggled)

        self._refresh_engine_availability()
        self._engine_changed()
        self._mode_changed()
        self.set_has_image(False)
        self.set_can_save(False)

    # ------------------------------------------------------------ public

    def set_image(self, name: str, size: tuple[int, int], analysis: Analysis):
        self._loading = True
        self._src_size = size
        self._analysis = analysis
        self.file_label.setText(name)
        self.size_label.setText(f"{size[0]} x {size[1]} px")
        self.detected.setText(f"<b>Detected:</b> {analysis.label}<br>"
                              f"<span style='color:#a0a0a0'>confidence {analysis.confidence:.0%}</span>")
        self._suggested_engine, self._suggested_choice = analysis.engine, analysis.choice
        if not ENGINES[analysis.engine].availability()[0]:   # e.g. AI models missing
            self._suggested_engine, self._suggested_choice = "classic", "sharpen"
        self._refresh_engine_availability()
        self._select(self.engine_combo, self._suggested_engine)
        self._engine_changed()
        self._select(self.choice_combo, self._suggested_choice)
        self.cleanup_check.setChecked(analysis.jpeg_damage)
        self.flatten_check.setChecked(analysis.flatten)
        self._loading = False
        self.set_has_image(True)
        self._update_output_label()

    def refresh_engines(self):
        """Update which engines are usable. If the selected one no longer is,
        select Classic instead."""
        if self._suggested_engine and not ENGINES[self._suggested_engine].availability()[0]:
            self._suggested_engine, self._suggested_choice = "classic", "sharpen"
        self._refresh_engine_availability()
        if not ENGINES[self.engine_combo.currentData()].availability()[0]:
            self._select(self.engine_combo, "classic")

    def set_has_image(self, has: bool):
        self.enhance_btn.setEnabled(has)

    def set_can_save(self, can: bool):
        self._can_save = can
        self.save_btn.setEnabled(can)
        self.bg_check.setEnabled(can)   # needs an enhanced result first

    def remove_background(self) -> bool:
        return self.bg_check.isChecked()

    def set_remove_background(self, on: bool):
        """Change the tick without emitting backgroundToggled."""
        self.bg_check.blockSignals(True)
        self.bg_check.setChecked(on)
        self.bg_check.blockSignals(False)

    def set_busy(self, busy: bool):
        for w in (self.enhance_btn, self.engine_combo, self.choice_combo, self.scale_combo,
                  self.preset_combo, self.w_spin, self.h_spin, self.scale_radio, self.size_radio,
                  self.cleanup_check, self.flatten_check, self.bg_check, self.save_btn):
            w.setEnabled(not busy)
        if not busy:
            self.flatten_check.setEnabled(self.engine_combo.currentData() in FLATTEN_ENGINES)
            self.bg_check.setEnabled(self._can_save)
            self.save_btn.setEnabled(self._can_save)
            self._enable_size_widgets()   # only re-enables; must not report a settings change
        self.progress.setVisible(busy)
        self.progress.setValue(0)

    def set_progress(self, fraction: float, message: str):
        self.progress.setValue(int(fraction * 100))
        if message:
            self.status_hint.setText(message)

    def set_status(self, text: str, error: bool = False):
        self.status_hint.setText(text)
        self.status_hint.setObjectName("error" if error else "hint")
        self.status_hint.style().unpolish(self.status_hint)
        self.status_hint.style().polish(self.status_hint)

    def job(self) -> Job:
        a = self._analysis
        return Job(
            engine=self.engine_combo.currentData(),
            choice=self.choice_combo.currentData() or "",
            mode="scale" if self.scale_radio.isChecked() else "size",
            scale=self.scale_combo.currentData(),
            size=(self.w_spin.value(), self.h_spin.value()),
            jpeg_cleanup=self.cleanup_check.isChecked(),
            native_scale=a.native_scale if a else 1,
            flatten=self.flatten_check.isChecked() and self.flatten_check.isEnabled(),
        )

    def output_format(self) -> str:
        return self.format_combo.currentData()

    def set_output_format(self, fmt: str):
        self._select(self.format_combo, fmt)

    def describe_job(self) -> str:
        """Short text for default file names, e.g. 'x4' or '256x256'."""
        j = self.job()
        return f"x{j.scale}" if j.mode == "scale" else f"{j.size[0]}x{j.size[1]}"

    # ------------------------------------------------------------ internals

    @staticmethod
    def _select(combo: QComboBox, data):
        i = combo.findData(data)
        if i >= 0:
            combo.setCurrentIndex(i)

    def _refresh_engine_availability(self):
        model: QStandardItemModel = self.engine_combo.model()
        for i in range(self.engine_combo.count()):
            key = self.engine_combo.itemData(i)
            eng = ENGINES[key]
            ok, why = eng.availability()
            item = model.item(i)
            item.setEnabled(ok)
            star = "  ★ suggested" if key == self._suggested_engine else ""
            item.setText(eng.name + star + ("" if ok else "  (unavailable)"))
            item.setToolTip(eng.description if ok else why)

    def _engine_changed(self):
        eng = ENGINES[self.engine_combo.currentData()]
        self.engine_hint.setText(eng.description)
        self.choice_combo.blockSignals(True)
        self.choice_combo.clear()
        model: QStandardItemModel = self.choice_combo.model()
        for c in eng.choices:
            star = "  ★" if (eng.key == self._suggested_engine and c.key == self._suggested_choice) else ""
            self.choice_combo.addItem(c.name + star, c.key)
            if eng.key == "ai" and not eng.model_available(c.key):
                model.item(self.choice_combo.count() - 1).setEnabled(False)
                model.item(self.choice_combo.count() - 1).setText(c.name + "  (not downloaded)")
        self.choice_combo.blockSignals(False)
        has = bool(eng.choices)
        self.choice_label.setVisible(has)
        self.choice_combo.setVisible(has)
        self.choice_label.setText(eng.choice_label or "Option")
        if eng.key == self._suggested_engine:
            self._select(self.choice_combo, self._suggested_choice)
        else:
            # first enabled entry
            for i in range(self.choice_combo.count()):
                if model.item(i).isEnabled():
                    self.choice_combo.setCurrentIndex(i)
                    break
        self._choice_changed()

    def _choice_changed(self):
        eng = ENGINES[self.engine_combo.currentData()]
        key = self.choice_combo.currentData()
        self.flatten_check.setEnabled(eng.key in FLATTEN_ENGINES)
        hint = next((c.hint for c in eng.choices if c.key == key), "")
        self.choice_hint.setText(hint)
        self.choice_hint.setVisible(bool(hint))
        self._changed()

    def _enable_size_widgets(self):
        scale = self.scale_radio.isChecked()
        self.scale_combo.setEnabled(scale)
        for w in (self.preset_combo, self.w_spin, self.h_spin):
            w.setEnabled(not scale)

    def _mode_changed(self):
        self._enable_size_widgets()
        self._changed()

    def _preset_changed(self):
        p = self.preset_combo.currentData()
        if p:
            for sp in (self.w_spin, self.h_spin):
                sp.blockSignals(True)
                sp.setValue(p)
                sp.blockSignals(False)
        self._changed()

    def _spin_changed(self):
        w, h = self.w_spin.value(), self.h_spin.value()
        target = w if (w == h and w in PRESETS) else 0
        self.preset_combo.blockSignals(True)
        self._select(self.preset_combo, target)
        self.preset_combo.blockSignals(False)
        self._changed()

    def _update_output_label(self):
        if not self._src_size[0]:
            self.output_label.setText("")
            return
        w, h = target_size(self._src_size, self.job())
        text = f"Output: {w} x {h} px"
        if self.size_radio.isChecked() and abs(w / h - self._src_size[0] / self._src_size[1]) > 0.01:
            text += " (padded with transparency to keep the shape)"
        self.output_label.setText(text)

    def _changed(self, *_):
        self._update_output_label()
        if not self._loading:
            self.settingsChanged.emit()
