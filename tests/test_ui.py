import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from ui.settings_panel import SettingsPanel  # noqa: E402

_app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_finishing_a_job_is_not_a_settings_change():
    """Regression: set_busy(False) used to emit settingsChanged, so every save
    asked 'The settings changed since this result was made'."""
    panel = SettingsPanel()
    seen = []
    panel.settingsChanged.connect(lambda: seen.append(1))
    panel.set_busy(True)
    panel.set_busy(False)
    assert seen == []
    panel.size_radio.setChecked(True)   # a real change still reports
    assert seen
