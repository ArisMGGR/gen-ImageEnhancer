"""gen-ImageEnhancer: upscale icons, emblems, sprites and simple game items.

Run:  venv\\Scripts\\python main.py [image]
"""

import ctypes
import os
import sys
from pathlib import Path

# Started with pythonw.exe (the desktop shortcut) there is no console: give the
# logger a harmless stream so console output does not fail.
if sys.__stdout__ is None or sys.__stderr__ is None:
    _null = open(os.devnull, "w", encoding="utf-8")
    sys.__stdout__ = sys.__stdout__ or _null
    sys.__stderr__ = sys.__stderr__ or _null
    sys.stdout = sys.stdout or _null
    sys.stderr = sys.stderr or _null

from logger import setup_logging  # noqa: E402

log = setup_logging()


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from config import APP_ID, APP_NAME, settings
    from ui import theme
    from ui.main_window import MainWindow

    if os.name == "nt":
        # Same ID as the shortcut, so Windows groups the window under its icon.
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except (AttributeError, OSError):
            pass

    log.info("%s starting (device=%s, fp16=%s, tile=%d, models=%s)", APP_NAME, settings.device,
             settings.use_fp16, settings.tile_size, settings.models_dir)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(theme.STYLESHEET)

    window = MainWindow()
    window.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        window.open_path(Path(sys.argv[1]))
    code = app.exec()
    log.info("%s closed", APP_NAME)
    return code


if __name__ == "__main__":
    sys.exit(main())
