"""Red / black theme: every color is defined here once."""

BG = "#0d0d0d"
SURFACE = "#1a1a1a"
SURFACE_2 = "#232323"
BORDER = "#2e2e2e"
TEXT = "#f2f2f2"
TEXT_MUTED = "#a0a0a0"
ACCENT = "#d32f2f"
ACCENT_HOVER = "#ff4444"
ACCENT_DARK = "#8e1c1c"
DANGER = "#ff6b6b"
CHECKER_A = "#1f1f1f"
CHECKER_B = "#2a2a2a"

STYLESHEET = f"""
* {{
    font-family: "Segoe UI";
    font-size: 10pt;
    color: {TEXT};
}}
QMainWindow, QWidget#central, QDialog {{ background: {BG}; }}
QWidget#panel {{ background: {SURFACE}; border-left: 1px solid {BORDER}; }}
QToolBar {{ background: {SURFACE}; border: none; border-bottom: 1px solid {BORDER}; spacing: 4px; padding: 4px; }}
QToolBar QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 4px; padding: 5px 10px; }}
QToolBar QToolButton:hover {{ border-color: {ACCENT}; }}
QToolBar QToolButton:checked {{ background: {ACCENT_DARK}; border-color: {ACCENT}; }}
QToolBar QToolButton:disabled {{ color: {TEXT_MUTED}; }}
QToolBar::separator {{ background: {BORDER}; width: 1px; margin: 4px 6px; }}
QStatusBar {{ background: {SURFACE}; border-top: 1px solid {BORDER}; color: {TEXT_MUTED}; }}
QStatusBar QLabel {{ color: {TEXT_MUTED}; }}

QLabel#title {{ font-size: 13pt; font-weight: 600; color: {TEXT}; }}
QLabel#section {{ color: {ACCENT}; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;
                  font-size: 9pt; padding-top: 8px; }}
QLabel#muted, QLabel#hint {{ color: {TEXT_MUTED}; }}
QLabel#hint {{ font-size: 9pt; }}
QLabel#detected {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-left: 3px solid {ACCENT};
                   border-radius: 4px; padding: 6px 8px; }}
QLabel#error {{ color: {DANGER}; }}

QComboBox, QSpinBox {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 4px; padding: 4px 8px; min-height: 22px;
}}
QComboBox:hover, QSpinBox:hover {{ border-color: {ACCENT}; }}
QComboBox:focus, QSpinBox:focus {{ border-color: {ACCENT_HOVER}; }}
QComboBox:disabled, QSpinBox:disabled {{ color: {TEXT_MUTED}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{
    background: {SURFACE_2}; border: 1px solid {ACCENT}; selection-background-color: {ACCENT_DARK};
    outline: none;
}}
QSpinBox::up-button, QSpinBox::down-button {{ width: 16px; border: none; }}

QRadioButton, QCheckBox {{ spacing: 8px; }}
QRadioButton::indicator, QCheckBox::indicator {{
    width: 14px; height: 14px; border: 1px solid {TEXT_MUTED}; background: {SURFACE_2};
}}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator {{ border-radius: 3px; }}
QRadioButton::indicator:checked, QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT_HOVER}; }}
QRadioButton::indicator:hover, QCheckBox::indicator:hover {{ border-color: {ACCENT_HOVER}; }}

QPushButton {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 4px; padding: 7px 14px;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {ACCENT_DARK}; }}
QPushButton:disabled {{ color: {TEXT_MUTED}; border-color: {BORDER}; }}
QPushButton#primary {{
    background: {ACCENT}; border: 1px solid {ACCENT}; color: white; font-weight: 600; font-size: 11pt; padding: 10px;
}}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: {ACCENT_DARK}; border-color: {ACCENT_DARK}; color: {TEXT_MUTED}; }}

QProgressBar {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 3px; height: 10px; text-align: center;
    font-size: 8pt; color: {TEXT};
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: {SURFACE}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {ACCENT}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}

QToolTip {{ background: {SURFACE_2}; color: {TEXT}; border: 1px solid {ACCENT}; padding: 4px; }}
QMessageBox {{ background: {SURFACE}; }}
QMenu {{ background: {SURFACE_2}; border: 1px solid {BORDER}; }}
QMenu::item:selected {{ background: {ACCENT_DARK}; }}
"""
