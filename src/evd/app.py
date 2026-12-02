"""Desktop app (RESCUE LENS): add a video -> analysis -> results with player, timeline and per-vehicle events.

    python -m src.evd.app                    # start on the "new analysis" screen
    python -m src.evd.app path/to/video.mp4  # analyse this video right away

The desktop app runs variant A with tcn_lab.
Shortcuts: Ctrl+O open video · Space play/pause (results) · Esc cancel analysis.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# Qt must be imported BEFORE cv2 (opencv-python sets its own Qt plugin path)
from PySide6.QtCore import QByteArray, QEasingCurve, QObject, QPoint, QPointF, QRectF, QVariantAnimation, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QAction, QActionGroup, QColor, QFont, QFontDatabase, QFontMetrics, QIcon, QImage,
                           QSyntaxHighlighter, QTextCharFormat, QTextCursor, QTextFormat,
                           QKeySequence, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient,
                           QResizeEvent)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog,
                               QFrame, QGraphicsDropShadowEffect, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QTextEdit, QToolTip,
                               QVBoxLayout, QWidget)

_qt_plugin_env = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
import cv2  # noqa: E402
if _qt_plugin_env is None:
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

from .report import (LIGHT_ACTIVE, LIGHT_INACTIVE, LIGHT_UNKNOWN, TYPE_NAMES,  # noqa: E402
                     AnalysisLog)

from ev_pipeline.dlstreamer.gui import DlsGuiPipeline  # noqa: E402
from ev_pipeline.ov_runtime import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FONTS_DIR = ROOT / "assets" / "fonts"
MODEL_NAME = "A: tcn_lab"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
DATASET = Path("/app/dataset") if Path("/app/dataset").exists() else ROOT.parent / "dataset_ujednolicony"
APP_VERSION = "v.1.0"
SPEEDS = (0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)

# ---------------------------------------------------------------- design tokens (Figma: LAmpki – projekt)
THEMES = {
    "dark": dict(
        bg0="#0B1730", bg1="#070E1F", bg2="#050914", glow1="#2563EB", glow1_a=0.30, glow2="#1D4ED8", glow2_a=0.20,
        wave="#3B82F6", wave_a=0.55, wave2="#93C5FD", wave2_a=0.22, sky="#60A5FA", sky_a=0.16,
        glass="rgba(255,255,255,0.045)", glass_hi="rgba(255,255,255,0.08)", line="rgba(255,255,255,0.09)",
        line_hi="rgba(147,197,253,0.55)", hover="rgba(255,255,255,0.06)", menu="#0F1A30",
        text="#E6ECFA", muted="#8B9AB8", faint="#5B6A88", accent="#3B82F6", acc_end="#2563EB", acc2="#60A5FA",
        ok="#22C55E", amber="#F59E0B", red="#F43F5E", track_bg="#1A2540", playhead="#FFFFFF",
        t_ambulance="#60A5FA", t_police="#60A5FA", t_fire="#F59E0B", t_other_service="#A78BFA", t_emergency="#60A5FA"),
    "light": dict(
        bg0="#F7FAFF", bg1="#EEF3FB", bg2="#E4ECF8", glow1="#60A5FA", glow1_a=0.30, glow2="#93C5FD", glow2_a=0.32,
        wave="#3B82F6", wave_a=0.30, wave2="#2563EB", wave2_a=0.14, sky="#2563EB", sky_a=0.10,
        glass="rgba(255,255,255,0.72)", glass_hi="rgba(255,255,255,0.95)", line="rgba(15,23,42,0.09)",
        line_hi="rgba(37,99,235,0.50)", hover="rgba(15,23,42,0.05)", menu="#FFFFFF",
        text="#0F172A", muted="#5B6577", faint="#8A94A6", accent="#2563EB", acc_end="#1D4ED8", acc2="#2563EB",
        ok="#16A34A", amber="#D97706", red="#E11D48", track_bg="#E2E8F2", playhead="#0F172A",
        t_ambulance="#2563EB", t_police="#2563EB", t_fire="#D97706", t_other_service="#7C3AED", t_emergency="#2563EB"),
}
T: dict = dict(THEMES["dark"])
# The video and its control bar look the same in both themes.
# Video overlays stay exactly as in main (boxes, labels and the light-bar marker are not part of the restyle).
OV_OK, OV_OK_TEXT, OV_BAR, OV_BAR_TEXT, OV_DARK, OV_NEU = "#65dfbc", "#092c25", "#ffd166", "#302309", "#0a0e16", "#b8c7de"
PLAYER_TRACK, PLAYER_FILL = "#3A4560", "#60A5FA"
MONO = "'JetBrains Mono', 'Cascadia Mono', Consolas, monospace"

TYPOGRAPHY = {  # objectName: (size px, weight, colour token, monospaced digits)
    "brand": (24, 700, "text", False), "tileVal": (22, 500, "text", True), "tileCap": (11, 500, "muted", False),
    "dlgTitle": (18, 600, "text", False), "statVal": (17, 500, "text", True), "legend": (11, 500, "muted", False), "h4": (24, 600, "text", False), "h5": (16, 600, "text", False),
    "h8": (14, 600, "text", False), "body13": (13, 400, "muted", False), "body12": (12, 400, "muted", False),
    "small": (11, 400, "muted", False), "colHead": (11, 600, "muted", False), "kvKey": (13, 400, "muted", False),
    "kvVal": (13, 500, "text", True), "text13m": (13, 500, "text", False), "remain": (13, 500, "acc2", True),
}
PILLS = {"pillOk": "ok", "pillNeu": "muted", "pillWarn": "amber", "pillSoft": "acc2"}


def rgba(hex_color: str, a: float) -> str:
    """``#rrggbb`` + alpha as a style-sheet ``rgba()``."""
    c = QColor(hex_color)
    return f"rgba({c.red()},{c.green()},{c.blue()},{a})"


def qc(value: str, a: float | None = None) -> QColor:
    """QColor from ``#rrggbb`` or ``rgba(r,g,b,a)`` (QColor itself does not parse rgba())."""
    m = re.match(r"rgba\(([\d.]+),([\d.]+),([\d.]+),([\d.]+)\)", value.replace(" ", ""))
    if m:
        r, g, b, al = (float(x) for x in m.groups())
        c = QColor(int(r), int(g), int(b))
        c.setAlphaF(al)
    else:
        c = QColor(value)
    if a is not None:
        c.setAlphaF(a)
    return c


def qss() -> str:
    """Application style sheet for the current theme ``T``."""
    t = T
    roles = "\n".join(
        f"QLabel#{k} {{ font-size:{s}px; font-weight:{w}; color:{t[c]}; background:transparent;"
        f"{' font-family:' + MONO + ';' if mono else ''} }}" for k, (s, w, c, mono) in TYPOGRAPHY.items())
    pills = "\n".join(
        f"QLabel#{k} {{ background:{rgba(t[c], 0.14)}; color:{t[c]}; border:1px solid {rgba(t[c], 0.32)};"
        f" border-radius:11px; padding:3px 10px; font-size:11px; font-weight:600; }}" for k, c in PILLS.items())
    grad = f"qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {t['accent']}, stop:1 {t['acc_end']})"
    return f"""
QWidget {{ font-family:Inter, 'Segoe UI', sans-serif; font-size:13px; color:{t['text']}; }}
QMainWindow, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget, QWidget#page, QWidget#eventsBox {{ background:transparent; }}
QScrollArea {{ border:0; }}
QWidget#nav {{ background:{t['glass']}; border:0; border-right:1px solid {t['line']}; }}
QFrame#panelL {{ background:{t['glass']}; border:0; border-right:1px solid {t['line']}; }}
QFrame#panelR {{ background:{t['glass']}; border:0; border-left:1px solid {t['line']}; }}
QWidget#panelInner {{ background:transparent; }}
QFrame#vline {{ background:{t['line']}; border:0; }}
QPushButton#roundDel {{ background:{rgba(t['red'], 0.85)}; border:0; border-radius:16px; }}
QPushButton#roundDel:hover {{ background:{t['red']}; }}
QPushButton#roundDel:pressed {{ background:{rgba(t['red'], 0.65)}; }}
QPushButton#panelBtn {{ background:transparent; border:0; border-radius:10px; }}
QPushButton#panelBtn:hover {{ background:{t['hover']}; }}
QFrame#card, QFrame#table {{ background:{t['glass']}; border:1px solid {t['line']}; border-radius:20px; }}
QFrame#hline {{ background:{t['line']}; border:0; }}
QFrame#logoMark {{ background:{grad}; border-radius:12px; }}
QLabel#dropIcon {{ background:{grad}; border-radius:36px; }}
QFrame#drop {{ background:transparent; border:0; border-radius:24px; }}
QFrame#drop[hover="true"] {{ background:{rgba(t['accent'], 0.08)}; }}
QFrame#tile {{ background:{t['hover']}; border:1px solid {t['line']}; border-radius:14px; }}
QFrame#verdictOk {{ background:{rgba(t['ok'], 0.10)}; border:1px solid {rgba(t['ok'], 0.30)}; border-radius:14px; }}
QFrame#verdictNeu {{ background:{t['hover']}; border:1px solid {t['line']}; border-radius:14px; }}
QFrame#dialog {{ background:{t['menu']}; border:1px solid {t['line']}; border-radius:20px; }}
QLabel#dotOk {{ background:{t['ok']}; border-radius:5px; }}
QLabel#dotNeu {{ background:{t['faint']}; border-radius:5px; }}
QFrame#listRow {{ background:transparent; border:1px solid transparent; border-radius:16px; }}
QFrame#listRow:hover {{ background:{t['hover']}; }}
QFrame#listRow[sel="true"] {{ background:{t['glass_hi']}; border:1px solid {t['line_hi']}; }}
QFrame#event {{ background:{t['glass']}; border:1px solid {t['line']}; border-radius:16px; }}
QFrame#event[hi="true"] {{ background:{t['glass_hi']}; border:1px solid {t['line_hi']}; }}
QFrame#sectionHead {{ background:transparent; border-radius:8px; }}
QFrame#sectionHead:hover {{ background:{t['hover']}; }}
QFrame#toast {{ background:{t['menu']}; border:1px solid {t['line']}; border-radius:14px; }}
QFrame#seg {{ background:{t['hover']}; border:1px solid {t['line']}; border-radius:12px; }}
QPushButton {{ outline:none; }}
QPushButton:focus {{ border:1px solid {t['acc2']}; }}
QPushButton#segBtn {{ background:transparent; border:0; border-radius:9px; color:{t['muted']}; font-size:12px; font-weight:500; }}
QPushButton#segBtn:hover {{ color:{t['text']}; }}
QPushButton#segBtn[selected="true"] {{ background:{grad}; color:#FFFFFF; font-weight:600; }}
QPushButton#navItem {{ background:transparent; color:{t['muted']}; border:1px solid transparent; border-radius:14px;
    font-size:14px; font-weight:500; text-align:center; padding:0 14px; }}
QPushButton#navItem:hover {{ background:{t['hover']}; color:{t['text']}; }}
QPushButton#navItem[active="true"] {{ background:{grad}; color:#FFFFFF; font-weight:600; border:1px solid rgba(147,197,253,0.35); }}
QPushButton#navSmall {{ background:transparent; border:0; color:{t['muted']}; font-size:12px; text-align:left; padding:0; }}
QPushButton#navSmall:hover {{ color:{t['text']}; }}
QPushButton#primary {{ background:{grad}; color:#FFFFFF; border:1px solid rgba(147,197,253,0.35); border-radius:14px;
    font-size:14px; font-weight:600; padding:0 22px; }}
QPushButton#primary:hover {{ background:{t['accent']}; }}
QPushButton#primary:pressed {{ background:{t['acc_end']}; }}
QPushButton#secondary {{ background:{t['glass_hi']}; color:{t['text']}; border:1px solid {t['line']}; border-radius:14px;
    font-size:14px; font-weight:600; padding:0 18px; }}
QPushButton#secondary:hover {{ border:1px solid {t['line_hi']}; }}
QPushButton#secondary:disabled {{ color:{t['faint']}; }}
QPushButton#rowDel {{ background:transparent; border:0; border-radius:8px; color:{t['faint']}; font-size:13px; }}
QPushButton#rowDel:hover {{ background:{rgba(t['red'], 0.15)}; color:{t['red']}; }}
QFrame#playerBar {{ background:rgba(5,10,22,0.86); border-bottom-left-radius:20px; border-bottom-right-radius:20px; }}
QPushButton#playerBtn {{ background:rgba(255,255,255,0.10); border:0; border-radius:18px; }}
QPushButton#playerBtn:hover {{ background:rgba(255,255,255,0.18); }}
QPushButton#playerTxt {{ background:transparent; border:0; border-radius:8px; color:#FFFFFF; font-size:13px; font-weight:600; }}
QPushButton#playerTxt:hover {{ background:rgba(255,255,255,0.12); }}
QPushButton#playerTxt::menu-indicator {{ image:none; width:0; }}
QLabel#playerTime {{ color:#FFFFFF; font-size:12px; font-weight:500; font-family:{MONO}; background:transparent; }}
QLabel#playerDur {{ color:rgba(255,255,255,0.6); font-size:12px; font-family:{MONO}; background:transparent; }}
QTabWidget::pane {{ border:0; }}
QTabBar::tab {{ background:transparent; color:{t['muted']}; border:0; border-radius:9px; padding:7px 12px; margin:3px 2px;
    font-size:12px; font-weight:500; }}
QTabBar::tab:selected {{ background:{grad}; color:#FFFFFF; font-weight:600; }}
QTabBar::tab:hover:!selected {{ color:{t['text']}; }}
QPlainTextEdit {{ background:{t['hover']}; color:{t['text']}; border:1px solid {t['line']}; border-radius:12px;
    padding:8px; font-family:{MONO}; font-size:12px; selection-background-color:{rgba(t['accent'], 0.35)}; }}
QScrollBar:vertical {{ background:transparent; width:8px; margin:2px; }}
QScrollBar:horizontal {{ background:transparent; height:8px; margin:2px; }}
QScrollBar::handle {{ background:{t['line']}; border-radius:3px; min-height:30px; min-width:30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height:0; width:0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
QMenu {{ background:{t['menu']}; color:{t['text']}; border:1px solid {t['line']}; border-radius:10px; padding:4px; }}
QMenu::item {{ padding:7px 26px 7px 12px; border-radius:6px; }}
QMenu::item:selected {{ background:{t['hover']}; }}
QToolTip {{ background:{t['menu']}; color:{t['text']}; border:1px solid {t['line']}; padding:4px 8px; }}
QDialog, QMessageBox {{ background:{t['menu']}; }}
QComboBox {{ background:{t['hover']}; color:{t['text']}; border:1px solid {t['line']}; border-radius:10px; padding:0 12px;
    min-height:36px; font-size:13px; font-weight:500; }}
QComboBox:hover {{ border:1px solid {t['line_hi']}; }}
QComboBox::drop-down {{ border:0; width:28px; }}
QComboBox::down-arrow {{ image:url({icon_file('chevD', t['muted'], 14)}); width:14px; height:14px; }}
QComboBox QAbstractItemView {{ background:{t['menu']}; color:{t['text']}; border:1px solid {t['line']}; border-radius:8px;
    padding:4px; outline:0; selection-background-color:{t['hover']}; selection-color:{t['text']}; }}
QCheckBox {{ background:transparent; color:{t['text']}; spacing:10px; font-size:13px; }}
QCheckBox::indicator {{ width:18px; height:18px; border-radius:6px; border:1px solid {t['line_hi']}; background:{t['hover']}; }}
QCheckBox::indicator:checked {{ background:{t['accent']}; border:1px solid {t['accent']}; image:url({icon_file('check', '#FFFFFF', 14)}); }}
{roles}
{pills}
"""


# ---------------------------------------------------------------- icons and decorations
ICONS = {
    "logo": '<path d="M6 15a6 6 0 0 1 12 0" stroke="C" stroke-width="2" stroke-linecap="round"/><rect x="4" y="15" width="16" height="4.5" rx="1.6" stroke="C" stroke-width="2"/><path d="M12 3.5v3M4.8 6.8l2 2M19.2 6.8l-2 2" stroke="C" stroke-width="2" stroke-linecap="round"/>',
    "live": '<path d="M16 10l5-3v10l-5-3" stroke="C" stroke-width="1.8" stroke-linejoin="round"/><rect x="2.5" y="6" width="13.5" height="12" rx="2.5" stroke="C" stroke-width="1.8"/>',
    "chart": '<path d="M5 20V12M10 20V6M15 20v-9M20 20V4" stroke="C" stroke-width="2" stroke-linecap="round"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6" stroke="C" stroke-width="1.8" stroke-linecap="round"/>',
    "upload": '<path d="M7 17.5H6.5a4.5 4.5 0 0 1-.6-8.96A6 6 0 0 1 17.6 7.6 4.5 4.5 0 0 1 17.5 17.5H17" stroke="C" stroke-width="1.8" stroke-linecap="round"/><path d="M12 12v9M8.5 15.5L12 12l3.5 3.5" stroke="C" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
    "play": '<path d="M8 5.5v13l10.5-6.5z" fill="C" stroke="C" stroke-width="1.5" stroke-linejoin="round"/>',
    "pause": '<rect x="6.5" y="5" width="3.8" height="14" rx="1" fill="C"/><rect x="13.7" y="5" width="3.8" height="14" rx="1" fill="C"/>',
    "max": '<path d="M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3M16 21h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3" stroke="C" stroke-width="1.8" stroke-linecap="round"/>',
    "chevR": '<path d="M9 18l6-6-6-6" stroke="C" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    "chevL": '<path d="M15 18l-6-6 6-6" stroke="C" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    "x": '<path d="M17 7L7 17M7 7l10 10" stroke="C" stroke-width="1.8" stroke-linecap="round"/>',
    "json": '<path d="M8 4H7a2 2 0 0 0-2 2v4a2 2 0 0 1-2 2 2 2 0 0 1 2 2v4a2 2 0 0 0 2 2h1M16 4h1a2 2 0 0 1 2 2v4a2 2 0 0 0 2 2 2 2 0 0 0-2 2v4a2 2 0 0 1-2 2h-1" stroke="C" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
    "chevD": '<path d="M6 9l6 6 6-6" stroke="C" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5" stroke="C" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>',
}


def icon_pixmap(name: str, color: str, size: int = 18) -> QPixmap:
    """Render one of ``ICONS`` in ``color`` at ``size`` px (sharp on high-DPI screens)."""
    svg = ('<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
           f'{ICONS[name].replace("C", qc(color).name())}</svg>')
    scale = 2
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    QSvgRenderer(QByteArray(svg.encode())).render(p)
    p.end()
    pm.setDevicePixelRatio(scale)
    return pm


_ICON_DIR = Path(tempfile.gettempdir()) / "lampki_icons"


def icon_file(name: str, color: str, size: int) -> str:
    """PNG of one of ``ICONS`` on disk (style sheets need a file url); forward slashes for Qt."""
    path = _ICON_DIR / f"{name}_{qc(color).name()[1:]}_{size}.png"
    if not path.exists():
        _ICON_DIR.mkdir(parents=True, exist_ok=True)
        icon_pixmap(name, color, size).save(str(path))
    return path.as_posix()


def set_icon(btn: QPushButton, name: str, color: str, size: int = 18) -> None:
    """Give a button one of ``ICONS``."""
    btn.setIcon(QIcon(icon_pixmap(name, color, size)))
    btn.setIconSize(QSize(size, size))


def glow(w: QWidget, color: str, radius: int = 26, dy: int = 6, alpha: float = 0.45) -> None:
    """Soft coloured light under a primary element (used sparingly)."""
    e = QGraphicsDropShadowEffect(w)
    e.setColor(qc(color, alpha))
    e.setBlurRadius(radius)
    e.setOffset(0, dy)
    w.setGraphicsEffect(e)


class Backdrop(QWidget):
    """Window background: gradient and two soft glows (cached; rebuilt on resize and theme)."""

    def __init__(self):
        """Create the backdrop."""
        super().__init__()
        self.setObjectName("root")
        self._cache: QPixmap | None = None

    def invalidate(self) -> None:
        """Rebuild the cached picture (theme change)."""
        self._cache = None
        self.update()

    def _render(self) -> QPixmap:
        w, h = max(1, self.width()), max(1, self.height())
        pm = QPixmap(w, h)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0, qc(T["bg0"]))
        g.setColorAt(0.55, qc(T["bg1"]))
        g.setColorAt(1, qc(T["bg2"]))
        p.fillRect(0, 0, w, h, g)
        for cx, cy, rx, col, a in ((w * 0.92, -h * 0.05, w * 0.42, T["glow1"], T["glow1_a"]),
                                   (w * 0.02, h * 0.95, w * 0.38, T["glow2"], T["glow2_a"])):
            rg = QRadialGradient(QPointF(cx, cy), rx)
            rg.setColorAt(0, qc(col, a))
            rg.setColorAt(1, qc(col, 0))
            p.fillRect(0, 0, w, h, rg)
        p.end()
        return pm

    def paintEvent(self, _):  # noqa: N802
        """Draw the cached picture."""
        if self._cache is None or self._cache.size() != self.size():
            self._cache = self._render()
        QPainter(self).drawPixmap(0, 0, self._cache)


class Skyline(QWidget):
    """Gdańsk skyline (town hall spire, St Mary's, the Crane) at the bottom of the side bar."""

    SHAPES = [("r", 0, 150, 232, 20), ("p", [(0, 150), (0, 118), (8, 106), (16, 118), (16, 150)]),
              ("p", [(16, 150), (16, 112), (26, 98), (36, 112), (36, 150)]),
              ("p", [(36, 150), (36, 122), (44, 112), (52, 122), (52, 150)]), ("r", 56, 70, 16, 80),
              ("p", [(56, 70), (64, 10), (72, 70)]), ("r", 62, 2, 4, 10), ("r", 78, 116, 22, 34),
              ("p", [(78, 116), (89, 104), (100, 116)]), ("r", 104, 88, 56, 62),
              ("p", [(104, 88), (132, 70), (160, 88)]), ("r", 144, 44, 24, 106), ("r", 142, 40, 5, 8),
              ("r", 165, 40, 5, 8), ("r", 176, 112, 12, 38), ("r", 190, 86, 13, 64), ("r", 214, 86, 13, 64),
              ("r", 202, 70, 13, 80), ("p", [(198, 70), (208.5, 54), (219, 70)])]

    def __init__(self):
        """Create the skyline."""
        super().__init__()
        self.setFixedHeight(130)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def paintEvent(self, _):  # noqa: N802
        """Draw the silhouette scaled to the widget."""
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(self.width() / 232, self.height() / 170)
        p.setPen(Qt.NoPen)
        p.setBrush(qc(T["sky"], T["sky_a"]))
        path = QPainterPath()
        path.setFillRule(Qt.WindingFill)
        for s in self.SHAPES:
            if s[0] == "r":
                path.addRect(QRectF(*s[1:]))
            else:
                sub = QPainterPath(QPointF(*s[1][0]))
                for pt in s[1][1:]:
                    sub.lineTo(QPointF(*pt))
                sub.closeSubpath()
                path.addPath(sub)
        p.drawPath(path)


def bgr_to_qimage(frame) -> QImage:
    """Convert a BGR numpy frame into a detached QImage."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def mmss(seconds: float | None) -> str:
    """Format seconds as ``mm:ss``."""
    s = max(0, int(round(seconds or 0)))
    return f"{s // 60:02d}:{s % 60:02d}"


def human_size(path: Path) -> str:
    """File size in kB or MB."""
    try:
        n = path.stat().st_size
        return f"{n / 1e3:.0f} kB" if n < 1e6 else f"{n / 1e6:.1f} MB"
    except OSError:
        return "—"


def when(dt: datetime) -> str:
    """Short Polish date of an analysis."""
    return f"Dzisiaj, {dt:%H:%M}" if dt.date() == datetime.now().date() else f"{dt:%d.%m.%Y, %H:%M}"


def label(text: str, role: str, wrap: bool = False) -> QLabel:
    """QLabel with a typography role (see ``TYPOGRAPHY``)."""
    w = QLabel(text)
    w.setObjectName(role)
    w.setWordWrap(wrap)
    return w


def hline() -> QFrame:
    """1 px horizontal separator."""
    f = QFrame()
    f.setObjectName("hline")
    f.setFixedHeight(1)
    return f


def frame(role: str) -> QFrame:
    """Styled container frame."""
    f = QFrame()
    f.setObjectName(role)
    return f


def repolish(w: QWidget) -> None:
    """Re-apply the style sheet after a dynamic property change."""
    w.style().unpolish(w)
    w.style().polish(w)


# ---------------------------------------------------------------- processing thread
class Worker(QObject):
    """Runs the pipeline on a background thread and reports per-frame states."""

    state = Signal(dict)
    status = Signal(str, str)          # status, message
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self):
        """Create the analysis worker."""
        super().__init__()
        self.pipeline = None
        self.key = None
        self.stop_flag = False
        self.pause_flag = False
        self.backend = None   # "dlstreamer" or "python" once loaded

    def _load(self, opts: dict) -> None:
        """Prepare the pipeline: DL Streamer (own GStreamer process, locally or in Docker) when it is
        available, otherwise the in-process Python/OpenVINO engine."""
        key = (opts["det_device"], opts["app_device"], int(opts["detect_every_n"]))
        if self.pipeline is not None and key == self.key:
            return
        self.pipeline = None
        self.status.emit("loading", "Sprawdzanie DL Streamera…")
        try:
            self.pipeline, self.backend = DlsGuiPipeline(ROOT / "models", key[0], key[1], key[2]), "dlstreamer"
        except RuntimeError:   # no DL Streamer plugins and no Docker: use the Python engine
            self.pipeline = None
        if self.pipeline is None:
            from ev_pipeline.gui_backend import GuiPipeline   # pulls in ultralytics/PyTorch (ByteTrack)
            self.status.emit("loading", "Ładowanie modeli…")
            self.pipeline, self.backend = GuiPipeline(ROOT / "models", key[0], key[1], key[2]), "python"
        self.key = key

    def preload(self, opts: dict) -> None:
        """Check DL Streamer and warm it up when the app starts.

        One short run on a synthetic clip compiles YOLO (GPU), the embedder (NPU) and the TCN
        into the OpenVINO cache, so the first analysis starts without that delay.
        """
        try:
            self._load(opts)
            if hasattr(self.pipeline, "warmup"):   # the Python engine compiles its models when it loads
                self.status.emit("loading", "Rozgrzewanie modeli…")
                self.pipeline.warmup()
            self.status.emit("ready", self.pipeline.info)
        except Exception as e:  # noqa: BLE001
            self.status.emit("ready", f"{type(e).__name__}: {e}")  # run() will retry and report the error

    def run(self, path: str, opts: dict) -> None:
        """Process ``path`` at the video pace (live view); models are loaded on start-up."""
        try:
            self._load(opts)
            self.status.emit("running", self.pipeline.info)
            stats = self.pipeline.process(path, ROOT / "output" / "app", write_video=bool(opts["write_video"]),
                                          realtime=True, hook=self._hook)
            stats["interrupted"] = self.stop_flag
            self.finished.emit(stats)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")

    def _hook(self, frame, state: dict) -> bool:
        """Forward the state and the raw frame (live view) to the GUI thread; returning False stops the pipeline."""
        state["_frame"] = bgr_to_qimage(frame)
        self.state.emit(state)
        while self.pause_flag and not self.stop_flag:  # paused from the GUI; FPS excludes this wait
            time.sleep(0.03)
        return not self.stop_flag


# ---------------------------------------------------------------- painted widgets
class Bar(QWidget):
    """Thin rounded progress / seek bar; emits ``seek`` with a fraction when clicked or dragged."""

    seek = Signal(float)

    def __init__(self, height: int, track: str | None = None, fill: str | None = None, clickable: bool = False):
        """Create a bar with fixed colours (``None`` = theme colours)."""
        super().__init__()
        self.h, self.track, self.fill, self.clickable = height, track, fill, clickable
        self.value = 0.0
        self.setFixedHeight(max(height, 14 if clickable else height))
        if clickable:
            self.setCursor(Qt.PointingHandCursor)

    def set_value(self, v: float) -> None:
        """Set the filled fraction."""
        self.value = max(0.0, min(1.0, v))
        self.update()

    def paintEvent(self, _):  # noqa: N802
        """Draw the track and the filled part."""
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        y = (self.height() - self.h) / 2
        rad = self.h / 2
        p.setPen(Qt.NoPen)
        p.setBrush(qc(self.track or T["track_bg"]))
        p.drawRoundedRect(QRectF(0, y, self.width(), self.h), rad, rad)
        if self.value > 0:
            g = QLinearGradient(0, 0, max(1, self.width() * self.value), 0)
            g.setColorAt(0, qc(T["acc_end"] if self.fill is None else "#2563EB"))
            g.setColorAt(1, qc(self.fill or T["acc2"]))
            p.setBrush(g)
            p.drawRoundedRect(QRectF(0, y, self.width() * self.value, self.h), rad, rad)
        if self.clickable:  # round knob, as in the design
            x = min(max(6.0, self.width() * self.value), self.width() - 6.0)
            p.setBrush(QColor("#FFFFFF"))
            p.setPen(QPen(qc("#2563EB", 0.35), 3))
            p.drawEllipse(QPointF(x, self.height() / 2), 6, 6)

    def mousePressEvent(self, e):  # noqa: N802
        """Seek to the clicked position."""
        if self.clickable:
            self.seek.emit(max(0.0, min(1.0, e.position().x() / max(1, self.width()))))

    mouseMoveEvent = mousePressEvent


def type_color(vtype: str | None) -> str:
    """Theme colour of a vehicle type (timeline, legend)."""
    return T.get(f"t_{vtype}", T["t_emergency"])


class Timeline(QWidget):
    """Detection timeline: one coloured interval per event, playhead, time ticks; click to seek."""

    seek = Signal(float)
    resized = Signal()
    LABELS = {"emergency_vehicle_detected": "Pojazd", "warning_lights_detected": "Światła"}
    TIPS = {"emergency_vehicle_detected": "Pojazd uprzywilejowany", "warning_lights_detected": "Światła ostrzegawcze"}

    def __init__(self):
        """Create an empty timeline."""
        super().__init__()
        self.span: tuple[float, float] | None = None   # track x-range (aligned with the player's seek bar)
        self.setMinimumHeight(68)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.events: list[dict] = []
        self._lanes: list[tuple[QRectF, str]] = []   # hit boxes for the hover tooltips
        self.alarms: dict[str, list[dict]] = {}
        self.gutter = 0
        self.duration = 1.0
        self.pos_s = 0.0

    def set_data(self, events: list[dict], duration: float, alarms: dict[str, list[dict]]) -> None:
        """Set vehicle events, alarm intervals and the video length."""
        self.events, self.duration = events, max(duration, 1e-3)
        self.alarms = alarms
        font = QFont(self.font())
        font.setPixelSize(11)
        metrics = QFontMetrics(font)
        self.gutter = max((metrics.horizontalAdvance(t) + 26 for t in [*self.LABELS.values(), "Wykrycia"]), default=0)
        self.setMinimumHeight(68 + 20 * len(alarms))
        self.update()

    def set_span(self, x0: float, x1: float) -> None:
        """Draw the time axis between ``x0`` and ``x1`` (widget coordinates)."""
        if (x0, x1) != self.span:
            self.span = (x0, x1)
            self.update()

    def _track(self) -> tuple[float, float]:
        if self.span and self.span[1] - self.span[0] > 20:
            return self.span[0], self.span[1] - self.span[0]
        return self.gutter, max(1, self.width() - self.gutter)

    def resizeEvent(self, e):  # noqa: N802
        """Ask the owner to realign the track."""
        super().resizeEvent(e)
        self.resized.emit()

    def set_pos(self, t: float) -> None:
        """Move the playhead."""
        self.pos_s = t
        self.update()

    def paintEvent(self, _):  # noqa: N802
        """Draw the event track, intervals, playhead and tick labels."""
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        left, w = self._track()
        top = 13 + 20 * len(self.alarms)
        p.setPen(Qt.NoPen)
        p.setBrush(qc(T["track_bg"]))
        p.drawRoundedRect(QRectF(left, top, w, 28), 6, 6)
        f = QFont(self.font())
        f.setPixelSize(11)
        p.setFont(f)
        self._lanes = []
        fm11 = QFontMetrics(f)

        def row_label(text: str, yc: float, color: str) -> None:
            tw = fm11.horizontalAdvance(text)
            p.setPen(qc(T["muted"]))
            p.drawText(QRectF(0, yc - 8, left - 10, 16), Qt.AlignVCenter | Qt.AlignRight, text)
            p.setPen(Qt.NoPen)
            p.setBrush(qc(color))
            p.drawEllipse(QPointF(left - 10 - tw - 8, yc), 3.5, 3.5)

        for i, (key, intervals) in enumerate(self.alarms.items()):
            y = 4 + 20 * i
            color = T["accent"] if i == 0 else T["amber"]
            row_label(self.LABELS.get(key, key), y + 7, color)
            p.setBrush(qc(T["track_bg"]))
            p.drawRoundedRect(QRectF(left, y, w, 14), 7, 7)
            p.setBrush(qc(color))
            for span in intervals:
                x0 = left + w * span["start_s"] / self.duration
                x1 = min(left + w, max(x0 + 2, left + w * span["end_s"] / self.duration))
                r = QRectF(x0, y, x1 - x0, 14)
                p.drawRoundedRect(r, 7, 7)
                self._lanes.append((r.adjusted(-2, -3, 2, 3), f"{self.TIPS.get(key, key)}: "
                                    f"{mmss_cs(span['start_s'])} – {mmss_cs(span['end_s'])}"))
        row_label("Wykrycia", top + 14, T["ok"])
        lanes: list[float] = []          # greedy lane assignment so overlapping events stay visible
        placed = []
        for e in sorted(self.events, key=lambda e: e["start_s"]):
            lane = next((i for i, end in enumerate(lanes) if end < e["start_s"]), None)
            if lane is None:
                lanes.append(0.0)
                lane = len(lanes) - 1
            lanes[lane] = e["end_s"]
            placed.append((lane, e))
        n_l = max(1, len(lanes))
        gap = min(2, 14 / n_l)
        lh = (28 - gap * (n_l - 1)) / n_l
        for lane, e in placed:
            x0 = left + w * e["start_s"] / self.duration
            x1 = max(x0 + 6, left + w * e["end_s"] / self.duration)
            p.setBrush(qc(T["ok"]))
            r = QRectF(x0, top + lane * (lh + gap), min(x1, left + w) - x0, lh)
            p.drawRoundedRect(r, min(4, lh / 2), min(4, lh / 2))
            self._lanes.append((r.adjusted(-2, -1, 2, 1), f"{e.get('type_name', 'Pojazd')}: "
                                f"{mmss_cs(e['start_s'])} – {mmss_cs(e['end_s'])}"))
        x = left + w * min(1.0, self.pos_s / self.duration)
        p.setBrush(qc(T["playhead"]))
        p.drawRoundedRect(QRectF(x - 1, 0, 2, top + 39), 1, 1)
        p.drawEllipse(QPointF(x, 1.5), 3.5, 3.5)
        f.setPixelSize(10)
        p.setFont(f)
        p.setPen(qc(T["faint"]))
        f.setFamilies(["JetBrains Mono", "Consolas"])
        p.setFont(f)
        fm = QFontMetrics(f)
        n = max(1, min(5, int(w // (fm.horizontalAdvance("00:00") + 24))))  # ticks never overlap
        short = self.duration < 5
        if short:
            n = max(1, min(n, int(self.duration / 0.5)))
        for i in range(n + 1):
            t = self.duration * i / n
            s = f"{t:.1f} s".replace(".", ",") if short else mmss(t)
            tw = fm.horizontalAdvance(s)
            tx = left + min(max(0, w * i / n - tw / 2), w - tw)
            p.drawText(QPointF(tx, top + 53), s)

    def mousePressEvent(self, e):  # noqa: N802
        """Seek to the clicked time."""
        left, width = self._track()
        relative = (e.position().x() - left) / width
        self.seek.emit(self.duration * max(0.0, min(1.0, relative)))

    def mouseMoveEvent(self, e):  # noqa: N802
        """Drag to seek; hover over a bar shows what it is and when."""
        if e.buttons() & Qt.LeftButton:
            self.mousePressEvent(e)
            return
        pos = e.position()
        tip = next((t for r, t in reversed(self._lanes) if r.contains(pos)), "")
        if tip:
            QToolTip.showText(e.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()


def _pill(p: QPainter, x: float, y: float, text: str, bg: str, fg: str, size: int, weight, pad: int = 10,
          height: int = 28, radius: int = 4) -> QRectF:
    """Draw a filled rounded label and return its rectangle."""
    f = QFont(p.font())
    f.setPixelSize(size)
    f.setWeight(weight)
    p.setFont(f)
    tw = QFontMetrics(f).horizontalAdvance(text)
    r = QRectF(x, y, tw + 2 * pad, height)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(bg))
    p.drawRoundedRect(r, radius, radius)
    p.setPen(QColor(fg))
    p.drawText(r, Qt.AlignCenter, text)
    return r


class VideoCanvas(QWidget):
    """Video frame with the results overlays (vehicle boxes, light-bar boxes and labels)."""

    double_clicked = Signal()

    def mouseDoubleClickEvent(self, e):  # noqa: N802
        """Double click toggles full screen."""
        if e.button() == Qt.LeftButton:
            self.double_clicked.emit()

    def __init__(self):
        """Create an empty canvas."""
        super().__init__()
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.img: QImage | None = None
        self.objs: list[dict] = []
        self.caption = ""
        self.alarms: dict[str, bool] = {}

    def set_frame(self, img: QImage | None, objs: list[dict], caption: str, alarms: dict[str, bool]) -> None:
        """Show a frame, its overlay objects and both alarm states."""
        self.img, self.objs, self.caption, self.alarms = img, objs, caption, alarms
        self.update()

    def paintEvent(self, _):  # noqa: N802
        """Draw the letterboxed frame and overlays in the style of the Figma results screen."""
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        clip = QPainterPath()
        W, H = self.width(), self.height()
        clip.addRoundedRect(QRectF(0, 0, W, H + 12), 12, 12)
        p.setClipPath(clip)
        if not self.window().isFullScreen():
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(self.rect()).adjusted(0, 0, 0, 24), 20, 20)
            p.setClipPath(clip)
        p.fillRect(self.rect(), QColor(OV_DARK))
        if self.img is None:
            return
        iw, ih = self.img.width(), self.img.height()
        s = min(W / iw, H / ih)
        dw, dh = iw * s, ih * s
        ox, oy = (W - dw) / 2, (H - dh) / 2
        p.drawImage(QRectF(ox, oy, dw, dh), self.img)

        def m(b):
            return QRectF(ox + b[0] * s, oy + b[1] * s, (b[2] - b[0]) * s, (b[3] - b[1]) * s)

        active_conf = None
        for o in self.objs:
            r = m(o["box"])
            color = OV_OK if o["active"] else OV_NEU
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(color), 2))
            p.drawRoundedRect(r, 4, 4)
            name = TYPE_NAMES.get(o["type"], "Pojazd uprzywilejowany")
            text = f"{name}  ·  {o['ep']:.2f}" if o["type"] else name
            ly = r.top() - 34 if r.top() > 40 else r.bottom() + 6
            _pill(p, r.left(), ly, text, color if o["active"] else "#263246",
                  OV_OK_TEXT if o["active"] else OV_NEU, 11, QFont.DemiBold, pad=9)
            if o["active"]:
                conf = o.get("conf", o["lp"])
                active_conf = max(active_conf or 0.0, conf)
                if o.get("bar"):
                    b = m(o["bar"])
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor(OV_BAR), 2))
                    p.drawRoundedRect(b, 2, 2)
                    # leader line from the light bar to its label (right of the vehicle box)
                    lx, ly2 = r.right() + 8, b.center().y() + 35
                    p.setPen(QPen(QColor(OV_BAR), 2))
                    p.drawLine(QPointF(b.right(), b.center().y()), QPointF(lx - 2, b.center().y()))
                    p.drawLine(QPointF(lx - 2, b.center().y()), QPointF(lx - 2, ly2))
                    p.drawLine(QPointF(lx - 2, ly2), QPointF(lx + 6, ly2))
                    _pill(p, min(lx + 6, W - 190), ly2 - 14, f"Światła aktywne · {conf:.2f}", OV_BAR,
                          OV_BAR_TEXT, 11, QFont.DemiBold, pad=12, height=29)
        _pill(p, ox + 16, oy + 16, self.caption, OV_DARK, "#f3f6fc", 10, QFont.Medium, pad=11, height=27, radius=5)
        # alarm states are shown next to the video (results) or not at all; the picture stays clean


class Player(QWidget):
    """Plays the analysed video with overlays; play/pause, seek bar, speed and full screen.

    In live mode frames come from the running analysis. Play/pause then pauses the analysis, and the
    seek bar rewinds through the part that is already analysed; play returns to the live picture.
    """

    position = Signal(float)
    live_paused = Signal(bool)   # live mode: the user paused (True) or resumed (False) the analysis
    resized = Signal()

    def __init__(self):
        """Create the player and its control bar."""
        super().__init__()
        self.cap = None
        self.log: AnalysisLog | None = None
        self.index = 0
        self.speed = 1.0
        self.live = False
        self.live_index = -1
        self.reviewing = False
        self.aspect_fit = False   # True: video height follows the width (no bars), capped by ``max_video_h``
        self.max_video_h = 10_000
        self._home = None         # (layout, index, stretch) while the player is full screen
        # Playback follows the wall clock (precise timer, late frames skipped without decoding),
        # so videos play at their real pace instead of slowing down and stuttering.
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self._on_timer)
        self._clock: tuple[float, int] | None = None   # (start time, start frame) of the running playback
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.canvas = VideoCanvas()
        self.canvas.double_clicked.connect(self._fullscreen)
        lay.addWidget(self.canvas, 1)
        bar = frame("playerBar")
        bar.setFixedHeight(56)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(18, 0, 18, 0)
        bl.setSpacing(14)
        self.btn_play = QPushButton()
        self.btn_play.setObjectName("playerBtn")
        self.btn_play.setFixedSize(36, 36)
        self.btn_play.setToolTip("Odtwórz / wstrzymaj (Spacja)")
        self.btn_play.setCursor(Qt.PointingHandCursor)
        self.btn_play.clicked.connect(self.toggle)
        self.lbl_t = label("00:00", "playerTime")
        self.seekbar = Bar(4, PLAYER_TRACK, PLAYER_FILL, clickable=True)
        self.seekbar.seek.connect(lambda f: self.seek_frame(int(f * max(1, self._count() - 1))))
        self.seekbar.setToolTip("Przewiń (← / → o 5 s)")
        self.lbl_d = label("00:00", "playerDur")
        self.btn_speed = QPushButton("1×")
        self.btn_speed.setObjectName("playerTxt")
        self.btn_speed.setFixedSize(52, 36)
        self.btn_speed.setCursor(Qt.PointingHandCursor)
        self.btn_speed.setToolTip("Prędkość odtwarzania")
        menu = QMenu(self.btn_speed)
        group = QActionGroup(menu)
        for sp in SPEEDS:
            act = menu.addAction(f"{sp:g}×".replace(".", ","))
            act.setCheckable(True)
            act.setChecked(sp == 1.0)
            group.addAction(act)
            act.triggered.connect(lambda _=False, v=sp: self.set_speed(v))
        self.btn_speed.setMenu(menu)
        self.btn_full = QPushButton()
        self.btn_full.setObjectName("playerBtn")
        set_icon(self.btn_full, "max", "#FFFFFF", 16)
        self.btn_full.setCursor(Qt.PointingHandCursor)
        self.btn_full.setFixedSize(36, 36)
        self.btn_full.setToolTip("Pełny ekran (F)")
        self.btn_full.clicked.connect(self._fullscreen)
        bl.addWidget(self.btn_play)
        bl.addWidget(self.lbl_t)
        bl.addWidget(self.seekbar, 1)
        bl.addWidget(self.lbl_d)
        bl.addSpacing(10)
        bl.addWidget(self.btn_speed)
        bl.addSpacing(10)
        bl.addWidget(self.btn_full)
        lay.addWidget(bar)
        self._play_icon(True)

    def _play_icon(self, paused: bool) -> None:
        """Play icon while paused, pause icon while playing."""
        set_icon(self.btn_play, "play" if paused else "pause", "#FFFFFF", 16)

    def _count(self) -> int:
        return max(self.log.total_frames, len(self.log.frames)) if self.log else 1

    def resizeEvent(self, e):  # noqa: N802
        """In aspect-fit mode keep the video area at the aspect ratio of the video."""
        if self.aspect_fit and self._home is None:
            w, h = self.log.size if self.log and all(self.log.size) else (16, 9)
            self.canvas.setFixedHeight(max(240, min(int(self.width() * h / w), self.max_video_h)))
        super().resizeEvent(e)
        self.resized.emit()

    def start_live(self, log: AnalysisLog) -> None:
        """Show the frames of a running analysis as they arrive."""
        self.load(log, first_frame=False)
        self.live, self.live_index, self.reviewing = True, -1, False
        self._play_icon(False)

    def push_live(self, img: QImage, idx: int) -> None:
        """Show the newest analysed frame (unless the user is looking at an earlier one)."""
        self.live_index = idx
        if self.reviewing:
            return
        self.index = idx
        t = idx / self.log.fps
        objs = self.log.frames[idx] if idx < len(self.log.frames) else []
        self.canvas.set_frame(img, objs, f"●  {self.log.path.stem.upper()}   /   {mmss(t)}", {})
        self.lbl_t.setText(mmss(t))
        self.seekbar.set_value(idx / max(1, self._count() - 1))

    def end_live(self) -> None:
        """The analysis has finished: switch to normal playback."""
        self.live, self.reviewing = False, False
        self._play_icon(True)
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.index + 1)

    def load(self, log: AnalysisLog, first_frame: bool = True) -> None:
        """Open the video of an analysis and show its first frame."""
        self.live = False
        self.pause()
        if self.cap is not None:
            self.cap.release()
        self.log = log
        self.cap = cv2.VideoCapture(str(log.path))
        self.lbl_d.setText(mmss(log.duration_s))
        if first_frame:
            self.seek_frame(0)
        else:
            self.index = 0
            self.lbl_t.setText("00:00")
            self.seekbar.set_value(0)
            self.canvas.set_frame(None, [], "", {})

    def seek_frame(self, idx: int) -> None:
        """Jump to a frame index."""
        if self.cap is None:
            return
        if self.live:  # rewind inside the analysed part; this pauses the analysis
            if self.live_index < 0:
                return
            idx = min(idx, self.live_index)
            if not self.reviewing:
                self.reviewing = True
                self._play_icon(True)
                self.live_paused.emit(True)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
        self.index = max(0, idx) - 1
        self._tick(advance_only=True)
        if self.timer.isActive():
            self._clock = (time.perf_counter(), self.index)

    def seek_time(self, t: float) -> None:
        """Jump to a time in seconds."""
        if self.log:
            self.seek_frame(int(t * self.log.fps))

    def toggle(self) -> None:
        """Play or pause (in live mode: pause or resume the analysis)."""
        if self.live:
            paused = self.btn_play.text() == "Ⅱ"
            self.reviewing = paused
            self._play_icon(paused)
            self.live_paused.emit(paused)
            return
        if self.timer.isActive():
            self.pause()
        elif self.cap is not None:
            if self.index >= self._count() - 1:
                self.seek_frame(0)
            self._start_timer()
            self._play_icon(False)

    def pause(self) -> None:
        """Stop playback."""
        self.timer.stop()
        if not self.live:
            self._play_icon(True)

    def set_speed(self, speed: float) -> None:
        """Playback speed of the analysed video (the live analysis always runs at the video pace)."""
        self.speed = speed
        for act in self.btn_speed.menu().actions():
            act.setChecked(act.text() == f"{speed:g}×".replace(".", ","))
        self.btn_speed.setText(f"{self.speed:g}×".replace(".", ","))
        if self.timer.isActive():
            self._start_timer()

    def _fullscreen(self) -> None:
        """Show only the video (with its control bar) full screen; Esc, F or a double click returns."""
        if self._home is None:
            lay = self.parentWidget().layout()
            idx = lay.indexOf(self)
            self._home = (lay, idx, lay.stretch(idx))
            self.setParent(None)
            self.setObjectName("fullPlayer")
            self.setAttribute(Qt.WA_StyledBackground, True)
            self.setStyleSheet("QWidget#fullPlayer { background:#000; }")
            self.canvas.setMinimumHeight(240)
            self.canvas.setMaximumHeight(16777215)
            self.showFullScreen()
            self.btn_full.setToolTip("Zamknij pełny ekran (Esc)")
        else:
            lay, idx, stretch = self._home
            self._home = None
            self.showNormal()
            self.setStyleSheet("")
            lay.insertWidget(idx, self, stretch)
            self.show()
            self.btn_full.setToolTip("Pełny ekran (F)")
            self.resizeEvent(QResizeEvent(self.size(), self.size()))
            self.window().activateWindow()

    def keyPressEvent(self, e):  # noqa: N802
        """Keys while the player is full screen (the main window shortcuts do not reach it)."""
        if self._home is None:
            return super().keyPressEvent(e)
        k = e.key()
        if k in (Qt.Key_Escape, Qt.Key_F):
            self._fullscreen()
        elif k == Qt.Key_Space:
            self.toggle()
        elif k in (Qt.Key_Left, Qt.Key_Right) and self.log is not None:
            self.seek_frame(int(self.index + (5 if k == Qt.Key_Right else -5) * self.log.fps))
        else:
            super().keyPressEvent(e)

    def _start_timer(self) -> None:
        """Start playback at the video pace (times the playback speed) from the current frame."""
        self._clock = (time.perf_counter(), self.index)
        self.timer.start(max(4, int(250 / (self.log.fps * self.speed))))  # four checks per frame

    def _on_timer(self) -> None:
        """Show the frame due now; frames that are already late are skipped (grabbed, not decoded)."""
        if self._clock is None or self.log is None:
            return
        t0, i0 = self._clock
        due = i0 + int((time.perf_counter() - t0) * self.log.fps * self.speed)
        for _ in range(due - self.index - 1):
            if self.cap is None or not self.cap.grab():
                break
            self.index += 1
        if due > self.index:
            self._tick()

    def _tick(self, advance_only: bool = False) -> None:
        ok, img = self.cap.read() if self.cap is not None else (False, None)
        if not ok:
            self.pause()
            return
        self.index += 1
        objs = self.log.frames[self.index] if self.index < len(self.log.frames) else []
        t = self.index / self.log.fps
        self.canvas.set_frame(bgr_to_qimage(img), objs, f"●  {self.log.path.stem.upper()}   /   {mmss(t)}", {})
        self.lbl_t.setText(mmss(t))
        self.seekbar.set_value(self.index / max(1, self._count() - 1))
        self.position.emit(t)


class JsonHighlighter(QSyntaxHighlighter):
    """Colours keys, strings, numbers and literals of the JSON view (theme colours at paint time)."""

    RULES = ((r'"[^"]*"(?=\s*:)', "acc2"), (r':\s*"[^"]*"', "ok"), (r"-?\b\d+(\.\d+)?\b", "amber"),
             (r"\b(true|false|null)\b", "red"))

    def highlightBlock(self, text):  # noqa: N802
        """Apply the rules to one line."""
        for pattern, token in self.RULES:
            fmt = QTextCharFormat()
            fmt.setForeground(qc(T[token]))
            for m in re.finditer(pattern, text):
                start = m.start() + (text[m.start():m.end()].find('"') if token == "ok" else 0)
                self.setFormat(start, m.end() - start, fmt)


def challenge_json(line: str) -> str:
    """One JSONL row in the output format of the challenge brief: ``emergency_active`` and ``vehicles``
    (``confidence``, ``box_2d`` and the stretch-goal ``lightbar_box_2d``), with box lists on one line."""
    d = json.loads(line)
    vehicles = []
    for v in d.get("vehicles") or []:
        item = {"confidence": v.get("confidence"), "box_2d": v.get("box_2d")}
        if v.get("lightbar_box_2d") is not None:
            item["lightbar_box_2d"] = v["lightbar_box_2d"]
        vehicles.append(item)
    text = json.dumps({"emergency_active": bool(d.get("emergency_active")), "vehicles": vehicles},
                      indent=2, ensure_ascii=False)
    return re.sub(r"\[\s+([-\d.eE,\s]+?)\s+\]",
                  lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]", text)


_THUMBS: dict[tuple, QPixmap] = {}


def thumbnail(path: Path, t: float, w: int = 96, h: int = 60, badge: str = "") -> QPixmap:
    """Rounded still of ``path`` at ``t`` seconds with an optional corner ``badge`` (cached; dark tile
    when the video cannot be read)."""
    key = (str(path), round(t, 1), w, h, badge)
    if key not in _THUMBS:
        img = None
        try:
            cap = cv2.VideoCapture(str(path))
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
            ok, fr = cap.read()
            cap.release()
            if ok:
                img = bgr_to_qimage(fr)
        except Exception:  # noqa: BLE001 - a missing thumbnail must not break the list
            img = None
        pm = QPixmap(w * 2, h * 2)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w * 2, h * 2), 18, 18)
        p.setClipPath(clip)
        p.fillRect(pm.rect(), QColor(OV_DARK))
        if img is not None:
            sc = max(w * 2 / img.width(), h * 2 / img.height())
            dw, dh = img.width() * sc, img.height() * sc
            p.drawImage(QRectF((w * 2 - dw) / 2, (h * 2 - dh) / 2, dw, dh), img)
        if badge:
            f = QFont("JetBrains Mono")
            f.setPixelSize(20)
            f.setWeight(QFont.Medium)
            p.setFont(f)
            tw = QFontMetrics(f).horizontalAdvance(badge)
            r = QRectF(w * 2 - tw - 28, h * 2 - 40, tw + 18, 32)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(5, 10, 22, 190))
            p.drawRoundedRect(r, 8, 8)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(r, Qt.AlignCenter, badge)
        p.end()
        pm.setDevicePixelRatio(2)
        _THUMBS[key] = pm
    return _THUMBS[key]


class SidePanel(QFrame):
    """Side column flush with the window that folds to a narrow strip with a short slide animation.

    The content keeps its full width and is clipped while the column narrows, so nothing reflows.
    """

    stepped = Signal()

    def __init__(self, title: str, side: str, width: int):
        """Create a panel docked on ``side`` (``left`` or ``right``) with ``width`` px when open."""
        super().__init__()
        self.setObjectName("panelL" if side == "left" else "panelR")
        self.side, self.full, self.mini, self.expanded = side, width, 52, True
        self.setFixedWidth(width)
        self.inner = QWidget(self)
        self.inner.setObjectName("panelInner")
        v = QVBoxLayout(self.inner)
        v.setContentsMargins(16, 20, 16, 16)
        v.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.title = label(title, "h8")
        self.btn = QPushButton()
        self.btn.setObjectName("panelBtn")
        self.btn.setFixedSize(32, 32)
        self.btn.setCursor(Qt.PointingHandCursor)
        self.btn.clicked.connect(self.toggle)
        if side == "left":
            head.addWidget(self.title)
            head.addStretch(1)
            head.addWidget(self.btn)
        else:
            head.addWidget(self.btn)
            head.addWidget(self.title)
            head.addStretch(1)
        v.addLayout(head)
        self.body = QWidget()
        self.body.setObjectName("panelInner")
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(0, 0, 0, 0)
        self.body_lay.setSpacing(12)
        v.addWidget(self.body, 1)
        v.addStretch(0)   # keeps the header at the top while the body is folded away
        self.anim = QVariantAnimation(self)
        self.anim.setDuration(220)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(self._step)
        self.anim.finished.connect(self._done)
        self._icon()

    def _icon(self) -> None:
        opens_left = (self.side == "left") == self.expanded
        set_icon(self.btn, "chevL" if opens_left else "chevR", T["muted"], 16)
        self.btn.setToolTip(("Schowaj " if self.expanded else "Pokaż ") + self.title.text().lower())

    def refresh(self) -> None:
        """Recolour the button icon (theme change)."""
        self._icon()

    def toggle(self) -> None:
        """Fold or unfold the panel."""
        self.set_expanded(not self.expanded)

    def set_expanded(self, on: bool, animate: bool = True) -> None:
        """Open (``True``) or fold the panel."""
        if on == self.expanded and not self.anim.state():
            return
        self.expanded = on
        self._icon()
        if on:
            self.body.show()
            self.title.show()
        target = self.full if on else self.mini
        if not animate:
            self.setFixedWidth(target)
            self._done()
            return
        self.anim.stop()
        self.anim.setStartValue(self.width())
        self.anim.setEndValue(target)
        self.anim.start()

    def _step(self, v) -> None:
        self.setFixedWidth(int(v))
        self.stepped.emit()

    def _done(self) -> None:
        if not self.expanded:
            self.body.hide()
            self.title.hide()
        self.stepped.emit()

    def resizeEvent(self, e):  # noqa: N802
        """Keep the content at full width; the left panel slides out to the left, the right one to the right."""
        super().resizeEvent(e)
        self.inner.resize(self.full, self.height())
        self.inner.move(self.width() - self.full if self.side == "left" else 0, 0)


class StatsRow(QWidget):
    """Captioned values in a row (live analysis: FPS, frame, time left)."""

    def __init__(self):
        """Create an empty row."""
        super().__init__()
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(20)
        self.cells: list[tuple[QLabel, QLabel]] = []

    def set(self, items: list[tuple[str, str]]) -> None:
        """Show ``(caption, value)`` pairs; cells are reused so the row does not flicker."""
        if len(items) != len(self.cells):
            while self.lay.count():
                it = self.lay.takeAt(0)
                if it.widget():
                    it.widget().deleteLater()
            self.cells = []
            for i in range(len(items)):
                if i:
                    sep = frame("vline")
                    sep.setFixedSize(1, 28)
                    self.lay.addWidget(sep)
                box = QVBoxLayout()
                box.setSpacing(0)
                cap = label("", "tileCap")
                val = tabular(label("", "statVal"))
                box.addWidget(cap)
                box.addWidget(val)
                holder = QWidget()
                holder.setLayout(box)
                box.setContentsMargins(0, 0, 0, 0)
                self.lay.addWidget(holder)
                self.cells.append((cap, val))
        for (cap, val), (c, v) in zip(self.cells, items):
            cap.setText(c)
            val.setText(v)


class Clickable(QFrame):
    """Frame that emits ``clicked``."""

    clicked = Signal()

    def mousePressEvent(self, e):  # noqa: N802
        """Emit ``clicked`` on a left click."""
        if e.button() == Qt.LeftButton:
            self.clicked.emit()


class ListRow(Clickable):
    """Recording in the results list; its delete button shows on hover (always on the selected row)."""

    def __init__(self):
        """Create an empty row."""
        super().__init__()
        self.rm: QPushButton | None = None

    def sync_rm(self, hover: bool = False) -> None:
        """The delete button stays visible; hover only lifts its contrast (style sheet)."""
        if self.rm is not None:
            self.rm.setVisible(True)

    def enterEvent(self, e):  # noqa: N802
        """Hover: show the delete button."""
        self.sync_rm(True)
        super().enterEvent(e)

    def leaveEvent(self, e):  # noqa: N802
        """Hover ended."""
        self.sync_rm(False)
        super().leaveEvent(e)


class DropZone(QFrame):
    """Upload field (Figma: "Pole wyboru nagrania") that accepts dropped video files."""

    dropped = Signal(str)

    def __init__(self):
        """Create the drop zone."""
        super().__init__()
        self.setObjectName("drop")
        self.setAcceptDrops(True)

    def dragEnterEvent(self, e):  # noqa: N802
        """Highlight while a file is dragged over."""
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.setProperty("hover", True)
            repolish(self)

    def dragLeaveEvent(self, _):  # noqa: N802
        """Remove the highlight."""
        self.setProperty("hover", False)
        repolish(self)

    def dropEvent(self, e):  # noqa: N802
        """Emit the first dropped local file."""
        self.dragLeaveEvent(None)
        for u in e.mimeData().urls():
            if u.isLocalFile():
                self.dropped.emit(u.toLocalFile())
                break


class _Gutter(QWidget):
    """Left margin of ``JsonView`` with the frame numbers."""

    def __init__(self, view: "JsonView"):
        """Attach to ``view``."""
        super().__init__(view)
        self.view = view

    def sizeHint(self):  # noqa: N802
        """Width needed for the longest label."""
        return QSize(self.view.gutter_width(), 0)

    def paintEvent(self, e):  # noqa: N802
        """Delegate painting to the view."""
        self.view.paint_gutter(e)


class JsonView(QPlainTextEdit):
    """Read-only JSONL view; every line is labelled with its frame number ("Klatka N")."""

    def __init__(self):
        """Create an empty view."""
        super().__init__()
        self.setReadOnly(True)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.gutter = _Gutter(self)
        self.blockCountChanged.connect(lambda _n: self.setViewportMargins(self.gutter_width(), 0, 0, 0))
        self.updateRequest.connect(self._scroll_gutter)
        self.setViewportMargins(self.gutter_width(), 0, 0, 0)

    def gutter_width(self) -> int:
        """Width of the frame-number margin."""
        fm = self.fontMetrics()
        return 36 + fm.horizontalAdvance(f"Klatka {max(1, self.blockCount())}")

    def _scroll_gutter(self, rect, dy) -> None:
        if dy:
            self.gutter.scroll(0, dy)
        else:
            self.gutter.update(0, rect.y(), self.gutter.width(), rect.height())

    def changeEvent(self, e):  # noqa: N802
        """The style sheet sets the font after construction: resize the margin then."""
        super().changeEvent(e)
        if e.type() in (e.Type.FontChange, e.Type.StyleChange):
            self.setViewportMargins(self.gutter_width(), 0, 0, 0)

    def showEvent(self, e):  # noqa: N802
        """Final font is known once shown."""
        super().showEvent(e)
        self.setViewportMargins(self.gutter_width(), 0, 0, 0)

    def resizeEvent(self, e):  # noqa: N802
        """Keep the margin beside the text."""
        super().resizeEvent(e)
        cr = self.contentsRect()
        self.gutter.setGeometry(cr.left(), cr.top(), self.gutter_width(), cr.height())

    def paint_gutter(self, e) -> None:
        """Draw "Klatka N" next to each visible line."""
        p = QPainter(self.gutter)
        p.fillRect(e.rect(), qc(T["hover"]))
        p.setPen(qc(T["faint"]))
        p.setFont(self.font())
        block = self.firstVisibleBlock()
        top = self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        h = self.fontMetrics().height()
        while block.isValid() and top <= e.rect().bottom():
            if block.isVisible():
                p.drawText(QRectF(0, top, self.gutter.width() - 14, h), Qt.AlignRight | Qt.AlignVCenter,
                           f"Klatka {block.blockNumber() + 1}")
            top += self.blockBoundingRect(block).height()
            block = block.next()


class JsonDialog(QDialog):
    """Whole per-frame JSON file (JSONL, one line per frame) on the full screen; the current frame is marked."""

    def __init__(self, parent, path: Path, lines: list[str], current: int):
        """Show ``lines`` of ``path`` and scroll to the line of frame ``current``."""
        super().__init__(parent)
        self.setWindowTitle(f"JSON klatek – {path.name}")
        self.setStyleSheet(f"QDialog {{ background:{T['menu']}; }}")
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 24)
        v.setSpacing(12)
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(label(path.name, "dlgTitle"))
        col.addWidget(label(f"{len(lines)} klatek, jedna linia JSON na klatkę, zapisany w {path.parent}", "body12"))
        head.addLayout(col, 1)
        close = QPushButton("Zamknij")
        close.setObjectName("secondary")
        close.setFixedHeight(40)
        close.setCursor(Qt.PointingHandCursor)
        close.setToolTip("Zamknij (Esc)")
        close.clicked.connect(self.accept)
        head.addWidget(close, 0, Qt.AlignTop)
        v.addLayout(head)
        text = JsonView()
        text.setStyleSheet("font-size:13px;")
        self.hl = JsonHighlighter(text.document())
        text.setPlainText("\n".join(lines))
        v.addWidget(text, 1)
        if 0 <= current < len(lines):   # mark and show the frame that is on screen
            block = text.document().findBlockByNumber(current)
            sel = QTextEdit.ExtraSelection()
            sel.format.setBackground(qc(T["accent"], 0.22))
            sel.format.setProperty(QTextFormat.FullWidthSelection, True)
            sel.cursor = QTextCursor(block)
            text.setExtraSelections([sel])
            text.setTextCursor(QTextCursor(block))
            text.centerCursor()
        text.horizontalScrollBar().setValue(0)   # lines start at their beginning


class SettingsDialog(QDialog):
    """Device settings (apply to the next analysis)."""

    def __init__(self, parent, opts: dict, devs: list[str]):
        """Create the dialog pre-filled with ``opts``."""
        super().__init__(parent)
        self.setWindowTitle("Ustawienia")
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        card = frame("dialog")
        card.setFixedWidth(440)
        sh = QGraphicsDropShadowEffect(card)
        sh.setColor(QColor(0, 0, 0, 120))
        sh.setBlurRadius(40)
        sh.setOffset(0, 12)
        card.setGraphicsEffect(sh)
        outer.addWidget(card)
        v = QVBoxLayout(card)
        v.setContentsMargins(24, 20, 20, 24)
        v.setSpacing(0)
        head = QHBoxLayout()
        head.addWidget(label("Ustawienia", "dlgTitle"))
        head.addStretch(1)
        close = QPushButton()
        close.setObjectName("rowDel")
        close.setFixedSize(32, 32)
        close.setCursor(Qt.PointingHandCursor)
        close.setToolTip("Zamknij (Esc)")
        set_icon(close, "x", T["muted"], 16)
        close.clicked.connect(self.reject)
        head.addWidget(close)
        v.addLayout(head)
        v.addSpacing(4)
        v.addWidget(label("Zmiany obowiązują od następnej analizy.", "body12"))
        v.addSpacing(20)

        avail = [d for d in ("NPU", "GPU", "CPU") if any(a.startswith(d) for a in devs)] or ["CPU"]
        self.det, self.app = QComboBox(), QComboBox()
        for c, key in ((self.det, "det_device"), (self.app, "app_device")):
            c.addItems(avail)
            c.setCurrentText(opts[key] if opts[key] in avail else avail[0])
        self.n = QComboBox()
        self.n.addItems(["1", "2", "3"])
        self.n.setCurrentText(str(opts["detect_every_n"]))
        self.video = QCheckBox("Zapisuj wideo z adnotacjami (output/app)")
        self.video.setChecked(opts["write_video"])
        for title, rows in (("URZĄDZENIA", (("Detektor pojazdów", "YOLO11n", self.det),
                                            ("Sieć typu i świateł", "student + TCN", self.app))),
                            ("ANALIZA", (("Detekcja co N klatek", "1 = każda klatka", self.n),))):
            v.addWidget(label(title, "colHead"))
            v.addSpacing(8)
            for i, (name, hint, combo) in enumerate(rows):
                if i:
                    v.addWidget(hline())
                r = QHBoxLayout()
                r.setContentsMargins(0, 8, 0, 8)
                col = QVBoxLayout()
                col.setSpacing(2)
                col.addWidget(label(name, "text13m"))
                col.addWidget(label(hint, "small"))
                r.addLayout(col, 1)
                combo.setFixedWidth(132)
                combo.setCursor(Qt.PointingHandCursor)
                r.addWidget(combo)
                v.addLayout(r)
            v.addSpacing(16)
        self.video.setCursor(Qt.PointingHandCursor)
        v.addWidget(self.video)
        v.addSpacing(24)
        btns = QHBoxLayout()
        btns.setSpacing(8)
        btns.addStretch(1)
        cancel = QPushButton("Anuluj")
        cancel.setObjectName("secondary")
        cancel.setFixedHeight(40)
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        save = QPushButton("Zapisz")
        save.setObjectName("primary")
        save.setFixedSize(112, 40)
        save.setCursor(Qt.PointingHandCursor)
        save.setDefault(True)
        save.clicked.connect(self.accept)
        btns.addWidget(cancel)
        btns.addWidget(save)
        v.addLayout(btns)

    def values(self) -> dict:
        """Selected options."""
        return {"det_device": self.det.currentText(), "app_device": self.app.currentText(),
                "detect_every_n": int(self.n.currentText()), "write_video": self.video.isChecked()}


# ---------------------------------------------------------------- main window
# ---------------------------------------------------------------- saved analyses ("Moje nagrania")
HISTORY_DIR = ROOT / "output" / "app" / "history"


def save_history(log: AnalysisLog) -> None:
    """Keep a finished analysis so it is listed in "Moje nagrania" after a restart."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        path = HISTORY_DIR / f"{log.added:%Y%m%d_%H%M%S}_{log.path.stem}.pkl"
        log.outputs["history_file"] = str(path)
        with open(path, "wb") as f:
            pickle.dump(log, f)
    except (OSError, pickle.PicklingError):
        pass


def delete_outputs(log: AnalysisLog, keep: list[AnalysisLog]) -> None:
    """Delete the files an analysis wrote (never the source video).

    Outputs are named after the video, so files still used by another listed analysis are kept.
    """
    shared = {str(v) for lg in keep for v in lg.outputs.values() if isinstance(v, str)}
    for key in ("history_file", "annotated_video", "frames_jsonl", "report"):
        f = log.outputs.get(key)
        if f and (key == "history_file" or f not in shared):
            try:
                Path(f).unlink(missing_ok=True)
            except OSError:
                pass


def load_history() -> list[AnalysisLog]:
    """Finished analyses saved by this app (oldest first); recordings that no longer exist are skipped."""
    logs = []
    for p in sorted(HISTORY_DIR.glob("*.pkl")) if HISTORY_DIR.exists() else []:
        try:
            with open(p, "rb") as f:
                log = pickle.load(f)  # noqa: S301 - files written by this app only
        except Exception:  # noqa: BLE001 - an old or broken file is skipped
            continue
        if isinstance(log, AnalysisLog) and log.path.exists():
            log.outputs["history_file"] = str(p)
            logs.append(log)
    return logs


def elide_middle(text: str, w: QLabel, width: int) -> None:
    """Shorten a file name in the middle (keeps the extension) and show the full name as a tooltip."""
    w.setText(QFontMetrics(w.font()).elidedText(text, Qt.ElideMiddle, width))
    w.setToolTip(text)


def mmss_cs(seconds: float) -> str:
    """Format seconds as ``mm:ss.cc``."""
    cs = int(round(max(0.0, seconds) * 100))
    return f"{cs // 6000:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def plural(n: int) -> str:
    """Polish plural of "wykrycie"."""
    if n == 1:
        return "wykrycie"
    return "wykrycia" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else "wykryć"


def tabular(w: QWidget) -> QWidget:
    """Fixed-width digits for counters, clocks and FPS, so the text does not jitter while it changes."""
    f = w.font()
    try:
        f.setFeature(QFont.Tag("tnum"), 1)
        w.setFont(f)
    except (AttributeError, TypeError):  # Qt < 6.7
        pass
    return w


def system_theme() -> str:
    """``dark`` or ``light`` as set in the operating system (dark when unknown)."""
    try:
        return "light" if QApplication.styleHints().colorScheme() == Qt.ColorScheme.Light else "dark"
    except AttributeError:
        return "dark"


class MainWindow(QMainWindow):
    """Two screens: live analysis of a recording and reports of the analysed recordings."""

    start_job = Signal(str, dict)
    preload_job = Signal(dict)

    def __init__(self):
        """Build the window and start the worker thread."""
        super().__init__()
        self.setWindowTitle("aLArmki")
        self.setAcceptDrops(True)
        self.resize(1440, 900)
        self.devs = list(core().available_devices)
        default_dev = "GPU" if any(d.startswith("GPU") for d in self.devs) else "CPU"
        self.opts = {"det_device": default_dev, "app_device": default_dev, "detect_every_n": 1, "write_video": True}
        self.history: list[AnalysisLog] = load_history()
        self.log: AnalysisLog | None = None
        self.result_log: AnalysisLog | None = None
        self.busy = False
        self.models_ready = False
        self._pending: str | None = None
        self.theme_mode = "auto"
        self.panels = {"left": True, "right": True}   # side panels of the results screen
        self.frame_json: list[str] = []

        self.thread = QThread(self)
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.start_job.connect(self.worker.run)
        self.preload_job.connect(self.worker.preload)
        self.worker.state.connect(self.on_state)
        self.worker.status.connect(self.on_status)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.thread.start()
        self.preload_job.emit(dict(self.opts))  # compile and warm up the models right away

        self.backdrop = root = Backdrop()
        rl = QHBoxLayout(root)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self._build_nav())
        self.stack = QStackedWidget()
        self.stack.addWidget(self._page(self._build_analyze()))
        self.stack.addWidget(self._build_results())   # side panels sit flush with the window
        rl.addWidget(self.stack, 1)
        self.setCentralWidget(root)
        self._build_toast(root)

        for seq, fn in ((QKeySequence("Ctrl+O"), self.open_dialog), (QKeySequence(Qt.Key_Space), self._space),
                        (QKeySequence(Qt.Key_Escape), self.cancel),
                        (QKeySequence(Qt.Key_Left), lambda: self._seek_by(-5.0)),
                        (QKeySequence(Qt.Key_Right), lambda: self._seek_by(5.0)),
                        (QKeySequence(Qt.Key_Delete), self._delete_shown),
                        (QKeySequence(Qt.Key_F), self._full_active)):
            a = QAction(self)
            a.setShortcut(seq)
            a.triggered.connect(fn)
            self.addAction(a)
        try:
            QApplication.styleHints().colorSchemeChanged.connect(lambda _s: self.set_theme(self.theme_mode))
        except AttributeError:
            pass
        self.set_theme("auto")
        self._refresh_recent()
        self.go("analyze")
        # "Test 0 ms": show the model status only if loading takes noticeably long
        QTimer.singleShot(200, lambda: self.load_note.setVisible(not self.models_ready))

    # ---------------------------------------------------------- layout
    def _build_nav(self) -> QWidget:
        nav = QWidget()
        nav.setObjectName("nav")
        nav.setAttribute(Qt.WA_StyledBackground, True)
        nav.setFixedWidth(232)
        v = QVBoxLayout(nav)
        v.setContentsMargins(16, 24, 16, 16)
        v.setSpacing(6)
        self.brand = label("", "brand")
        self.brand.setAlignment(Qt.AlignCenter)
        v.addWidget(self.brand)
        v.addSpacing(28)
        self.nav_new = self._nav_item("Detekcja na żywo", lambda: self.go("analyze"),
                                      "Analiza nagrania na żywo (Ctrl+O wybiera plik)")
        self.nav_reports = self._nav_item("Wyniki analiz", self._show_last_report,
                                          "Przeanalizowane nagrania, parametry i JSON")
        self.nav_settings = self._nav_item("Ustawienia", self._settings, "Urządzenia i opcje analizy")
        self.nav_new.icon_name, self.nav_reports.icon_name, self.nav_settings.icon_name = "live", "chart", "sliders"
        v.addWidget(self.nav_new)
        v.addWidget(self.nav_reports)
        v.addWidget(self.nav_settings)
        v.addStretch(1)
        v.addWidget(Skyline())
        v.addSpacing(8)
        seg = frame("seg")
        seg.setFixedHeight(36)
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(3, 3, 3, 3)
        sl.setSpacing(2)
        self.theme_btns = {}
        for mode, text, tip in (("auto", "Auto", "Motyw systemu"), ("light", "Jasny", "Jasny motyw"),
                                ("dark", "Ciemny", "Ciemny motyw")):
            b = QPushButton(text)
            b.setObjectName("segBtn")
            b.setFixedHeight(28)
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            b.setFocusPolicy(Qt.TabFocus)
            b.clicked.connect(lambda _=False, m=mode: self.set_theme(m))
            sl.addWidget(b)
            self.theme_btns[mode] = b
        v.addWidget(seg)
        v.addSpacing(8)
        return nav

    def _nav_icons(self) -> None:
        """Side-bar icons: white on the active item, muted otherwise."""
        for b in (self.nav_new, self.nav_reports, self.nav_settings):
            set_icon(b, b.icon_name, "#FFFFFF" if b.property("active") else T["muted"], 18)

    def _nav_item(self, text: str, fn, tip: str) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("navItem")
        b.setFixedHeight(46)
        b.setToolTip(tip)
        b.setCursor(Qt.PointingHandCursor)
        b.setFocusPolicy(Qt.TabFocus)
        b.clicked.connect(fn)
        return b

    @staticmethod
    def _page(page: QWidget) -> QWidget:
        """Full-width page with an 8 pt grid margin."""
        holder = QWidget()
        holder.setObjectName("page")
        hl = QHBoxLayout(holder)
        hl.setContentsMargins(24, 24, 24, 24)
        hl.addWidget(page, 1)
        return holder

    # ---------------------------------------------------------- screen 1: live analysis
    def _build_analyze(self) -> QWidget:
        page = QWidget()
        page.setObjectName("page")
        self.analyze_stack = QStackedWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.analyze_stack)

        # upload: one large drop field, content centred
        self.drop = DropZone()
        self.drop.dropped.connect(self.start)
        dl = QVBoxLayout(self.drop)
        dl.setSpacing(16)
        dl.addStretch(1)
        icon = label("", "dropIcon")
        icon.setFixedSize(72, 72)
        icon.setAlignment(Qt.AlignCenter)
        icon.setPixmap(icon_pixmap("upload", "#FFFFFF", 32))
        glow(icon, "#2563EB", 36, 8, 0.55)
        dl.addWidget(icon, 0, Qt.AlignHCenter)
        dl.addSpacing(8)
        dl.addWidget(label("Upuść film tutaj", "h4"), 0, Qt.AlignHCenter)
        dl.addSpacing(8)
        pick = QPushButton("Wybierz plik")
        pick.setObjectName("primary")
        pick.setFixedSize(168, 46)
        glow(pick, "#2563EB", 26, 6, 0.45)
        pick.setToolTip("Wybierz plik (Ctrl+O)")
        pick.setCursor(Qt.PointingHandCursor)
        pick.clicked.connect(self.open_dialog)
        dl.addWidget(pick, 0, Qt.AlignHCenter)
        self.load_note = label("Przygotowywanie modeli…", "small")
        self.load_note.hide()
        dl.addWidget(self.load_note, 0, Qt.AlignHCenter)
        dl.addStretch(1)
        self.analyze_stack.addWidget(self.drop)

        # analysis: live player that stays on screen afterwards
        view = QWidget()
        vv = QVBoxLayout(view)
        vv.setContentsMargins(0, 0, 0, 0)
        vv.setSpacing(16)
        top = QHBoxLayout()
        top.setSpacing(16)
        self.an_file = label("—", "h5")
        self.an_meta = tabular(label("—", "body12"))
        top.addWidget(self.an_file)
        top.addWidget(self.an_meta)
        top.addStretch(1)
        vv.addLayout(top)
        self.aplayer = Player()
        self.aplayer.live_paused.connect(self._on_live_paused)
        vv.addWidget(self.aplayer, 1)
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self.an_info = StatsRow()
        bottom.addWidget(self.an_info)
        bottom.addStretch(1)
        self.btn_report = QPushButton("Wyniki")
        self.btn_report.setObjectName("secondary")
        self.btn_report.setFixedHeight(44)
        self.btn_report.setCursor(Qt.PointingHandCursor)
        self.btn_report.setToolTip("Wyniki tego nagrania")
        self.btn_report.clicked.connect(lambda: self.show_results(self.log) if self.log is not None else None)
        bottom.addWidget(self.btn_report)
        self.btn_reset = QPushButton("Nowe nagranie")
        self.btn_reset.setObjectName("primary")
        self.btn_reset.setFixedSize(160, 44)
        glow(self.btn_reset, "#2563EB", 26, 6, 0.40)
        self.btn_reset.setCursor(Qt.PointingHandCursor)
        self.btn_reset.setToolTip("Zakończ i wybierz kolejny film (Esc przerywa analizę)")
        self.btn_reset.clicked.connect(self.reset)
        bottom.addWidget(self.btn_reset)
        vv.addLayout(bottom)
        self.analyze_stack.addWidget(view)
        return page

    # ---------------------------------------------------------- screen 2: reports
    def _build_results(self) -> QWidget:
        page = QWidget()
        page.setObjectName("page")
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        # left: analysed recordings, flush with the side bar
        self.left_panel = SidePanel("Nagrania", "left", 304)
        self.rec_box = QWidget()
        self.rec_box.setObjectName("eventsBox")
        self.rec_box.setStyleSheet("QWidget#eventsBox { background:transparent; }")
        self.rec_lay = QVBoxLayout(self.rec_box)
        self.rec_lay.setContentsMargins(0, 0, 6, 0)   # room for the scroll bar: rows never run under it
        self.rec_lay.setSpacing(4)
        rs = QScrollArea()
        rs.setWidgetResizable(True)
        rs.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        rs.setWidget(self.rec_box)
        rs.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background:transparent; }")
        self.left_panel.body_lay.addWidget(rs, 1)
        self.left_panel.stepped.connect(lambda: QTimer.singleShot(0, self._fit_report_video))
        row.addWidget(self.left_panel)

        # centre: video and timeline on the window background
        self.res_center = QStackedWidget()
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(20)
        self.player = Player()
        self.player.aspect_fit = True
        self.player.position.connect(self._on_position)
        cv.addWidget(self.player)
        self.timeline_card = tl = QWidget()
        tl.setFixedHeight(150)
        tv = QVBoxLayout(tl)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(10)
        th = QHBoxLayout()
        th.setSpacing(16)
        th.addWidget(label("Oś czasu", "h8"))
        th.addStretch(1)
        tv.addLayout(th)
        self.timeline = Timeline()
        self.timeline.seek.connect(lambda t: self.player.seek_time(t))
        self.timeline.resized.connect(self._sync_timeline)
        self.player.resized.connect(self._sync_timeline)
        tv.addWidget(self.timeline, 1)
        cv.addWidget(tl)
        cv.addStretch(1)
        self.res_center.addWidget(center)
        empty = QWidget()
        el = QVBoxLayout(empty)
        el.addStretch(1)
        el.addWidget(label("Nie ma jeszcze wyników", "h5"), 0, Qt.AlignHCenter)
        el.addWidget(label("Wyniki pojawią się po analizie nagrania.", "body13"), 0, Qt.AlignHCenter)
        el.addSpacing(8)
        add = QPushButton("Dodaj nagranie")
        add.setObjectName("primary")
        add.setFixedSize(160, 40)
        add.setCursor(Qt.PointingHandCursor)
        add.clicked.connect(lambda: (self.go("analyze"), self.open_dialog()))
        el.addWidget(add, 0, Qt.AlignHCenter)
        el.addStretch(1)
        self.res_center.addWidget(empty)
        holder = QWidget()
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(24, 24, 24, 24)
        hl.addWidget(self.res_center)
        row.addWidget(holder, 1)

        # right: what the challenge asks for (KPIs), the frame JSON and the detections, in one column
        self.res_right = SidePanel("Szczegóły", "right", 372)
        self.res_right.stepped.connect(lambda: QTimer.singleShot(0, self._fit_report_video))
        params = QWidget()
        params.setObjectName("eventsBox")
        params.setStyleSheet("QWidget#eventsBox { background:transparent; }")
        pv = QVBoxLayout(params)
        pv.setContentsMargins(0, 4, 8, 8)
        pv.setSpacing(16)
        self.kv = {}

        fj = QWidget()
        fv = QVBoxLayout(fj)
        fv.setContentsMargins(0, 0, 0, 0)
        fv.setSpacing(8)
        jh = QHBoxLayout()
        self.json_frame_lbl = tabular(label("Klatka —", "kvVal"))
        self.json_frame_lbl.setMinimumWidth(170)
        jh.addWidget(self.json_frame_lbl)
        jh.addStretch(1)
        self.json_frame_time = tabular(label("", "small"))
        jh.addWidget(self.json_frame_time)
        fv.addLayout(jh)
        self.json_frame = QPlainTextEdit()
        self.json_frame.setReadOnly(True)
        self.json_frame.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.json_frame.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.json_frame.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.json_frame.setStyleSheet("font-size:11px;")
        self.json_frame.setFixedHeight(110)
        self.json_frame.setToolTip("Wyjście pipeline'u dla bieżącej klatki, w formacie z treści zadania")
        self.json_hl = JsonHighlighter(self.json_frame.document())
        fv.addWidget(self.json_frame)
        self.btn_json = QPushButton("  Cały JSON nagrania")
        self.btn_json.setObjectName("secondary")
        self.btn_json.setFixedHeight(38)
        self.btn_json.setCursor(Qt.PointingHandCursor)
        self.btn_json.setToolTip("Pokaż cały zapisany plik JSONL (wszystkie klatki) na pełnym ekranie")
        self.btn_json.clicked.connect(self._open_json)
        fv.addWidget(self.btn_json)
        pv.addWidget(self._section("JSON klatki", fj))

        fps_box = QWidget()
        fg = QGridLayout(fps_box)
        fg.setContentsMargins(0, 0, 0, 0)
        fg.setSpacing(8)
        for i, (key, cap, tip) in enumerate((
                ("fps_now", "Ta klatka", "pipeline_fps zapisane w JSON bieżącej klatki"),
                ("fps", "Średnio", "Średnia liczba klatek na sekundę całego pipeline'u (Pipeline Throughput)"),
                ("fps_min", "Minimum", "Najwolniejsza klatka nagrania"),
                ("fps_max", "Maksimum", "Najszybsza klatka nagrania"),
                ("frames", "Liczba klatek", "Wszystkie klatki nagrania"),
                ("src_fps", "FPS nagrania", "Liczba klatek na sekundę zapisana w pliku wideo"))):
            t = frame("tile")
            t.setToolTip(tip)
            tl_ = QVBoxLayout(t)
            tl_.setContentsMargins(12, 10, 12, 10)
            tl_.setSpacing(2)
            tl_.addWidget(label(cap, "tileCap"))
            val = tabular(label("—", "tileVal"))
            tl_.addWidget(val)
            self.kv[key] = val
            fg.addWidget(t, i // 2, i % 2)
        pv.addWidget(self._section("FPS pipeline'u", fps_box))
        pv.addStretch(1)
        ps = QScrollArea()
        ps.setWidgetResizable(True)
        ps.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        ps.setWidget(params)
        ps.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background:transparent; }")
        self.events_lay = QVBoxLayout()   # detection cards are no longer shown; kept for the playback highlight
        self.res_right.body_lay.addWidget(ps, 1)
        row.addWidget(self.res_right)
        self.event_cards: list[tuple[QFrame, dict]] = []
        return page

    def _section(self, title: str, body: QWidget) -> QWidget:
        """Section with a clickable header that hides or shows its content (state kept for the session)."""
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        head = Clickable()
        head.setObjectName("sectionHead")
        head.setCursor(Qt.PointingHandCursor)
        h = QHBoxLayout(head)
        h.setContentsMargins(0, 4, 0, 4)
        h.setSpacing(8)
        chev = label("▾", "colHead")
        chev.setFixedWidth(12)
        h.addWidget(chev)
        name = label(title.upper(), "colHead")
        h.addWidget(name)
        h.addStretch(1)
        v.addWidget(head)
        v.addWidget(body)
        box.title_label = name   # lets show_results add a count to "Wykrycia"

        def toggle():
            body.setVisible(not body.isVisible())
            chev.setText("▾" if body.isVisible() else "▸")
            head.setToolTip("" if body.isVisible() else "Rozwiń")

        head.clicked.connect(toggle)
        return box

    def _refresh_recent(self) -> None:
        """Fill the recordings list of the reports screen."""
        while self.rec_lay.count():
            it = self.rec_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.rec_rows = []
        rows = list(reversed(self.history))
        if not rows:
            lb = label("Przeanalizowane nagrania pojawią się tutaj.", "small", wrap=True)
            lb.setContentsMargins(8, 8, 8, 8)
            self.rec_lay.addWidget(lb)
        for log in rows:
            r = ListRow()
            r.setObjectName("listRow")
            r.setFixedHeight(70)
            done = log.outputs.get("status") == "done"
            r.setCursor(Qt.PointingHandCursor if done else Qt.ArrowCursor)
            r.clicked.connect(lambda lg=log: self.show_results(lg) if lg.outputs.get("status") == "done" else None)
            h = QHBoxLayout(r)
            h.setContentsMargins(6, 6, 6, 6)
            h.setSpacing(10)
            firsts = [v[0]["start_s"] for v in log.alarms.values() if v]
            thumb = QLabel()
            thumb.setFixedSize(100, 56)
            thumb.setStyleSheet("background:transparent;")
            thumb.setPixmap(thumbnail(log.path, min(firsts) + 0.5 if firsts else (log.duration_s or 0) * 0.3,
                                      100, 56, mmss(log.duration_s)))
            h.addWidget(thumb, 0, Qt.AlignVCenter)
            col = QVBoxLayout()
            col.setSpacing(3)
            col.addStretch(1)
            name = label("", "text13m")
            elide_middle(log.path.name, name, 92)
            name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            col.addWidget(name)
            meta = tabular(label(when(log.added), "small"))
            meta.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # row never wider than the list
            col.addWidget(meta)
            st = log.outputs.get("status", "running")
            if st != "done":   # only unfinished analyses carry a status chip
                text, role = {"cancelled": ("Przerwana", "pillNeu"), "error": ("Błąd", "pillWarn")}.get(
                    st, ("W toku", "pillSoft"))
                col.addWidget(label(text, role), 0, Qt.AlignLeft)
            h.addLayout(col, 1)
            col.addStretch(1)
            if st != "running":
                rm = QPushButton()
                rm.setObjectName("roundDel")
                rm.setFixedSize(32, 32)
                set_icon(rm, "x", "#FFFFFF", 16)
                rm.setCursor(Qt.PointingHandCursor)
                rm.setToolTip("Usuń z listy (Delete)")
                rm.clicked.connect(lambda _=False, lg=log: self.delete_log(lg))
                h.addWidget(rm, 0, Qt.AlignVCenter)
                r.rm = rm
                r.sync_rm()
            self.rec_lay.addWidget(r)
            self.rec_rows.append((r, log))
        self.rec_lay.addStretch(1)
        self._mark_selected()

    def _mark_selected(self) -> None:
        for r, lg in getattr(self, "rec_rows", []):
            sel = lg is self.result_log
            if r.property("sel") != sel:
                r.setProperty("sel", sel)
                repolish(r)
            r.sync_rm(r.underMouse())

    @staticmethod
    def _plural(n: int) -> str:
        if n == 1:
            return "zdarzenie"
        return "zdarzenia" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else "zdarzeń"


    def _event_card(self, e: dict) -> QFrame:
        """One detected emergency vehicle: type and time, then both independent assessments."""
        card = Clickable()
        card.setObjectName("event")
        card.setCursor(Qt.PointingHandCursor)
        card.setToolTip("Przejdź do tego momentu")
        card.clicked.connect(lambda: self.player.seek_time(e["start_s"]))
        v = QVBoxLayout(card)
        v.setContentsMargins(12, 10, 12, 12)
        v.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(label(e["type_name"], "h8"))
        top.addStretch(1)
        top.addWidget(tabular(label(f"{mmss(e['start_s'])} – {mmss(e['end_s'])}", "small")))
        v.addLayout(top)
        chips = QHBoxLayout()
        chips.setSpacing(8)
        typ = label(f"Typ  {e['type_conf']:.2f}", "pillNeu")
        typ.setToolTip("Pewność typu pojazdu")
        chips.addWidget(typ)
        role, text = {LIGHT_ACTIVE: ("pillOk", "●  Światła aktywne"), LIGHT_INACTIVE: ("pillNeu", "○  Światła wyłączone"),
                      LIGHT_UNKNOWN: ("pillWarn", "?  Światła: brak oceny")}[e["light"]]
        conf = "" if e["light_conf"] is None else f"  {e['light_conf']:.2f}"
        lights = label(text + conf, role)
        lights.setToolTip("Za mało widocznych klatek, by ocenić światła" if e["light"] == LIGHT_UNKNOWN
                          else "Pewność oceny świateł")
        chips.addWidget(lights)
        chips.addStretch(1)
        v.addLayout(chips)
        return card

    def show_results(self, log: AnalysisLog) -> None:
        """Show the report of an analysed recording."""
        self.aplayer.pause()
        self.result_log = log
        self.res_center.setCurrentIndex(0)
        self.res_right.show()
        events = log.events()
        # per-frame output of the pipeline (JSONL): the numbers the challenge asks for
        self.frame_json = []
        jl = log.outputs.get("frames_jsonl")
        try:
            if jl and Path(jl).exists():
                self.frame_json = Path(jl).read_text(encoding="utf-8").splitlines()
        except OSError:
            pass
        self.frame_fps = []
        for line in self.frame_json:
            try:
                self.frame_fps.append(float(json.loads(line).get("pipeline_fps") or 0.0))
            except ValueError:
                self.frame_fps.append(0.0)
        valid = [f for f in self.frame_fps[1:] if f > 0]   # the first frame has no time yet
        fps = log.outputs.get("pipeline_fps")
        self.kv["fps"].setText(f"{fps:.1f}" if fps else "—")
        self.kv["fps_min"].setText(f"{min(valid):.1f}" if valid else "—")
        self.kv["fps_max"].setText(f"{max(valid):.1f}" if valid else "—")
        frames = max(log.total_frames, len(log.frames), len(self.frame_json))
        self.kv["frames"].setText(str(frames))
        self.kv["src_fps"].setText(f"{log.fps:.2f}".rstrip("0").rstrip(".") if log.fps else "—")
        self.btn_json.setEnabled(bool(self.frame_json))
        self.event_cards = []
        self.timeline_card.setFixedHeight(130 + 20 * len(log.alarms))
        self.timeline.set_data(events, log.duration_s, log.alarms)
        self.player.load(log)
        self._fit_report_video()
        QTimer.singleShot(0, self._sync_timeline)
        self._show_frame_json(0)
        self._mark_selected()
        self.go("results")

    def _sync_timeline(self) -> None:
        """Put the timeline track exactly under the seek bar of the video, so both time axes line up."""
        sb = self.player.seekbar
        if not (sb.isVisible() and self.timeline.isVisible()):
            return
        x0 = self.timeline.mapFromGlobal(sb.mapToGlobal(QPoint(0, 0))).x()
        self.timeline.set_span(x0, x0 + sb.width())

    def _fit_report_video(self) -> None:
        """Largest video that still leaves room for the timeline without scrolling."""
        # page margins 2 × 24, player bar 56, spacing 20, the timeline and a few px of slack
        self.player.max_video_h = max(240, self.stack.height() - 48 - 56 - 20 - self.timeline_card.height() - 6)
        self.player.resizeEvent(QResizeEvent(self.player.size(), self.player.size()))

    def resizeEvent(self, e):  # noqa: N802
        """Refit the report video to the window and keep the toast at the bottom centre."""
        super().resizeEvent(e)
        if hasattr(self, "player"):
            self._fit_report_video()
        if hasattr(self, "toast"):
            self._place_toast()

    # ---------------------------------------------------------- deleting (undo toast instead of a confirm dialog)
    def _build_toast(self, parent: QWidget) -> None:
        self.toast = frame("toast")
        self.toast.setParent(parent)
        tl = QHBoxLayout(self.toast)
        tl.setContentsMargins(16, 8, 8, 8)
        tl.setSpacing(16)
        self.toast_text = label("", "text13m")
        tl.addWidget(self.toast_text)
        undo = QPushButton("Cofnij")
        undo.setObjectName("secondary")
        undo.setFixedHeight(32)
        undo.setCursor(Qt.PointingHandCursor)
        undo.setToolTip("Przywróć nagranie (Ctrl+Z)")
        undo.clicked.connect(self._undo_delete)
        tl.addWidget(undo)
        self.toast.hide()
        self.toast_timer = QTimer(self)
        self.toast_timer.setSingleShot(True)
        self.toast_timer.timeout.connect(self._commit_delete)
        self._deleted: tuple[int, AnalysisLog] | None = None
        a = QAction(self)
        a.setShortcut(QKeySequence.Undo)
        a.triggered.connect(self._undo_delete)
        self.addAction(a)

    def _place_toast(self) -> None:
        self.toast.adjustSize()
        cw = self.centralWidget()
        self.toast.move((cw.width() - self.toast.width()) // 2, cw.height() - self.toast.height() - 24)

    def delete_log(self, log: AnalysisLog) -> None:
        """Remove an analysis from the list at once; its files are deleted when the undo time is over."""
        if log.outputs.get("status") == "running" or log not in self.history:
            return
        self._commit_delete()   # only one pending deletion
        idx = self.history.index(log)
        self.history.pop(idx)
        self._deleted = (idx, log)
        if self.log is log and not self.busy:
            self.log = None
            self.analyze_stack.setCurrentIndex(0)
        if self.result_log is log:
            self.result_log = None
            self.player.pause()
            done = [lg for lg in reversed(self.history) if lg.outputs.get("status") == "done"]
            if done:
                self.show_results(done[0])
            else:
                self.res_center.setCurrentIndex(1)
                self.res_right.hide()
        self._refresh_recent()
        self.toast_text.setText(f"Usunięto {log.path.name}")
        self._place_toast()
        self.toast.show()
        self.toast.raise_()
        self.toast_timer.start(6000)

    def _undo_delete(self) -> None:
        if self._deleted is None:
            return
        idx, log = self._deleted
        self._deleted = None
        self.toast_timer.stop()
        self.toast.hide()
        self.history.insert(min(idx, len(self.history)), log)
        self._refresh_recent()
        if log.outputs.get("status") == "done" and self.stack.currentIndex() == 1:
            self.show_results(log)

    def _commit_delete(self) -> None:
        if self._deleted is None:
            return
        _, log = self._deleted
        self._deleted = None
        self.toast_timer.stop()
        self.toast.hide()
        delete_outputs(log, self.history)

    def _delete_shown(self) -> None:
        if self.stack.currentIndex() == 1 and self.result_log is not None:
            self.delete_log(self.result_log)

    def _show_frame_json(self, idx: int) -> None:
        tot = len(self.frame_json)
        if not tot:
            self.json_frame_lbl.setText("Brak pliku JSONL")
            self.json_frame_time.setText("")
            self.json_frame.setPlainText("")
            return
        idx = max(0, min(idx, tot - 1))
        self.json_frame_lbl.setText(f"Klatka {idx + 1} / {tot}")
        fps_now = self.frame_fps[idx] if idx < len(getattr(self, "frame_fps", [])) else 0.0
        self.kv["fps_now"].setText(f"{fps_now:.1f}" if fps_now else "—")
        try:
            ts = json.loads(self.frame_json[idx]).get("timestamp_ms")
            self.json_frame_time.setText("" if ts is None else mmss_cs(ts / 1000))
            text = challenge_json(self.frame_json[idx])
            self.json_frame.setPlainText(text)
            lines = self.json_frame.document().documentLayout().documentSize().height()   # incl. wrapped lines
            self.json_frame.setFixedHeight(int(min(320, max(96, lines * QFontMetrics(self.json_frame.font())
                                                            .lineSpacing() + 30))))
        except ValueError:
            self.json_frame_time.setText("")
            self.json_frame.setPlainText(self.frame_json[idx])

    def _open_json(self) -> None:
        """Whole JSONL of the shown recording on the full screen."""
        log = self.result_log
        if log is None or not self.frame_json:
            return
        d = JsonDialog(self, Path(log.outputs.get("frames_jsonl", "frames.jsonl")), self.frame_json,
                       self.player.index)
        d.showMaximized()
        d.exec()

    def _on_position(self, t: float) -> None:
        self.timeline.set_pos(t)
        for card, e in self.event_cards:
            hi = e["start_s"] - 0.05 <= t <= e["end_s"] + 0.05
            if card.property("hi") != hi:
                card.setProperty("hi", hi)
                repolish(card)
        if self.json_frame.isVisible() and self.result_log is not None:
            self._show_frame_json(self.player.index)

    # ---------------------------------------------------------- navigation, theme, dialogs
    def go(self, page: str) -> None:
        """Switch screen and highlight the navigation item."""
        idx = {"analyze": 0, "results": 1}[page]
        if page != "results":
            self.player.pause()
        elif not self.busy:
            self.aplayer.pause()
        self.stack.setCurrentIndex(idx)
        for b, on in ((self.nav_new, page == "analyze"), (self.nav_reports, page == "results")):
            b.setProperty("active", on)
            repolish(b)
        self._nav_icons()

    def set_theme(self, mode: str) -> None:
        """Apply the system theme (``auto``) or a fixed light / dark palette."""
        self.theme_mode = mode
        name = system_theme() if mode == "auto" else mode
        T.clear()
        T.update(THEMES[name])
        QApplication.instance().setStyleSheet(qss())
        self.backdrop.invalidate()
        self.brand.setText(f"a<span style='color:{T['acc2']}'>LA</span>r<span style='color:{T['acc2']}'>mki</span>")
        self._nav_icons()
        self.json_hl.rehighlight()
        set_icon(self.btn_json, "json", T["acc2"], 18)
        self.left_panel.refresh()
        self.res_right.refresh()
        self._refresh_recent()
        for m, b in self.theme_btns.items():
            b.setProperty("selected", m == mode)
            repolish(b)
        self.update()
        for w in self.findChildren(QWidget):
            w.update()

    def _show_last_report(self) -> None:
        done = [lg for lg in reversed(self.history) if lg.outputs.get("status") == "done"]
        if self.result_log is not None:
            self.show_results(self.result_log)
        elif done:
            self.show_results(done[0])
        else:
            self.res_center.setCurrentIndex(1)  # actionable empty state
            self.res_right.hide()
            self.go("results")

    def _settings(self) -> None:
        d = SettingsDialog(self, self.opts, self.devs)
        if d.exec():
            self.opts.update(d.values())

    def _active_player(self):
        if self.stack.currentIndex() == 0 and self.analyze_stack.currentIndex() == 1:
            return self.aplayer
        if self.stack.currentIndex() == 1 and self.result_log is not None:
            return self.player
        return None

    def _full_active(self) -> None:
        p = self._active_player()
        if p is not None:
            p._fullscreen()

    def _space(self) -> None:
        p = self._active_player()
        if p is not None:
            p.toggle()

    def _seek_by(self, dt: float) -> None:
        p = self._active_player()
        if p is not None and p.log is not None:
            p.seek_frame(int(p.index + dt * p.log.fps))

    # ---------------------------------------------------------- analysis lifecycle
    def open_dialog(self) -> None:
        """Choose a video file."""
        start_dir = DATASET / "wideo" if (DATASET / "wideo").exists() else ROOT / "test_videos"
        f, _ = QFileDialog.getOpenFileName(self, "Wybierz nagranie", str(start_dir),
                                           "Wideo (*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;Wszystkie pliki (*)")
        if f:
            self.start(f)

    def dragEnterEvent(self, e):  # noqa: N802
        """Accept dropped files anywhere in the window."""
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        """Start the analysis of the first dropped file."""
        for u in e.mimeData().urls():
            if u.isLocalFile():
                self.start(u.toLocalFile())
                break

    def start(self, path: str) -> None:
        """Start analysing a video live on the first screen (cancels a running analysis first)."""
        p = Path(path)
        if p.suffix.lower() not in VIDEO_EXT or not p.exists():
            QMessageBox.warning(self, "Nieobsługiwany plik", f"To nie jest plik wideo: {p.name}")
            return
        if self.busy:
            self._pending = str(p)
            self.cancel()
            return
        self._pending = None
        self.worker.stop_flag = False
        self.worker.pause_flag = False
        self.log = AnalysisLog(p, MODEL_NAME)
        self.log.outputs["status"] = "running"
        self.log.outputs["devices"] = f"{self.opts['det_device']} · {self.opts['app_device']}"
        self.log.outputs["backend"] = self.worker.backend or "dlstreamer"
        self.history.append(self.log)
        self._refresh_recent()
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.log.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        self.log.fps, self.log.total_frames = fps, n
        w, h = self.log.size
        elide_middle(p.name, self.an_file, 420)
        self.an_meta.setText(f"{mmss(n / fps if fps else 0)}  ·  {w} × {h}  ·  {human_size(p)}")
        self.an_info.set([("Status", "Przygotowanie…" if self.models_ready else "Ładowanie modeli…")])
        self.btn_report.setEnabled(False)
        self.analyze_stack.setCurrentIndex(1)
        self.aplayer.start_live(self.log)
        self.busy = True
        self.go("analyze")
        self.start_job.emit(str(p), dict(self.opts))

    def reset(self) -> None:
        """Stop the current analysis (if any) and show the upload field again."""
        self._pending = None
        if self.busy:
            self.cancel()   # on_finished shows the upload field
            return
        self.aplayer.pause()
        self.analyze_stack.setCurrentIndex(0)

    def cancel(self) -> None:
        """Cancel the running analysis."""
        if self.busy:
            self.worker.stop_flag = True
            self.worker.pause_flag = False

    def _on_live_paused(self, paused: bool) -> None:
        """Pause or resume the running analysis from the live player."""
        if self.busy:
            self.worker.pause_flag = paused

    def on_status(self, status: str, msg: str) -> None:
        """Worker status: model loading or processing."""
        if status == "ready":
            self.models_ready = True
            self.load_note.hide()

    def on_state(self, st: dict) -> None:
        """Per-frame state from the worker."""
        img = st.pop("_frame", None)
        if self.log is None:
            return
        self.log.add(st)
        i = st["frame_index"]
        if img is not None:
            self.aplayer.push_live(img, i)
        tot = st["total_frames"] or self.log.total_frames or 1
        if (i + 1) % 3 and i + 1 < tot:   # the text does not need every frame
            return
        left = max(0.0, (tot - i - 1) / max(st["src_fps"] or 30.0, 1e-3))
        self.an_info.set([("FPS pipeline'u", f"{st['fps_avg']:.1f}"), ("Klatka", f"{i + 1} / {tot}"),
                          ("Pozostało", f"{left:.0f} s")])

    def on_finished(self, stats: dict) -> None:
        """Analysis finished or was cancelled; the live view stays on screen."""
        self.busy = False
        self.worker.pause_flag = False
        log = self.log
        self.aplayer.end_live()
        if stats.get("interrupted"):
            log.outputs["status"] = "cancelled"
            self._refresh_recent()
            if self._pending:
                self.start(self._pending)
            else:
                self.analyze_stack.setCurrentIndex(0)
            return
        events = log.events()
        log.outputs.update({"status": "done", "events": len(events), "annotated_video": stats.get("video"),
                            "frames_jsonl": stats.get("json"), "pipeline_fps": round(stats.get("fps", 0.0), 1)})
        report = ROOT / "output" / "app" / f"{log.path.stem}_report.json"
        try:
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(json.dumps(log.to_report(), indent=1, ensure_ascii=False))
            log.outputs["report"] = str(report)
        except OSError:
            pass
        save_history(log)
        self.an_info.set([("Średni FPS", f"{stats.get('fps', 0.0):.1f}"), ("Klatki", str(stats.get("frames", "—"))),
                          ("Klatki z alarmem", str(stats.get("alert_frames", "—")))])
        self.btn_report.setEnabled(True)
        self._refresh_recent()

    def on_failed(self, msg: str) -> None:
        """Analysis failed."""
        self.busy = False
        self.worker.pause_flag = False
        if self.log is not None:
            self.log.outputs["status"] = "error"
        self.aplayer.end_live()
        self._refresh_recent()
        self.analyze_stack.setCurrentIndex(0)
        QMessageBox.critical(self, "Błąd analizy", msg)

    def closeEvent(self, e):  # noqa: N802
        """Stop the worker before closing."""
        self._commit_delete()
        self.worker.stop_flag = True
        self.worker.pause_flag = False
        self.player.pause()
        self.aplayer.pause()
        self.thread.quit()
        self.thread.wait(3000)
        super().closeEvent(e)


def main() -> int:
    """Start the desktop app."""
    parser = argparse.ArgumentParser(description="Uruchom aLArmki z modelem tcn_lab.")
    parser.add_argument("video", nargs="?", help="nagranie do analizy")
    args = parser.parse_args()
    app = QApplication([sys.argv[0]])
    app.setApplicationName("aLArmki")
    for ttf in sorted(FONTS_DIR.glob("*.ttf")):  # bundled Inter and JetBrains Mono (SIL OFL)
        QFontDatabase.addApplicationFont(str(ttf))
    font = QFont("Inter")
    font.setPixelSize(13)
    app.setFont(font)
    w = MainWindow()
    w.show()
    if args.video:
        QTimer.singleShot(300, lambda: w.start(args.video))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
