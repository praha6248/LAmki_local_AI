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
import sys
import time
from datetime import datetime
from pathlib import Path

# Qt must be imported BEFORE cv2 (opencv-python sets its own Qt plugin path)
from PySide6.QtCore import QObject, QPoint, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QAction, QActionGroup, QColor, QFont, QFontDatabase, QFontMetrics, QImage, QKeySequence, QPainter,
                           QPainterPath, QPen, QResizeEvent)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QTabWidget,
                               QVBoxLayout, QWidget)

_qt_plugin_env = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
if _qt_plugin_env is None:
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

from .report import (LIGHT_ACTIVE, LIGHT_INACTIVE, LIGHT_UNKNOWN, TYPE_NAMES,  # noqa: E402
                     AnalysisLog)

from ev_pipeline.gui_backend import GuiPipeline  # noqa: E402
from ev_pipeline.ov_runtime import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "A: tcn_lab"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
DATASET = Path("/app/dataset") if Path("/app/dataset").exists() else ROOT.parent / "dataset_ujednolicony"
APP_VERSION = "v.1.0"
SPEEDS = (0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)

# ---------------------------------------------------------------- design tokens (Figma: RESCUE LENS)
THEMES = {
    "dark": dict(
        bg="#0b0f17", nav="#0d121b", card="#121926", card_alt="#172032", strip="#101824", line="rgba(148,163,184,0.14)",
        text="#e2e8f0", muted="#94a3b8", faint="#52617a", accent="#4a7dff", on_accent="#f3f6fc",
        soft_bg="#1d2e4c", soft_fg="#afc5ff", link="#91aef6", icon_bg="#20365d", icon_fg="#90b1ff",
        ok_bg="#16372f", ok_fg="#65dfbc", neu_bg="#263246", neu_fg="#b8c7de", warn_bg="#3a2d21", warn_fg="#ffbc7c",
        status_bg="#141f2d", info_bg="#151f30", info_fg="#9ebbff", ev_hi_bg="#1a2d3a", ev_hi_border="#3c746d",
        ev_bg="#141e2d", track_bg="#202d42", playhead="#f3f6fc", pct="#b5c9ee", todo_bg="#232e3f",
        seg_bg="#121b29", seg_sel_bg="#263246", seg_sel_fg="#f3f6fc", seg_fg="#9caac0", num="#80a5ff",
        drop_bg="#0e1420", fmt="#b5c9ee", ring="#25324a", row_icon="#8cacff",
        t_ambulance="#65dfbc", t_police="#8cacff", t_fire="#ffbc7c", t_other_service="#c7a4ff", t_emergency="#b5c9ee"),
    "light": dict(
        bg="#f5f7fa", nav="#eef2f7", card="#ffffff", card_alt="#f1f5fb", strip="#eaf0f7", line="rgba(15,23,42,0.09)",
        text="#0f172a", muted="#5b6577", faint="#78879b", accent="#3265e8", on_accent="#f3f6fc",
        soft_bg="#e7eefc", soft_fg="#305bc8", link="#305bc8", icon_bg="#e4ecff", icon_fg="#305bc8",
        ok_bg="#e2f4ed", ok_fg="#127d60", neu_bg="#dce3ed", neu_fg="#53657d", warn_bg="#fff2df", warn_fg="#9a580e",
        status_bg="#f4f7fb", info_bg="#eaf0fa", info_fg="#426dd5", ev_hi_bg="#edf8f5", ev_hi_border="#80b9aa",
        ev_bg="#f7f9fc", track_bg="#e8edf5", playhead="#17263d", pct="#4b6387", todo_bg="#e6ebf2",
        seg_bg="#ffffff", seg_sel_bg="#e4ecff", seg_sel_fg="#305bc8", seg_fg="#5f6f85", num="#305bc8",
        drop_bg="#ffffff", fmt="#4b6387", ring="#dce3ed", row_icon="#426dd5",
        t_ambulance="#127d60", t_police="#426dd5", t_fire="#9a580e", t_other_service="#7b52c7", t_emergency="#4b6387"),
}
T: dict = dict(THEMES["dark"])
# Overlays are drawn on top of the video, so they use the same colours in both themes.
OV_OK, OV_OK_TEXT, OV_BAR, OV_BAR_TEXT, OV_DARK, OV_NEU = "#65dfbc", "#092c25", "#ffd166", "#302309", "#0a0e16", "#b8c7de"
PLAYER_BAR, PLAYER_TRACK, PLAYER_FILL = "#0e1420", "#344359", "#4a7dff"

TYPOGRAPHY = {  # objectName: (size px, weight, colour token)
    "brand": (19, 700, "text"), "kvKey": (12, 400, "muted"), "kvVal": (13, 500, "text"), "brandSub": (11, 500, "muted"), "section": (10, 600, "muted"),
    "eyebrow": (11, 600, "accent"), "eyebrowOk": (11, 600, "ok_fg"), "h1": (32, 600, "text"),
    "h1s": (30, 600, "text"), "sub": (14, 400, "muted"), "h2": (18, 600, "text"), "h3": (28, 600, "text"),
    "h4": (21, 600, "text"), "h5": (16, 600, "text"), "h6": (15, 600, "text"), "h7": (17, 600, "text"),
    "h8": (14, 600, "text"), "h9": (24, 600, "text"), "body13": (13, 400, "muted"), "body12": (12, 400, "muted"),
    "small": (11, 400, "muted"), "tiny": (10, 400, "muted"), "micro": (9, 400, "muted"),
    "colHead": (10, 600, "muted"), "text14m": (14, 500, "text"), "text13m": (13, 500, "text"),
    "text12m": (12, 500, "text"), "text12": (12, 400, "text"), "num": (12, 600, "num"),
    "crumb": (13, 400, "muted"), "crumbSep": (13, 400, "faint"), "crumbNow": (13, 500, "text"),
    "big27": (27, 600, "text"), "big27ok": (27, 600, "ok_fg"), "pct": (12, 600, "pct"),
    "fmt": (12, 500, "fmt"), "remain": (13, 500, "soft_fg"), "arrow": (20, 400, "faint"),
    "rowIcon": (20, 400, "row_icon"), "stripIcon": (24, 400, "link"), "infoIcon": (21, 500, "info_fg"),
    "navIcon": (18, 400, "muted"), "addFmt": (11, 400, "fmt"), "ok11": (11, 400, "ok_fg"),
    "legend": (10, 400, "muted"), "chev": (19, 400, "muted"),
}


def qss() -> str:
    """Application style sheet for the current theme ``T``."""
    t = T
    roles = "\n".join(f"QLabel#{k} {{ font-size:{s}px; font-weight:{w}; color:{t[c]}; background:transparent; }}"
                      for k, (s, w, c) in TYPOGRAPHY.items())
    return f"""
QWidget {{ font-family:Inter, 'Inter Display', sans-serif; font-size:13px; color:{t['text']}; }}
QMainWindow, QWidget#root, QWidget#page, QScrollArea, QScrollArea > QWidget > QWidget {{ background:{t['bg']}; }}
QScrollArea {{ border:0; }}
QWidget#nav {{ background:{t['nav']}; }}
QWidget#header {{ background:{t['bg']}; border-bottom:1px solid {t['line']}; }}
QFrame#hline {{ background:{t['line']}; border:0; }}
QFrame#vline {{ background:{t['line']}; border:0; }}
QLabel#brandMark {{ background:{t['accent']}; color:{t['on_accent']}; border-radius:8px; font-size:21px; font-weight:700; }}
QPushButton#navItem {{ background:transparent; border:0; border-radius:8px; color:{t['muted']}; font-size:14px;
                       text-align:left; padding:0 14px; }}
QPushButton#navItem:hover {{ background:{t['status_bg']}; }}
QPushButton#navItem[active="true"] {{ background:{t['status_bg']}; color:{t['text']}; font-weight:600;
    border-left:3px solid {t['accent']}; border-top-left-radius:0; border-bottom-left-radius:0; padding-left:11px; }}
QLabel#brand {{ letter-spacing:-0.3px; }}
QLabel#colHead, QLabel#eyebrow {{ letter-spacing:0.6px; }}
QPushButton:focus, QComboBox:focus {{ outline:none; border:1px solid {t['accent']}; }}
QPushButton#secondary {{ background:{t['status_bg']}; color:{t['text']}; border:1px solid {t['line']}; border-radius:8px;
                         font-size:13px; font-weight:500; padding:0 18px; }}
QPushButton#secondary:hover {{ background:{t['card_alt']}; }}
QPushButton#secondary:disabled {{ color:{t['faint']}; }}
QFrame#listRow {{ background:transparent; border-radius:8px; }}
QFrame#listRow:hover {{ background:{t['status_bg']}; }}
QFrame#listRow[sel="true"] {{ background:{t['card_alt']}; border-left:3px solid {t['accent']};
                              border-top-left-radius:0; border-bottom-left-radius:0; }}
QTabWidget::pane {{ border:0; }}
QTabBar::tab {{ background:transparent; color:{t['muted']}; border:0; border-bottom:2px solid transparent;
                padding:8px 12px; font-size:12px; font-weight:500; }}
QTabBar::tab:selected {{ color:{t['text']}; border-bottom:2px solid {t['accent']}; }}
QTabBar::tab:hover {{ color:{t['text']}; }}
QPlainTextEdit {{ background:{t['bg']}; color:{t['text']}; border:1px solid {t['line']}; border-radius:8px;
                  padding:8px; font-size:12px; selection-background-color:{t['soft_bg']}; }}
QPushButton#navSmall {{ background:transparent; border:0; color:{t['muted']}; font-size:13px; text-align:left; padding:0; }}
QPushButton#navSmall:hover, QPushButton#ghost:hover, QPushButton#link:hover {{ text-decoration:underline; }}
QFrame#statusCard {{ background:{t['status_bg']}; border-radius:10px; }}
QFrame#seg {{ background:{t['seg_bg']}; border:1px solid {t['line']}; border-radius:9px; }}
QPushButton#segBtn {{ background:transparent; border:0; border-radius:6px; color:{t['seg_fg']}; font-size:12px;
                      font-weight:500; }}
QPushButton#segBtn[selected="true"] {{ background:{t['seg_sel_bg']}; color:{t['seg_sel_fg']}; font-weight:600; }}
QFrame#card {{ background:{t['card']}; border:1px solid {t['line']}; border-radius:14px; }}
QFrame#cardLg {{ background:{t['card']}; border:1px solid {t['line']}; border-radius:16px; }}
QFrame#cardSm {{ background:{t['card']}; border:1px solid {t['line']}; border-radius:10px; }}
QFrame#table {{ background:{t['card']}; border-radius:10px; }}
QFrame#cardAlt {{ background:{t['card_alt']}; border:0; border-top-right-radius:15px; border-bottom-right-radius:15px; }}
QFrame#strip {{ background:{t['strip']}; border-radius:10px; }}
QFrame#info {{ background:{t['info_bg']}; border-radius:10px; }}
QFrame#drop {{ background:{t['card']}; border:1px dashed {t['line']}; border-radius:16px; }}
QFrame#drop[hover="true"] {{ border:1px dashed {t['accent']}; }}
QLabel#dropIcon {{ background:{t['icon_bg']}; color:{t['icon_fg']}; border-radius:12px; font-size:29px; font-weight:500; }}
QFrame#row:hover {{ background:{t['status_bg']}; border-radius:8px; }}
QPushButton#primary {{ background:{t['accent']}; color:{t['on_accent']}; border:0; border-radius:8px; font-size:13px;
                       font-weight:600; padding:0 22px; }}
QPushButton#primary:hover {{ background:{QColor(t['accent']).lighter(112).name()}; }}
QPushButton#primary:disabled {{ background:{t['line']}; color:{t['muted']}; }}
QPushButton#link {{ background:transparent; border:0; color:{t['link']}; font-size:13px; font-weight:600;
                    text-align:left; padding:0; }}
QPushButton#linkSm {{ background:transparent; border:0; color:{t['link']}; font-size:12px; font-weight:500; padding:0; }}
QPushButton#ghost {{ background:transparent; border:0; color:{t['muted']}; font-size:12px; font-weight:500; padding:0 4px; }}
QLabel#pillOk, QLabel#pillNeu, QLabel#pillWarn, QLabel#pillSoft, QLabel#chip {{
    border-radius:6px; font-size:11px; font-weight:500; padding:6px 10px; }}
QLabel#pillOk {{ background:{t['ok_bg']}; color:{t['ok_fg']}; }}
QLabel#pillNeu {{ background:{t['neu_bg']}; color:{t['neu_fg']}; }}
QLabel#pillWarn {{ background:{t['warn_bg']}; color:{t['warn_fg']}; }}
QLabel#pillSoft {{ background:{t['soft_bg']}; color:{t['soft_fg']}; border-radius:14px; padding:6px 13px; }}
QLabel#chip {{ background:{t['soft_bg']}; color:{t['soft_fg']}; border-radius:13px; font-size:10px; font-weight:600;
               padding:7px 14px; }}
QLabel#stepDone, QLabel#stepNow, QLabel#stepCur, QLabel#stepTodo, QLabel#stepNext {{
    font-size:12px; font-weight:600; qproperty-alignment:AlignCenter; }}
QLabel#stepDone {{ background:{t['ok_bg']}; color:{t['ok_fg']}; }}
QLabel#stepNow {{ background:{t['icon_bg']}; color:{t['soft_fg']}; }}
QLabel#stepCur {{ background:{t['accent']}; color:{t['on_accent']}; }}
QLabel#stepTodo {{ background:{t['todo_bg']}; color:{t['muted']}; }}
QLabel#stepNext {{ background:{t['line']}; color:{t['text']}; }}
QFrame#event {{ background:{t['ev_bg']}; border:1px solid {t['line']}; border-radius:8px; }}
QFrame#event[hi="true"] {{ background:{t['ev_hi_bg']}; border:1px solid {t['ev_hi_border']}; }}
QFrame#stateOk, QFrame#stateNeu, QFrame#stateWarn {{ border-radius:5px; }}
QFrame#stateOk {{ background:{t['ok_bg']}; }} QFrame#stateOk QLabel {{ color:{t['ok_fg']}; background:transparent; }}
QFrame#stateNeu {{ background:{t['neu_bg']}; }} QFrame#stateNeu QLabel {{ color:{t['neu_fg']}; background:transparent; }}
QFrame#stateWarn {{ background:{t['warn_bg']}; }} QFrame#stateWarn QLabel {{ color:{t['warn_fg']}; background:transparent; }}
QFrame#playerBar {{ background:{PLAYER_BAR}; border-bottom-left-radius:12px; border-bottom-right-radius:12px; }}
QPushButton#playerBtn {{ background:transparent; border:0; color:#f3f6fc; font-size:17px; font-weight:600; padding:0; }}
QPushButton#playerTxt {{ background:transparent; border:0; color:#f3f6fc; font-size:12px; font-weight:500; padding:0; }}
QPushButton#playerTxt::menu-indicator {{ image:none; width:0; }}
QMenu {{ background:{t['card']}; color:{t['text']}; border:1px solid {t['line']}; border-radius:8px; padding:4px; }}
QMenu::item {{ padding:6px 24px 6px 12px; border-radius:6px; }}
QMenu::item:selected {{ background:{t['status_bg']}; }}
QFrame#sectionHead {{ background:transparent; border-radius:6px; }}
QFrame#sectionHead:hover {{ background:{t['status_bg']}; }}
QFrame#toast {{ background:{t['card_alt']}; border:1px solid {t['line']}; border-radius:10px; }}
QPushButton#rowDel {{ background:transparent; border:0; border-radius:6px; color:{t['faint']}; font-size:13px; }}
QPushButton#rowDel:hover {{ background:{t['warn_bg']}; color:{t['warn_fg']}; }}
QLabel#playerTime {{ color:#f3f6fc; font-size:12px; font-weight:500; background:transparent; }}
QLabel#playerDur {{ color:#9caac0; font-size:12px; background:transparent; }}
QScrollBar:vertical {{ background:transparent; width:8px; margin:2px; }}
QScrollBar::handle:vertical {{ background:{t['line']}; border-radius:3px; min-height:30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height:0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
QDialog {{ background:{t['card']}; }}
QComboBox {{ background:{t['drop_bg']}; border:1px solid {t['line']}; border-radius:6px; padding:5px 8px; }}
QCheckBox {{ background:transparent; }}
QMessageBox {{ background:{t['card']}; }}
{roles}
"""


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

    def _load(self, opts: dict) -> None:
        """Compile the models once per device configuration and warm them up."""
        key = (opts["det_device"], opts["app_device"], int(opts["detect_every_n"]))
        if self.pipeline is not None and key == self.key:
            return
        self.status.emit("loading", "Ładowanie modeli OpenVINO…")
        self.pipeline = GuiPipeline(ROOT / "models", key[0], key[1], key[2])
        self.key = key
        self._warmup()

    def _warmup(self) -> None:
        """Run every model a few times on dummy data, so the first video frames are not slow."""
        det = self.pipeline.detector
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        crop = rng.integers(0, 255, (160, 200, 3), dtype=np.uint8)
        steps = [
            lambda: det.start_video(30.0),
            lambda: [det.detect(frame) for _ in range(3)],
            lambda: [det._embed([crop] * n) for n in (1, 2, 4, 8)],
            lambda: det.temporal_req.infer({0: np.zeros((1, det.window, det.feat_dim), np.float32),
                                            1: np.ones((1, det.window), np.float32)}),
            lambda: det.lamp(crop) if getattr(det, "lamp", None) is not None else None,
            lambda: det.start_video(30.0),
        ]
        for step in steps:
            try:
                step()
            except Exception:  # noqa: BLE001 - warm-up is best effort only
                pass

    def preload(self, opts: dict) -> None:
        """Load and warm up the models when the app starts."""
        try:
            self._load(opts)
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
        p.setBrush(QColor(self.track or T["track_bg"]))
        p.drawRoundedRect(QRectF(0, y, self.width(), self.h), rad, rad)
        if self.value > 0:
            p.setBrush(QColor(self.fill or T["accent"]))
            p.drawRoundedRect(QRectF(0, y, self.width() * self.value, self.h), rad, rad)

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

    def __init__(self):
        """Create an empty timeline."""
        super().__init__()
        self.span: tuple[float, float] | None = None   # track x-range (aligned with the player's seek bar)
        self.setMinimumHeight(68)
        self.setCursor(Qt.PointingHandCursor)
        self.events: list[dict] = []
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
        self.gutter = max((metrics.horizontalAdvance(self.LABELS.get(key, key)) + 12 for key in alarms), default=0)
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
        p.setBrush(QColor(T["track_bg"]))
        p.drawRoundedRect(QRectF(left, top, w, 28), 4, 4)
        f = QFont(self.font())
        f.setPixelSize(11)
        p.setFont(f)
        for i, (key, intervals) in enumerate(self.alarms.items()):
            y = 4 + 20 * i
            p.setPen(QColor(T["muted"]))
            p.drawText(QRectF(0, y, left - 8, 14), Qt.AlignVCenter | Qt.AlignRight, self.LABELS.get(key, key))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(T["track_bg"]))
            p.drawRoundedRect(QRectF(left, y, w, 14), 3, 3)
            p.setBrush(QColor(type_color("police" if i == 0 else "fire")))
            for span in intervals:
                x0 = left + w * span["start_s"] / self.duration
                x1 = min(left + w, max(x0 + 2, left + w * span["end_s"] / self.duration))
                p.drawRoundedRect(QRectF(x0, y, x1 - x0, 14), 3, 3)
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
            p.setBrush(QColor(type_color(e["type"])))
            p.drawRoundedRect(QRectF(x0, top + lane * (lh + gap), min(x1, left + w) - x0, lh), min(4, lh / 2), min(4, lh / 2))
        x = left + w * min(1.0, self.pos_s / self.duration)
        p.setBrush(QColor(T["playhead"]))
        p.drawRect(QRectF(x - 1, 0, 2, top + 39))
        f.setPixelSize(10)
        p.setFont(f)
        p.setPen(QColor(T["muted"]))
        n = 5
        fm = QFontMetrics(f)
        for i in range(n + 1):
            t = self.duration * i / n
            s = mmss(t)
            tw = fm.horizontalAdvance(s)
            tx = left + min(max(0, w * i / n - tw / 2), w - tw)
            p.drawText(QPointF(tx, top + 53), s)

    def mousePressEvent(self, e):  # noqa: N802
        """Seek to the clicked time."""
        left, width = self._track()
        relative = (e.position().x() - left) / width
        self.seek.emit(self.duration * max(0.0, min(1.0, relative)))

    mouseMoveEvent = mousePressEvent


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
            text = f"{name}  ·  {o['ep'] * 100:.0f}%" if o["type"] else name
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
                    _pill(p, min(lx + 6, W - 190), ly2 - 14, f"Światła aktywne · {conf * 100:.0f}%", OV_BAR,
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
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.canvas = VideoCanvas()
        self.canvas.double_clicked.connect(self._fullscreen)
        lay.addWidget(self.canvas, 1)
        bar = frame("playerBar")
        bar.setFixedHeight(48)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(18, 0, 18, 0)
        bl.setSpacing(14)
        self.btn_play = QPushButton("▶")
        self.btn_play.setObjectName("playerBtn")
        self.btn_play.setFixedSize(36, 36)
        self.btn_play.setToolTip("Odtwórz / wstrzymaj (Spacja)")
        self.btn_play.setCursor(Qt.PointingHandCursor)
        self.btn_play.clicked.connect(self.toggle)
        self.lbl_t = label("00:00", "playerTime")
        self.seekbar = Bar(3, PLAYER_TRACK, PLAYER_FILL, clickable=True)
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
        self.btn_full = QPushButton("⛶")
        self.btn_full.setObjectName("playerBtn")
        self.btn_full.setStyleSheet("font-size:22px; font-weight:400;")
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
        self.btn_play.setText("Ⅱ")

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
        self.btn_play.setText("▶")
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
                self.btn_play.setText("▶")
                self.live_paused.emit(True)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
        self.index = max(0, idx) - 1
        self._tick(advance_only=True)

    def seek_time(self, t: float) -> None:
        """Jump to a time in seconds."""
        if self.log:
            self.seek_frame(int(t * self.log.fps))

    def toggle(self) -> None:
        """Play or pause (in live mode: pause or resume the analysis)."""
        if self.live:
            paused = self.btn_play.text() == "Ⅱ"
            self.reviewing = paused
            self.btn_play.setText("▶" if paused else "Ⅱ")
            self.live_paused.emit(paused)
            return
        if self.timer.isActive():
            self.pause()
        elif self.cap is not None:
            if self.index >= self._count() - 1:
                self.seek_frame(0)
            self.timer.start(int(1000 / (self.log.fps * self.speed)))
            self.btn_play.setText("Ⅱ")

    def pause(self) -> None:
        """Stop playback."""
        self.timer.stop()
        if not self.live:
            self.btn_play.setText("▶")

    def set_speed(self, speed: float) -> None:
        """Playback speed of the analysed video (the live analysis always runs at the video pace)."""
        self.speed = speed
        for act in self.btn_speed.menu().actions():
            act.setChecked(act.text() == f"{speed:g}×".replace(".", ","))
        self.btn_speed.setText(f"{self.speed:g}×".replace(".", ","))
        if self.timer.isActive():
            self.timer.start(int(1000 / (self.log.fps * self.speed)))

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


class Clickable(QFrame):
    """Frame that emits ``clicked``."""

    clicked = Signal()

    def mousePressEvent(self, e):  # noqa: N802
        """Emit ``clicked`` on a left click."""
        if e.button() == Qt.LeftButton:
            self.clicked.emit()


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


class SettingsDialog(QDialog):
    """Device settings (apply to the next analysis)."""

    def __init__(self, parent, opts: dict, devs: list[str]):
        """Create the dialog pre-filled with ``opts``."""
        super().__init__(parent)
        self.setWindowTitle("Ustawienia")
        form = QFormLayout(self)
        form.setContentsMargins(24, 24, 24, 16)
        form.setSpacing(12)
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
        form.addRow(label("Urządzenie detektora", "body12"), self.det)
        form.addRow(label("Urządzenie sieci typu i świateł", "body12"), self.app)
        form.addRow(label("Detekcja co N klatek", "body12"), self.n)
        form.addRow(self.video)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Save).setText("Zapisz")
        bb.button(QDialogButtonBox.Cancel).setText("Anuluj")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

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
        self.setWindowTitle("LAmpki — detekcja pojazdów uprzywilejowanych")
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

        root = QWidget()
        root.setObjectName("root")
        rl = QHBoxLayout(root)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self._build_nav())
        self.stack = QStackedWidget()
        self.stack.addWidget(self._page(self._build_analyze()))
        self.stack.addWidget(self._page(self._build_results()))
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
        nav.setFixedWidth(200)
        v = QVBoxLayout(nav)
        v.setContentsMargins(12, 24, 12, 16)
        v.setSpacing(4)
        brand = label("LAmpki", "brand")
        brand.setContentsMargins(14, 0, 0, 0)
        v.addWidget(brand)
        v.addSpacing(24)
        self.nav_new = self._nav_item("Detekcja na żywo", lambda: self.go("analyze"),
                                      "Analiza nagrania na żywo (Ctrl+O wybiera plik)")
        self.nav_reports = self._nav_item("Wyniki analiz", self._show_last_report,
                                          "Przeanalizowane nagrania, parametry i JSON")
        v.addWidget(self.nav_new)
        v.addWidget(self.nav_reports)
        v.addStretch(1)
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
        foot = QHBoxLayout()
        foot.setContentsMargins(4, 0, 4, 0)
        settings = QPushButton("Ustawienia")
        settings.setObjectName("navSmall")
        settings.setStyleSheet("font-size:12px;")
        settings.setCursor(Qt.PointingHandCursor)
        settings.setFocusPolicy(Qt.TabFocus)
        settings.clicked.connect(self._settings)
        foot.addWidget(settings)
        foot.addStretch(1)
        foot.addWidget(label(APP_VERSION, "small"))
        v.addLayout(foot)
        return nav

    def _nav_item(self, text: str, fn, tip: str) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("navItem")
        b.setFixedHeight(40)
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
        icon = label("▷", "dropIcon")
        icon.setFixedSize(64, 64)
        icon.setAlignment(Qt.AlignCenter)
        icon.setContentsMargins(4, 0, 0, 0)  # optical centre of the play triangle
        dl.addWidget(icon, 0, Qt.AlignHCenter)
        dl.addSpacing(8)
        dl.addWidget(label("Upuść film tutaj", "h4"), 0, Qt.AlignHCenter)
        dl.addSpacing(8)
        pick = QPushButton("Wybierz plik")
        pick.setObjectName("primary")
        pick.setFixedSize(160, 44)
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
        self.an_status = label("●  Analiza na żywo", "pillSoft")
        self.an_status.setMinimumWidth(170)  # no layout shift when the text changes
        self.an_status.setAlignment(Qt.AlignCenter)
        top.addWidget(self.an_status)
        vv.addLayout(top)
        self.aplayer = Player()
        self.aplayer.live_paused.connect(self._on_live_paused)
        vv.addWidget(self.aplayer, 1)
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self.an_info = tabular(label("", "remain"))
        bottom.addWidget(self.an_info)
        bottom.addStretch(1)
        self.btn_report = QPushButton("Wyniki")
        self.btn_report.setObjectName("secondary")
        self.btn_report.setFixedHeight(40)
        self.btn_report.setCursor(Qt.PointingHandCursor)
        self.btn_report.setToolTip("Wyniki tego nagrania")
        self.btn_report.clicked.connect(lambda: self.show_results(self.log) if self.log is not None else None)
        bottom.addWidget(self.btn_report)
        self.btn_reset = QPushButton("Nowe nagranie")
        self.btn_reset.setObjectName("primary")
        self.btn_reset.setFixedSize(150, 40)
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
        row.setSpacing(24)

        # left: analysed recordings
        left = frame("card")
        left.setFixedWidth(248)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(8, 16, 8, 8)
        lv.setSpacing(8)
        hrow = QHBoxLayout()
        hrow.setContentsMargins(8, 0, 0, 0)
        hrow.addWidget(label("Nagrania", "h8"))
        hrow.addStretch(1)
        hrow.addWidget(self._panel_btn("‹", "Schowaj listę nagrań", lambda: self._toggle_panel("left")))
        lv.addLayout(hrow)
        self.rec_box = QWidget()
        self.rec_box.setObjectName("eventsBox")
        self.rec_box.setStyleSheet("QWidget#eventsBox { background:transparent; }")
        self.rec_lay = QVBoxLayout(self.rec_box)
        self.rec_lay.setContentsMargins(0, 0, 0, 0)
        self.rec_lay.setSpacing(2)
        rs = QScrollArea()
        rs.setWidgetResizable(True)
        rs.setWidget(self.rec_box)
        rs.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background:transparent; }")
        lv.addWidget(rs, 1)
        self.left_full = left
        self.left_strip = self._panel_strip("›", "Pokaż listę nagrań", lambda: self._toggle_panel("left"))
        row.addWidget(left)
        row.addWidget(self.left_strip)

        # centre: video and timeline
        self.res_center = QStackedWidget()
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(16)
        self.player = Player()
        self.player.aspect_fit = True
        self.player.position.connect(self._on_position)
        cv.addWidget(self.player)
        self.timeline_card = tl = frame("card")
        tl.setFixedHeight(132)
        tv = QVBoxLayout(tl)
        tv.setContentsMargins(16, 12, 16, 12)
        tv.setSpacing(8)
        th = QHBoxLayout()
        th.setSpacing(24)
        th.addWidget(label("Oś czasu wykryć", "h8"))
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
        empty = frame("card")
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
        row.addWidget(self.res_center, 1)

        # right: key parameters, per-frame JSON and the report JSON
        self.res_right = right = frame("card")
        right.setFixedWidth(348)
        rv = QVBoxLayout(right)
        rv.setContentsMargins(16, 12, 12, 16)
        rv.setSpacing(4)
        rh = QHBoxLayout()
        rh.addWidget(label("Szczegóły", "h8"))
        rh.addStretch(1)
        rh.addWidget(self._panel_btn("›", "Schowaj panel szczegółów", lambda: self._toggle_panel("right")))
        rv.addLayout(rh)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)

        params = QWidget()
        params.setObjectName("eventsBox")
        params.setStyleSheet("QWidget#eventsBox { background:transparent; }")
        pv = QVBoxLayout(params)
        pv.setContentsMargins(0, 16, 4, 0)
        pv.setSpacing(16)
        self.res_verdict = label("—", "pillNeu")
        pv.addWidget(self.res_verdict, 0, Qt.AlignLeft)
        self.kv = {}
        groups = (("Wynik", (("vehicles", "Pojazdy służb"), ("lights", "Światła aktywne"))),
                  ("Pierwszy alarm", (("alarm_v", "Pojazd uprzywilejowany"), ("alarm_l", "Światła ostrzegawcze"))),
                  ("Nagranie", (("length", "Długość"), ("frames", "Klatki"), ("size", "Rozdzielczość"),
                                ("fps", "Średni FPS"), ("method", "Metoda"))))
        for title, rows in groups:
            body = QWidget()
            grid = QGridLayout(body)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(16)
            grid.setVerticalSpacing(8)
            for i, (key, text) in enumerate(rows):
                grid.addWidget(label(text, "kvKey"), i, 0)
                val = tabular(label("—", "kvVal"))
                val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                grid.addWidget(val, i, 1)
                self.kv[key] = val
            grid.setColumnStretch(0, 1)
            pv.addWidget(self._section(title, body))
        self.events_box = QWidget()
        self.events_lay = QVBoxLayout(self.events_box)
        self.events_lay.setContentsMargins(0, 0, 0, 0)
        self.events_lay.setSpacing(8)
        self.events_section = self._section("Wykrycia", self.events_box)
        self.events_section.setToolTip("Kliknij wykrycie, aby przejść do tego momentu")
        pv.addWidget(self.events_section)
        pv.addStretch(1)
        ps = QScrollArea()
        ps.setWidgetResizable(True)
        ps.setWidget(params)
        ps.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background:transparent; }")
        self.tabs.addTab(ps, "Parametry")

        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        fj = QWidget()
        fv = QVBoxLayout(fj)
        fv.setContentsMargins(0, 16, 0, 0)
        fv.setSpacing(8)
        self.json_frame_lbl = tabular(label("Klatka —", "small"))
        fv.addWidget(self.json_frame_lbl)
        self.json_frame = QPlainTextEdit()
        self.json_frame.setReadOnly(True)
        self.json_frame.setFont(mono)
        fv.addWidget(self.json_frame, 1)
        self.tabs.addTab(fj, "JSON klatki")

        rj = QWidget()
        rjv = QVBoxLayout(rj)
        rjv.setContentsMargins(0, 16, 0, 0)
        rjv.setSpacing(8)
        self.json_report_lbl = label("", "small")
        self.json_report_lbl.setWordWrap(True)
        rjv.addWidget(self.json_report_lbl)
        self.json_report = QPlainTextEdit()
        self.json_report.setReadOnly(True)
        self.json_report.setFont(mono)
        rjv.addWidget(self.json_report, 1)
        self.tabs.addTab(rj, "Raport JSON")
        rv.addWidget(self.tabs, 1)
        self.right_strip = self._panel_strip("‹", "Pokaż szczegóły", lambda: self._toggle_panel("right"))
        row.addWidget(right)
        row.addWidget(self.right_strip)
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

    def _panel_btn(self, text: str, tip: str, fn) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("rowDel")
        b.setStyleSheet("font-size:16px;")
        b.setFixedSize(32, 32)
        b.setToolTip(tip)
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(fn)
        return b

    def _panel_strip(self, text: str, tip: str, fn) -> QFrame:
        """Narrow bar shown in place of a hidden side panel; a click anywhere on it shows the panel again."""
        strip = Clickable()
        strip.setObjectName("card")
        strip.setFixedWidth(40)
        strip.setCursor(Qt.PointingHandCursor)
        strip.setToolTip(tip)
        strip.clicked.connect(fn)
        sl = QVBoxLayout(strip)
        sl.setContentsMargins(4, 12, 4, 12)
        sl.addWidget(self._panel_btn(text, tip, fn), 0, Qt.AlignHCenter)
        sl.addStretch(1)
        strip.hide()
        return strip

    def _toggle_panel(self, side: str) -> None:
        """Hide or show a side panel of the results screen; the video takes the freed width."""
        full, strip = (self.left_full, self.left_strip) if side == "left" else (self.res_right, self.right_strip)
        if side == "right" and self.res_center.currentIndex() == 1:
            return   # nothing to show without results
        hide = full.isVisible()
        full.setVisible(not hide)
        strip.setVisible(hide)
        self.panels[side] = not hide
        QTimer.singleShot(0, self._fit_report_video)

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
            r = Clickable()
            r.setObjectName("listRow")
            r.setFixedHeight(56)
            done = log.outputs.get("status") == "done"
            r.setCursor(Qt.PointingHandCursor if done else Qt.ArrowCursor)
            r.clicked.connect(lambda lg=log: self.show_results(lg) if lg.outputs.get("status") == "done" else None)
            g = QGridLayout(r)
            g.setContentsMargins(12, 8, 12, 8)
            g.setHorizontalSpacing(8)
            g.setVerticalSpacing(2)
            name = label("", "text13m")
            elide_middle(log.path.name, name, 140)
            g.addWidget(name, 0, 0)
            g.addWidget(tabular(label(f"{when(log.added)}  ·  {mmss(log.duration_s)}", "small")), 1, 0)
            st = log.outputs.get("status", "running")
            n = log.outputs.get("events")
            text, role, tip = {
                "done": (f"✓ {n}", "pillOk", f"Zakończona · {n} {self._plural(n or 0)}"),
                "cancelled": ("– Przerwana", "pillNeu", "Analiza przerwana"),
                "error": ("! Błąd", "pillWarn", "Błąd analizy"),
            }.get(st, ("● W toku", "pillSoft", "Analiza w toku"))
            pill = label(text, role)
            pill.setToolTip(tip)
            g.addWidget(pill, 0, 1, 2, 1, Qt.AlignRight | Qt.AlignVCenter)
            if st != "running":
                rm = QPushButton("✕")
                rm.setObjectName("rowDel")
                rm.setFixedSize(28, 28)
                rm.setCursor(Qt.PointingHandCursor)
                rm.setToolTip("Usuń z listy (Delete)")
                rm.clicked.connect(lambda _=False, lg=log: self.delete_log(lg))
                g.addWidget(rm, 0, 2, 2, 1, Qt.AlignVCenter)
            g.setColumnStretch(0, 1)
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
        typ = label(f"Typ  {e['type_conf'] * 100:.0f}%", "pillNeu")
        typ.setToolTip("Pewność typu pojazdu")
        chips.addWidget(typ)
        role, text = {LIGHT_ACTIVE: ("pillOk", "●  Światła aktywne"), LIGHT_INACTIVE: ("pillNeu", "○  Światła wyłączone"),
                      LIGHT_UNKNOWN: ("pillWarn", "?  Światła: brak oceny")}[e["light"]]
        conf = "" if e["light_conf"] is None else f"  {e['light_conf'] * 100:.0f}%"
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
        self.res_right.setVisible(self.panels["right"])
        self.right_strip.setVisible(not self.panels["right"])
        events = log.events()
        summ = log.summary(events)
        found = summ["vehicles"] > 0
        self.res_verdict.setObjectName("pillOk" if found else "pillNeu")
        self.res_verdict.setText("✓  Wykryto pojazd uprzywilejowany" if found else "–  Nie wykryto pojazdu służb")
        repolish(self.res_verdict)
        first = {k: (v[0]["start_s"] if v else None) for k, v in log.alarms.items()}
        fps = log.outputs.get("pipeline_fps")
        w, h = log.size
        frames = max(log.total_frames, len(log.frames))
        for key, val in (("vehicles", str(summ["vehicles"])), ("lights", str(summ[LIGHT_ACTIVE])),
                         ("alarm_v", "—" if first.get("emergency_vehicle_detected") is None
                          else mmss(first["emergency_vehicle_detected"])),
                         ("alarm_l", "—" if first.get("warning_lights_detected") is None
                          else mmss(first["warning_lights_detected"])),
                         ("fps", f"{fps:.1f}" if fps else "—"),
                         ("length", mmss(log.duration_s)), ("frames", str(frames)),
                         ("size", f"{w} × {h}"), ("method", log.method or MODEL_NAME)):
            self.kv[key].setText(val)
        while self.events_lay.count():
            it = self.events_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.event_cards = []
        for e in events:
            c = self._event_card(e)
            self.events_lay.addWidget(c)
            self.event_cards.append((c, e))
        if not events:
            self.events_lay.addWidget(label("W tym nagraniu nie wykryto pojazdów służb.", "body12", wrap=True))
        self.events_section.title_label.setText(f"WYKRYCIA ({len(events)})")
        self.timeline_card.setFixedHeight(132 + 20 * len(log.alarms))
        self.timeline.set_data(events, log.duration_s, log.alarms)
        # JSON: the per-frame output of the pipeline and the report of the whole recording
        self.frame_json = []
        jl = log.outputs.get("frames_jsonl")
        try:
            if jl and Path(jl).exists():
                self.frame_json = Path(jl).read_text(encoding="utf-8").splitlines()
        except OSError:
            pass
        self.json_report.setPlainText(json.dumps(log.to_report(), indent=2, ensure_ascii=False))
        self.json_report_lbl.setText(log.outputs.get("report", ""))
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
        self.player.max_video_h = max(240, self.stack.height() - 48 - 48 - 16 - self.timeline_card.height())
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
                self.right_strip.hide()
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
            self.json_frame_lbl.setText("Brak pliku JSONL dla tego nagrania")
            self.json_frame.setPlainText("")
            return
        idx = max(0, min(idx, tot - 1))
        self.json_frame_lbl.setText(f"Klatka {idx + 1} / {tot}")
        try:
            self.json_frame.setPlainText(json.dumps(json.loads(self.frame_json[idx]), indent=2, ensure_ascii=False))
        except ValueError:
            self.json_frame.setPlainText(self.frame_json[idx])

    def _on_position(self, t: float) -> None:
        self.timeline.set_pos(t)
        for card, e in self.event_cards:
            hi = e["start_s"] - 0.05 <= t <= e["end_s"] + 0.05
            if card.property("hi") != hi:
                card.setProperty("hi", hi)
                repolish(card)
        if self.tabs.currentIndex() == 1 and self.result_log is not None:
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

    def set_theme(self, mode: str) -> None:
        """Apply the system theme (``auto``) or a fixed light / dark palette."""
        self.theme_mode = mode
        name = system_theme() if mode == "auto" else mode
        T.clear()
        T.update(THEMES[name])
        QApplication.instance().setStyleSheet(qss())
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
            self.right_strip.hide()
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
        self.an_status.setText("●  Analiza na żywo")
        self.an_info.setText("Przygotowanie…" if self.models_ready else "Przygotowywanie modeli…")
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
            self.an_status.setText("Ⅱ  Wstrzymano" if paused else "●  Analiza na żywo")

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
        self.an_info.setText(f"{st['fps_avg']:5.1f} FPS  ·  klatka {i + 1} / {tot}  ·  pozostało {left:.0f} s")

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
        self.an_status.setText("✓  Zakończono")
        self.an_info.setText(f"{stats.get('fps', 0.0):5.1f} FPS średnio  ·  {len(events)} {self._plural(len(events))}")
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
    parser = argparse.ArgumentParser(description="Uruchom RESCUE LENS z modelem tcn_lab.")
    parser.add_argument("video", nargs="?", help="nagranie do analizy")
    args = parser.parse_args()
    app = QApplication([sys.argv[0]])
    app.setApplicationName("LAmpki")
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
