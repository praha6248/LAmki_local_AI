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
import sys
import time
from datetime import datetime
from pathlib import Path

# Qt must be imported BEFORE cv2 (opencv-python sets its own Qt plugin path)
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QFontMetrics, QImage, QKeySequence, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

_qt_plugin_env = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
if _qt_plugin_env is None:
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

from .report import (ALARM_LABELS, LIGHT_ACTIVE, LIGHT_INACTIVE, LIGHT_UNKNOWN, SHORT_NAMES, TYPE_NAMES,  # noqa: E402
                     AnalysisLog)

from ev_pipeline.gui_backend import GuiPipeline  # noqa: E402
from ev_pipeline.ov_runtime import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "A: tcn_lab"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
DATASET = Path("/app/dataset") if Path("/app/dataset").exists() else ROOT.parent / "dataset_ujednolicony"
SAMPLES = [ROOT / "test_videos" / "sample.mp4", DATASET / "wideo/dlugie/test/straz_pozarna/US/ev_003.mp4"]
APP_VERSION = "v.1.0"

# ---------------------------------------------------------------- design tokens (Figma: RESCUE LENS)
THEMES = {
    "dark": dict(
        bg="#0a0e16", nav="#0e1420", card="#121b29", card_alt="#142035", strip="#101824", line="#263246",
        text="#f3f6fc", muted="#9caac0", faint="#52617a", accent="#4a7dff", on_accent="#f3f6fc",
        soft_bg="#1d2e4c", soft_fg="#afc5ff", link="#91aef6", icon_bg="#20365d", icon_fg="#90b1ff",
        ok_bg="#16372f", ok_fg="#65dfbc", neu_bg="#263246", neu_fg="#b8c7de", warn_bg="#3a2d21", warn_fg="#ffbc7c",
        status_bg="#141f2d", info_bg="#151f30", info_fg="#9ebbff", ev_hi_bg="#1a2d3a", ev_hi_border="#3c746d",
        ev_bg="#141e2d", track_bg="#202d42", playhead="#f3f6fc", pct="#b5c9ee", todo_bg="#232e3f",
        seg_bg="#121b29", seg_sel_bg="#263246", seg_sel_fg="#f3f6fc", seg_fg="#9caac0", num="#80a5ff",
        drop_bg="#0e1420", fmt="#b5c9ee", ring="#25324a", row_icon="#8cacff",
        t_ambulance="#65dfbc", t_police="#8cacff", t_fire="#ffbc7c", t_other_service="#c7a4ff", t_emergency="#b5c9ee"),
    "light": dict(
        bg="#f4f6fa", nav="#ffffff", card="#ffffff", card_alt="#edf2fa", strip="#eaf0f7", line="#dce3ed",
        text="#17263d", muted="#5f6f85", faint="#78879b", accent="#3265e8", on_accent="#f3f6fc",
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
    "brand": (20, 700, "text"), "brandSub": (11, 500, "muted"), "section": (10, 600, "muted"),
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
QPushButton#navItem[active="true"] {{ background:{t['soft_bg']}; color:{t['soft_fg']}; font-weight:600; }}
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
QFrame#drop {{ background:{t['drop_bg']}; border:1px solid {t['line']}; border-radius:12px; }}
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
    """File size in MB."""
    try:
        return f"{path.stat().st_size / 1e6:.0f} MB"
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
        return not self.stop_flag


# ---------------------------------------------------------------- painted widgets
class ProgressRing(QWidget):
    """Circular progress (Figma: 180 px ring, 10 px stroke) with the percentage inside."""

    def __init__(self):
        """Create an empty ring."""
        super().__init__()
        self.setFixedSize(180, 180)
        self.value = 0.0

    def set_value(self, v: float) -> None:
        """Set progress in ``[0, 1]``."""
        self.value = max(0.0, min(1.0, v))
        self.update()

    def paintEvent(self, _):  # noqa: N802
        """Draw track, arc and labels."""
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(5, 5, 170, 170)
        p.setPen(QPen(QColor(T["ring"]), 10))
        p.drawEllipse(r)
        if self.value > 0:
            pen = QPen(QColor(T["accent"]), 10)
            pen.setCapStyle(Qt.FlatCap)
            p.setPen(pen)
            p.drawArc(r, 90 * 16, int(-self.value * 360 * 16))
        p.setPen(QColor(T["text"]))
        f = QFont(self.font())
        f.setPixelSize(38)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        p.drawText(QRectF(0, 50, 180, 50), Qt.AlignCenter, f"{self.value * 100:.0f}%")
        f.setPixelSize(12)
        f.setWeight(QFont.Normal)
        p.setFont(f)
        p.setPen(QColor(T["muted"]))
        p.drawText(QRectF(0, 103, 180, 18), Qt.AlignCenter, "ukończono")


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
        p.setBrush(QColor(self.track or T["line"]))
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

    def __init__(self):
        """Create an empty timeline."""
        super().__init__()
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
        self.gutter = max((metrics.horizontalAdvance(ALARM_LABELS[key]) + 12 for key in alarms), default=0)
        self.setMinimumHeight(68 + 20 * len(alarms))
        self.update()

    def set_pos(self, t: float) -> None:
        """Move the playhead."""
        self.pos_s = t
        self.update()

    def paintEvent(self, _):  # noqa: N802
        """Draw the event track, intervals, playhead and tick labels."""
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        left = self.gutter
        w = max(1, self.width() - left)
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
            p.drawText(QRectF(0, y, left - 6, 14), Qt.AlignVCenter, ALARM_LABELS[key])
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
            tx = left + min(max(0, w * i / n - (0 if i == 0 else tw / 2)), w - tw)
            p.drawText(QPointF(tx, top + 53), s)

    def mousePressEvent(self, e):  # noqa: N802
        """Seek to the clicked time."""
        width = max(1, self.width() - self.gutter)
        relative = (e.position().x() - self.gutter) / width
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
        _pill(p, 16, 16, self.caption, OV_DARK, "#f3f6fc", 10, QFont.Medium, pad=11, height=27, radius=5)
        if self.alarms:
            for i, (key, active) in enumerate(self.alarms.items()):
                state = "wykryto" if active else "brak alarmu"
                _pill(p, 16, H - 77 + 32 * i, f"{ALARM_LABELS[key]} · {state}",
                      "#16372f" if active else "#263246", OV_OK if active else OV_NEU,
                      11, QFont.Medium, pad=11, height=28, radius=5)
        elif active_conf is not None:
            _pill(p, 16, H - 45, f"●  Światła ostrzegawcze: aktywne  ·  {active_conf * 100:.0f}%", "#16372f", OV_OK,
                  12, QFont.Medium, pad=11, height=29, radius=5)
        elif self.objs:
            _pill(p, 16, H - 45, "○  Światła ostrzegawcze: nieaktywne", "#263246", OV_NEU, 12, QFont.Medium,
                  pad=11, height=29, radius=5)


class Player(QWidget):
    """Plays the analysed video with overlays; play/pause, seek bar, speed and full screen."""

    position = Signal(float)

    def __init__(self):
        """Create the player and its control bar."""
        super().__init__()
        self.cap = None
        self.log: AnalysisLog | None = None
        self.index = 0
        self.speed = 1.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.canvas = VideoCanvas()
        lay.addWidget(self.canvas, 1)
        bar = frame("playerBar")
        bar.setFixedHeight(48)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(18, 0, 18, 0)
        bl.setSpacing(14)
        self.btn_play = QPushButton("▶")
        self.btn_play.setObjectName("playerBtn")
        self.btn_play.setFixedWidth(22)
        self.btn_play.setCursor(Qt.PointingHandCursor)
        self.btn_play.clicked.connect(self.toggle)
        self.lbl_t = label("00:00", "playerTime")
        self.seekbar = Bar(3, PLAYER_TRACK, PLAYER_FILL, clickable=True)
        self.seekbar.seek.connect(lambda f: self.seek_frame(int(f * max(1, self._count() - 1))))
        self.lbl_d = label("00:00", "playerDur")
        self.btn_speed = QPushButton("1×")
        self.btn_speed.setObjectName("playerTxt")
        self.btn_speed.setCursor(Qt.PointingHandCursor)
        self.btn_speed.setToolTip("Prędkość odtwarzania")
        self.btn_speed.clicked.connect(self._cycle_speed)
        self.btn_full = QPushButton("⛶")
        self.btn_full.setObjectName("playerBtn")
        self.btn_full.setStyleSheet("font-size:22px; font-weight:400;")
        self.btn_full.setCursor(Qt.PointingHandCursor)
        self.btn_full.setToolTip("Pełny ekran")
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

    def resizeEvent(self, e):  # noqa: N802
        """Keep the video area at the aspect ratio of the video (no letterbox bars)."""
        w, h = self.log.size if self.log and all(self.log.size) else (16, 9)
        self.canvas.setFixedHeight(max(270, int(self.width() * h / w)))
        super().resizeEvent(e)

    def _count(self) -> int:
        return max(self.log.total_frames, len(self.log.frames)) if self.log else 1

    def load(self, log: AnalysisLog) -> None:
        """Open the video of an analysis and show its first frame."""
        self.pause()
        if self.cap is not None:
            self.cap.release()
        self.log = log
        self.cap = cv2.VideoCapture(str(log.path))
        self.lbl_d.setText(mmss(log.duration_s))
        self.canvas.setFixedHeight(max(270, int(self.width() * (log.size[1] or 9) / (log.size[0] or 16))))
        self.seek_frame(0)

    def seek_frame(self, idx: int) -> None:
        """Jump to a frame index."""
        if self.cap is None:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
        self.index = max(0, idx) - 1
        self._tick(advance_only=True)

    def seek_time(self, t: float) -> None:
        """Jump to a time in seconds."""
        if self.log:
            self.seek_frame(int(t * self.log.fps))

    def toggle(self) -> None:
        """Play or pause."""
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
        self.btn_play.setText("▶")

    def _cycle_speed(self) -> None:
        speeds = [1.0, 2.0, 0.5]
        self.speed = speeds[(speeds.index(self.speed) + 1) % len(speeds)]
        self.btn_speed.setText(f"{self.speed:g}×".replace(".", ","))
        if self.timer.isActive():
            self.timer.start(int(1000 / (self.log.fps * self.speed)))

    def _fullscreen(self) -> None:
        win = self.window()
        win.showNormal() if win.isFullScreen() else win.showFullScreen()

    def _tick(self, advance_only: bool = False) -> None:
        ok, img = self.cap.read() if self.cap is not None else (False, None)
        if not ok:
            self.pause()
            return
        self.index += 1
        objs = self.log.frames[self.index] if self.index < len(self.log.frames) else []
        t = self.index / self.log.fps
        self.canvas.set_frame(bgr_to_qimage(img), objs, f"●  {self.log.path.stem.upper()}   /   {mmss(t)}",
                              self.log.alarms_at(self.index))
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
class MainWindow(QMainWindow):
    """Three screens from the Figma design: new analysis, analysis in progress, results."""

    start_job = Signal(str, dict)
    preload_job = Signal(dict)

    def __init__(self):
        """Build the window and start the worker thread."""
        super().__init__()
        self.setWindowTitle("RESCUE LENS — detekcja pojazdów uprzywilejowanych")
        self.setAcceptDrops(True)
        self.resize(1440, 1000)
        self.devs = list(core().available_devices)
        default_dev = "GPU" if any(d.startswith("GPU") for d in self.devs) else "CPU"
        self.opts = {"det_device": default_dev, "app_device": default_dev, "detect_every_n": 1, "write_video": True}
        self.history: list[AnalysisLog] = []
        self.show_all = False
        self.log: AnalysisLog | None = None
        self.result_log: AnalysisLog | None = None
        self.busy = False
        self._pending: str | None = None
        self.theme = "dark"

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
        main = QWidget()
        ml = QVBoxLayout(main)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(0)
        ml.addWidget(self._build_header())
        self.stack = QStackedWidget()
        self.page_upload = self._scroll(self._build_upload())
        self.page_progress = self._scroll(self._build_progress())
        self.page_results = self._scroll(self._build_results())
        for pg in (self.page_upload, self.page_progress, self.page_results):
            self.stack.addWidget(pg)
        ml.addWidget(self.stack, 1)
        rl.addWidget(main, 1)
        self.setCentralWidget(root)

        for seq, fn in ((QKeySequence("Ctrl+O"), self.open_dialog), (QKeySequence(Qt.Key_Space), self._space),
                        (QKeySequence(Qt.Key_Escape), self.cancel)):
            a = QAction(self)
            a.setShortcut(seq)
            a.triggered.connect(fn)
            self.addAction(a)
        self.set_theme("dark")
        self._refresh_recent()
        self._set_system("ready")
        self.go("upload")

    # ---------------------------------------------------------- layout: navigation + header
    def _build_nav(self) -> QWidget:
        nav = QWidget()
        nav.setObjectName("nav")
        nav.setFixedWidth(224)
        v = QVBoxLayout(nav)
        v.setContentsMargins(12, 27, 12, 24)
        v.setSpacing(0)
        brand = QHBoxLayout()
        brand.setContentsMargins(12, 0, 0, 0)
        brand.setSpacing(10)
        mark = label("R", "brandMark")
        mark.setFixedSize(30, 30)
        mark.setAlignment(Qt.AlignCenter)
        brand.addWidget(mark)
        brand.addWidget(label("RESCUE", "brand"))
        sub = label("LENS", "brandSub")
        brand.addWidget(sub)
        brand.addStretch(1)
        v.addLayout(brand)
        v.addSpacing(54)
        sec = label("PRZESTRZEŃ ROBOCZA", "section")
        sec.setContentsMargins(12, 0, 0, 0)
        v.addWidget(sec)
        v.addSpacing(21)
        self.nav_new = self._nav_item("＋      Nowa analiza", lambda: self.go("upload") if not self.busy else self.go("progress"))
        self.nav_recordings = self._nav_item("▤      Moje nagrania", self._show_recordings)
        self.nav_reports = self._nav_item("▥      Raporty", self._show_last_report)
        for b in (self.nav_new, self.nav_recordings, self.nav_reports):
            v.addWidget(b)
            v.addSpacing(9)
        v.addStretch(1)
        card = frame("statusCard")
        card.setFixedHeight(98)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 12, 14, 12)
        cl.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.sys_dot = label("●", "ok11")
        self.sys_text = label("System gotowy", "text12m")
        row.addWidget(self.sys_dot)
        row.addWidget(self.sys_text)
        row.addStretch(1)
        cl.addLayout(row)
        dev = "/".join(d for d in ("NPU", "GPU", "CPU") if any(a.startswith(d) for a in self.devs)) or "CPU"
        cl.addWidget(label("Detekcja obrazu · OpenVINO", "small"))
        cl.itemAt(cl.count() - 1).widget().setToolTip(f"Dostępne urządzenia: {dev}")
        cl.addWidget(label(f"Metoda: {MODEL_NAME}", "small"))
        wrap = QHBoxLayout()
        wrap.setContentsMargins(4, 0, 4, 0)
        wrap.addWidget(card)
        v.addLayout(wrap)
        v.addSpacing(38)
        sep = hline()
        v.addWidget(sep)
        v.addSpacing(24)
        help_btn = QPushButton("?     Centrum pomocy")
        help_btn.setObjectName("navSmall")
        help_btn.setContentsMargins(15, 0, 0, 0)
        help_btn.setStyleSheet("padding-left:15px;")
        help_btn.setCursor(Qt.PointingHandCursor)
        help_btn.clicked.connect(self._help)
        v.addWidget(help_btn)
        v.addSpacing(36)
        foot = QHBoxLayout()
        foot.setContentsMargins(13, 0, 12, 0)
        settings = QPushButton("Ustawienia")
        settings.setObjectName("navSmall")
        settings.setStyleSheet("font-size:12px;")
        settings.setCursor(Qt.PointingHandCursor)
        settings.clicked.connect(self._settings)
        foot.addWidget(settings)
        foot.addStretch(1)
        foot.addWidget(label(APP_VERSION, "small"))
        v.addLayout(foot)
        return nav

    def _nav_item(self, text: str, fn) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("navItem")
        b.setFixedHeight(46)
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(fn)
        return b

    def _build_header(self) -> QWidget:
        head = QWidget()
        head.setObjectName("header")
        head.setAttribute(Qt.WA_StyledBackground, True)
        head.setFixedHeight(88)
        h = QHBoxLayout(head)
        h.setContentsMargins(48, 0, 48, 1)
        h.setSpacing(16)
        h.addWidget(label("Przestrzeń robocza", "crumb"))
        h.addWidget(label("/", "crumbSep"))
        self.crumb = label("Nowa analiza", "crumbNow")
        h.addWidget(self.crumb)
        h.addStretch(1)
        h.addWidget(label("●  Prywatna sesja", "body12"))
        h.addSpacing(44)
        seg = frame("seg")
        seg.setFixedSize(224, 40)
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(3, 3, 3, 3)
        sl.setSpacing(4)
        self.btn_light = QPushButton("☼  Jasny")
        self.btn_dark = QPushButton("◐  Ciemny")
        for b, name in ((self.btn_light, "light"), (self.btn_dark, "dark")):
            b.setObjectName("segBtn")
            b.setFixedHeight(32)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, n=name: self.set_theme(n))
            sl.addWidget(b)
        h.addWidget(seg)
        return head

    def _scroll(self, page: QWidget) -> QScrollArea:
        holder = QWidget()
        holder.setObjectName("page")
        hl = QHBoxLayout(holder)
        hl.setContentsMargins(48, 36, 48, 36)
        page.setMaximumWidth(1120)
        hl.addWidget(page, 1)
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(holder)
        return sa

    @staticmethod
    def _heading(eyebrow: QLabel, title: QLabel, sub: QWidget, lay: QVBoxLayout) -> None:
        lay.addWidget(eyebrow)
        lay.addSpacing(14)
        lay.addWidget(title)
        lay.addSpacing(10)
        lay.addWidget(sub)

    # ---------------------------------------------------------- screen 1: new analysis
    def _build_upload(self) -> QWidget:
        page = QWidget()
        page.setObjectName("page")
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self._heading(label("ANALIZA NAGRANIA", "eyebrow"), label("Nowe nagranie. Pełniejszy obraz.", "h1"),
                      label("Prześlij film. Rozpoznaj pojazdy służb i sprawdź, czy ich światła ostrzegawcze są aktywne.",
                            "sub"), v)
        v.addSpacing(30)

        card = frame("cardLg")
        card.setMinimumHeight(474)
        ch = QHBoxLayout(card)
        ch.setContentsMargins(0, 0, 0, 0)
        ch.setSpacing(0)
        left = QWidget()
        left.setObjectName("cardInner")
        left.setStyleSheet("QWidget#cardInner { background:transparent; }")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(32, 30, 32, 24)
        lv.setSpacing(0)
        chip = label("KROK 1 Z 3", "chip")
        chip.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        lv.addWidget(chip, 0, Qt.AlignLeft)
        lv.addSpacing(22)
        lv.addWidget(label("Zacznij od swojego filmu.", "h3"))
        lv.addSpacing(12)
        lv.addWidget(label("Dodaj nagranie z wideorejestratora — resztą zajmie się analiza.", "body13"))
        lv.addSpacing(34)
        drop = DropZone()
        drop.setFixedHeight(122)
        drop.dropped.connect(self.start)
        dl = QHBoxLayout(drop)
        dl.setContentsMargins(19, 0, 20, 0)
        dl.setSpacing(18)
        icon = label("▷", "dropIcon")
        icon.setFixedSize(56, 56)
        icon.setAlignment(Qt.AlignCenter)
        dl.addWidget(icon)
        tv = QVBoxLayout()
        tv.setSpacing(8)
        tv.addStretch(1)
        tv.addWidget(label("Nagranie z kamerki", "h5"))
        tv.addWidget(label("Upuść film tutaj lub wybierz plik.", "body12"))
        tv.addStretch(1)
        dl.addLayout(tv, 1)
        pick = QPushButton("＋  Wybierz plik")
        pick.setObjectName("primary")
        pick.setFixedSize(182, 46)
        pick.setCursor(Qt.PointingHandCursor)
        pick.clicked.connect(self.open_dialog)
        dl.addWidget(pick)
        lv.addWidget(drop)
        lv.addSpacing(20)
        fmts = QHBoxLayout()
        fmts.setContentsMargins(1, 0, 0, 0)
        fmts.setSpacing(0)
        fmts.addWidget(label("MP4, MOV, AVI, MKV", "fmt"))
        fmts.addSpacing(40)
        fmts.addWidget(label("Przetwarzanie lokalne", "body12"))
        fmts.addSpacing(40)
        fmts.addWidget(label("Bez wysyłania do chmury", "body12"))
        fmts.addStretch(1)
        lv.addLayout(fmts)
        lv.addSpacing(30)
        lv.addWidget(hline())
        lv.addSpacing(28)
        self.sample = next((s for s in SAMPLES if s.exists()), None)
        lv.addWidget(label("Nie masz nagrania pod ręką?", "body13"))
        lv.addSpacing(8)
        demo = QPushButton("Zobacz przykładową analizę  →")
        demo.setObjectName("link")
        demo.setCursor(Qt.PointingHandCursor)
        demo.setEnabled(self.sample is not None)
        demo.setToolTip(str(self.sample) if self.sample else "Brak przykładowego nagrania na tym komputerze")
        demo.clicked.connect(lambda: self.start(str(self.sample)))
        lv.addWidget(demo, 0, Qt.AlignLeft)
        lv.addStretch(1)
        ch.addWidget(left, 1)

        right = frame("cardAlt")
        right.setFixedWidth(416)
        rv = QVBoxLayout(right)
        rv.setContentsMargins(28, 35, 28, 28)
        rv.setSpacing(0)
        rv.addWidget(label("CO ZNAJDZIESZ W WYNIKACH", "colHead"))
        rv.addSpacing(24)
        rv.addWidget(label("Dwie niezależne oceny.", "h4"))
        rv.addSpacing(28)
        rv.addLayout(self._assessment("01", "Typ pojazdu", ["Karetka, policja lub straż pożarna.",
                                                             "Także z wyłączonymi światłami."]))
        rv.addSpacing(22)
        rv.addWidget(hline())
        rv.addSpacing(26)
        pills = QHBoxLayout()
        pills.setSpacing(8)
        pills.addWidget(label("●  Aktywne", "pillOk"))
        pills.addWidget(label("○  Nieaktywne", "pillNeu"))
        pills.addStretch(1)
        rv.addLayout(self._assessment("02", "Światła ostrzegawcze", [], pills,
                                      "Nie można ocenić? Zaznaczymy niepewność."))
        rv.addStretch(1)
        rv.addWidget(label("Dodatkowo: oś czasu wykryć i wideo z adnotacjami.", "addFmt"))
        rv.addSpacing(26)
        rv.addWidget(label("1. Dodaj film  →  2. Analiza  →  3. Wyniki", "small"))
        ch.addWidget(right)
        v.addWidget(card)
        v.addSpacing(39)

        head = QHBoxLayout()
        head.addWidget(label("Twoje ostatnie nagrania", "h2"))
        head.addStretch(1)
        self.btn_all = QPushButton("Zobacz wszystkie  →")
        self.btn_all.setObjectName("linkSm")
        self.btn_all.setCursor(Qt.PointingHandCursor)
        self.btn_all.clicked.connect(self._toggle_all)
        head.addWidget(self.btn_all)
        v.addLayout(head)
        v.addSpacing(18)
        self.recent = frame("table")
        self.recent_lay = QVBoxLayout(self.recent)
        self.recent_lay.setContentsMargins(0, 0, 0, 0)
        self.recent_lay.setSpacing(0)
        v.addWidget(self.recent)
        v.addSpacing(34)
        v.addWidget(label("Nagrania są analizowane lokalnie na tym komputerze; wyniki zapisujemy w output/app.", "small"))
        v.addStretch(1)
        return page

    @staticmethod
    def _assessment(num: str, title: str, lines: list[str], extra=None, note: str | None = None) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(0)
        n = label(num, "num")
        n.setFixedWidth(37)
        n.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        n.setContentsMargins(0, 3, 0, 0)
        row.addWidget(n, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(6)
        col.addWidget(label(title, "h6"))
        col.addSpacing(4)
        for line in lines:
            col.addWidget(label(line, "body12"))
        if extra is not None:
            col.addSpacing(6)
            col.addLayout(extra)
        if note:
            col.addSpacing(10)
            col.addWidget(label(note, "small"))
        row.addLayout(col, 1)
        return row

    def _refresh_recent(self) -> None:
        while self.recent_lay.count():
            it = self.recent_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        cols = (24, 470, 680, 884)
        head = QWidget()
        head.setFixedHeight(42)
        for x, text in zip(cols, ("NAGRANIE", "DODANO", "STATUS", "WYKRYCIA")):
            lb = label(text, "colHead")
            lb.setParent(head)
            lb.move(x, 16)
        self.recent_lay.addWidget(head)
        self.recent_lay.addWidget(hline())
        rows = list(reversed(self.history))
        self.btn_all.setVisible(len(rows) > 3)
        self.btn_all.setText("Pokaż mniej  ←" if self.show_all else "Zobacz wszystkie  →")
        if not rows:
            empty = QWidget()
            empty.setFixedHeight(61)
            lb = label("Brak nagrań w tej sesji. Dodaj pierwszy film powyżej.", "body12")
            lb.setParent(empty)
            lb.move(24, 22)
            self.recent_lay.addWidget(empty)
            return
        for log in rows if self.show_all else rows[:3]:
            row = Clickable()
            row.setObjectName("row")
            row.setFixedHeight(61)
            done = log.outputs.get("status") == "done"
            row.setCursor(Qt.PointingHandCursor if done else Qt.ArrowCursor)
            row.clicked.connect(lambda lg=log: self.show_results(lg) if lg.outputs.get("status") == "done" else None)
            icon = label("▷", "rowIcon")
            icon.setParent(row)
            icon.move(24, 16)
            name = label(log.path.name, "text13m")
            name.setParent(row)
            name.move(60, 12)
            meta = label(f"{mmss(log.duration_s)}  ·  {human_size(log.path)}", "small")
            meta.setParent(row)
            meta.move(60, 33)
            added = label(when(log.added), "body12")
            added.setParent(row)
            added.move(470, 20)
            st = log.outputs.get("status", "running")
            text, role = {"done": ("✓  Zakończona", "pillOk"), "cancelled": ("–  Przerwana", "pillNeu"),
                          "error": ("!  Błąd", "pillWarn")}.get(st, ("●  W toku", "pillSoft"))
            pill = label(text, role)
            pill.setParent(row)
            pill.move(680, 14)
            n = log.outputs.get("events")
            cnt = label("—" if n is None else f"{n} {self._plural(n)}", "text12")
            cnt.setParent(row)
            cnt.move(884, 20)
            if done:
                arr = label("→", "chev")
                arr.setParent(row)
                arr.move(1070, 16)
            self.recent_lay.addWidget(row)

    @staticmethod
    def _plural(n: int) -> str:
        if n == 1:
            return "zdarzenie"
        return "zdarzenia" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else "zdarzeń"

    def _toggle_all(self) -> None:
        self.show_all = not self.show_all
        self._refresh_recent()

    # ---------------------------------------------------------- screen 2: analysis in progress
    def _build_progress(self) -> QWidget:
        page = QWidget()
        page.setObjectName("page")
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self._heading(label("ANALIZA W TOKU", "eyebrow"), label("Szukamy tego, co ważne.", "h1"),
                      label("Rozpoznajemy pojazdy służb i niezależnie oceniamy aktywność ich świateł ostrzegawczych.",
                            "sub"), v)
        v.addSpacing(30)
        v.addWidget(self._steps_bar(2))
        v.addSpacing(24)

        row = QHBoxLayout()
        row.setSpacing(24)
        card = frame("card")
        card.setMinimumHeight(530)
        cv = QVBoxLayout(card)
        cv.setContentsMargins(39, 23, 39, 30)
        cv.setSpacing(0)
        self.prog_status = label("●  Przetwarzanie nagrania", "pillSoft")
        cv.addWidget(self.prog_status, 0, Qt.AlignHCenter)
        cv.addSpacing(31)
        self.ring = ProgressRing()  # replaced on screen by the live view
        self.live = VideoCanvas()  # same drawing as the results player
        self.live.setFixedSize(640, 360)
        cv.addWidget(self.live, 0, Qt.AlignHCenter)
        cv.addSpacing(18)
        self.prog_title = label("Rozpoznajemy pojazdy i stan świateł", "h9")  # no room next to the live view
        self.prog_remain = label("Przygotowanie…", "remain")
        cv.addWidget(self.prog_remain, 0, Qt.AlignHCenter)
        cv.addStretch(1)
        self.prog_bar = Bar(5)
        cv.addWidget(self.prog_bar)
        cv.addSpacing(16)
        foot = QHBoxLayout()
        self.prog_time = label("00:00 z 00:00 nagrania", "small")
        self.prog_frames = label("0 / 0 klatek", "small")
        foot.addWidget(self.prog_time)
        foot.addStretch(1)
        foot.addWidget(self.prog_frames)
        cv.addLayout(foot)
        row.addWidget(card, 1)

        side = frame("card")
        side.setFixedWidth(376)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(23, 24, 23, 28)
        sv.setSpacing(0)
        sv.addWidget(label("Krok po kroku", "h2"))
        sv.addSpacing(40)
        self.proc_steps = []
        specs = [("Wczytanie nagrania", "Plik wczytany"), ("Przygotowanie modeli", "Modele OpenVINO"),
                 ("Pojazdy i stan świateł", "Dwie niezależne oceny w toku"),
                 ("Tworzenie raportu", "Pojazdy, światła i momenty wykryć")]
        for i, (t, s) in enumerate(specs, 1):
            r = QHBoxLayout()
            r.setSpacing(18)
            circ = label(str(i), "stepTodo")
            circ.setFixedSize(30, 30)
            circ.setStyleSheet("border-radius:15px;")
            r.addWidget(circ, 0, Qt.AlignTop)
            col = QVBoxLayout()
            col.setSpacing(6)
            tt = label(t, "text14m")
            ss = label(s, "small")
            col.addWidget(tt)
            col.addWidget(ss)
            r.addLayout(col, 1)
            sv.addLayout(r)
            self.proc_steps.append((circ, tt, ss, str(i)))
            if i < len(specs):
                conn = QHBoxLayout()
                conn.setContentsMargins(14, 2, 0, 2)
                ln = frame("vline")
                ln.setFixedSize(1, 42)
                conn.addWidget(ln)
                conn.addStretch(1)
                sv.addLayout(conn)
        sv.addStretch(1)
        sv.addWidget(hline())
        sv.addSpacing(21)
        sv.addWidget(label("Nie zamykaj tego okna.", "text12m"))
        sv.addSpacing(8)
        sv.addWidget(label("Wyniki pojawią się tutaj automatycznie.", "small"))
        row.addWidget(side)
        v.addLayout(row)
        v.addSpacing(24)

        strip = frame("strip")
        strip.setFixedHeight(70)
        sl = QHBoxLayout(strip)
        sl.setContentsMargins(22, 0, 32, 0)
        sl.setSpacing(16)
        sl.addWidget(label("▷", "stripIcon"))
        col = QVBoxLayout()
        col.setSpacing(6)
        col.addStretch(1)
        self.prog_file = label("—", "text14m")
        self.prog_meta = label("—", "body12")
        col.addWidget(self.prog_file)
        col.addWidget(self.prog_meta)
        col.addStretch(1)
        sl.addLayout(col, 1)
        cancel = QPushButton("Anuluj analizę")
        cancel.setObjectName("ghost")
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.clicked.connect(self.cancel)
        sl.addWidget(cancel)
        v.addWidget(strip)
        v.addStretch(1)
        return page

    def _steps_bar(self, current: int) -> QFrame:
        bar = frame("strip")
        bar.setFixedHeight(60)
        h = QHBoxLayout(bar)
        h.setContentsMargins(24, 0, 24, 0)
        h.setSpacing(14)
        names = ["Dodaj nagranie", "Analiza AI", "Sprawdź wyniki"]
        for i, n in enumerate(names, 1):
            role = "stepDone" if i < current else ("stepCur" if i == current else "stepNext")
            c = label("✓" if i < current else str(i), role)
            c.setFixedSize(28, 28)
            c.setStyleSheet("border-radius:14px;")
            h.addWidget(c)
            h.addWidget(label(n, "text13m" if i == current else "body13"))
            if i < len(names):
                h.addStretch(1)
                h.addWidget(label("→", "arrow"))
                h.addStretch(1)
        h.addStretch(2)
        return bar

    def _set_proc_step(self, active: int, subs: dict | None = None) -> None:
        """Mark processing steps: ``< active`` done, ``== active`` in progress, rest pending."""
        for i, (circ, tt, ss, num) in enumerate(self.proc_steps, 1):
            role = "stepDone" if i < active else ("stepNow" if i == active else "stepTodo")
            circ.setObjectName(role)
            circ.setText("✓" if i < active else num)
            repolish(circ)
            tt.setStyleSheet("" if i <= active else f"color:{T['muted']};")
            if subs and i in subs:
                ss.setText(subs[i])

    # ---------------------------------------------------------- screen 3: results
    def _build_results(self) -> QWidget:
        page = QWidget()
        page.setObjectName("page")
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        top = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(0)
        col.addWidget(label("●  ANALIZA ZAKOŃCZONA", "eyebrowOk"))
        col.addSpacing(14)
        col.addWidget(label("Ważne momenty. W jednym miejscu.", "h1s"))
        col.addSpacing(10)
        meta = QHBoxLayout()
        meta.setSpacing(18)
        self.res_file = label("—", "sub")
        self.res_meta = label("—", "body13")
        meta.addWidget(self.res_file)
        meta.addWidget(self.res_meta)
        meta.addStretch(1)
        col.addLayout(meta)
        top.addLayout(col, 1)
        dl = QPushButton("↓  Pobierz raport")
        dl.setObjectName("primary")
        dl.setFixedSize(176, 44)
        dl.setCursor(Qt.PointingHandCursor)
        dl.clicked.connect(self.save_report)
        top.addWidget(dl, 0, Qt.AlignVCenter)
        v.addLayout(top)
        v.addSpacing(26)

        stats = QHBoxLayout()
        stats.setSpacing(24)
        self.stat_vals = {}
        for key, text in (("vehicles", "Wykryte pojazdy służb"), (LIGHT_ACTIVE, "Światła aktywne"),
                          (LIGHT_INACTIVE, "Światła nieaktywne"), (LIGHT_UNKNOWN, "Stan świateł nieokreślony")):
            c = frame("cardSm")
            c.setFixedHeight(86)
            cl = QVBoxLayout(c)
            cl.setContentsMargins(19, 12, 19, 14)
            cl.setSpacing(4)
            val = label("0", "big27ok" if key == LIGHT_ACTIVE else "big27")
            cl.addWidget(val)
            cl.addWidget(label(text, "body12"))
            self.stat_vals[key] = val
            stats.addWidget(c, 1)
        v.addLayout(stats)
        v.addSpacing(25)

        row = QHBoxLayout()
        row.setSpacing(24)
        leftc = QVBoxLayout()
        leftc.setSpacing(16)
        self.player = Player()
        self.player.position.connect(self._on_position)
        leftc.addWidget(self.player, 1)
        self.timeline_card = tl = frame("card")
        tl.setFixedHeight(132)
        tl.setStyleSheet("QFrame#card { border-radius:12px; }")
        tv = QVBoxLayout(tl)
        tv.setContentsMargins(19, 15, 19, 12)
        tv.setSpacing(10)
        th = QHBoxLayout()
        th.setSpacing(28)
        th.addWidget(label("Oś czasu wykryć", "h8"))
        th.addStretch(1)
        self.legend = QHBoxLayout()
        self.legend.setSpacing(28)
        th.addLayout(self.legend)
        th.addSpacing(70)
        tv.addLayout(th)
        self.timeline = Timeline()
        self.timeline.seek.connect(lambda t: self.player.seek_time(t))
        tv.addWidget(self.timeline, 1)
        leftc.addWidget(tl)
        row.addLayout(leftc, 1)

        evc = frame("card")
        evc.setFixedWidth(360)
        evc.setStyleSheet("QFrame#card { border-radius:12px; }")
        ev = QVBoxLayout(evc)
        ev.setContentsMargins(11, 19, 11, 16)
        ev.setSpacing(0)
        t1 = label("Pojazdy i stan świateł", "h7")
        t1.setContentsMargins(8, 0, 0, 0)
        ev.addWidget(t1)
        ev.addSpacing(10)
        t2 = label("Dwie niezależne oceny dla każdego wykrycia.", "small")
        t2.setContentsMargins(8, 0, 0, 0)
        ev.addWidget(t2)
        ev.addSpacing(18)
        self.events_box = QWidget()
        self.events_box.setObjectName("eventsBox")
        self.events_box.setStyleSheet("QWidget#eventsBox { background:transparent; }")
        self.events_lay = QVBoxLayout(self.events_box)
        self.events_lay.setContentsMargins(0, 0, 0, 0)
        self.events_lay.setSpacing(12)
        es = QScrollArea()
        es.setWidgetResizable(True)
        es.setWidget(self.events_box)
        es.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background:transparent; }")
        ev.addWidget(es, 1)
        ev.addSpacing(12)
        t3 = label("Procenty: pewność typu pojazdu i stanu świateł.", "tiny")
        t3.setContentsMargins(8, 0, 0, 0)
        ev.addWidget(t3)
        row.addWidget(evc)
        v.addLayout(row)
        v.addSpacing(24)

        info = frame("info")
        info.setFixedHeight(68)
        il = QHBoxLayout(info)
        il.setContentsMargins(21, 0, 21, 0)
        il.setSpacing(22)
        il.addWidget(label("i", "infoIcon"))
        icol = QVBoxLayout()
        icol.setSpacing(8)
        icol.addStretch(1)
        icol.addWidget(label("Wykrycie pojazdu i aktywność świateł to niezależne wyniki.", "text13m"))
        icol.addWidget(label("Nie można ocenić świateł? To nie znaczy, że są wyłączone. Zweryfikuj nagranie; "
                             "sam typ pojazdu nie określa uprzywilejowania.", "body12"))
        icol.addStretch(1)
        il.addLayout(icol, 1)
        v.addWidget(info)
        v.addStretch(1)
        self.event_cards: list[tuple[QFrame, dict]] = []
        return page

    def _event_card(self, e: dict) -> QFrame:
        card = Clickable()
        card.setObjectName("event")
        card.setFixedHeight(114)
        card.setCursor(Qt.PointingHandCursor)
        card.clicked.connect(lambda: self.player.seek_time(e["start_s"]))
        v = QVBoxLayout(card)
        v.setContentsMargins(12, 10, 12, 6)
        v.setSpacing(0)
        top = QHBoxLayout()
        top.addWidget(label(e["type_name"], "h8"))
        top.addStretch(1)
        top.addWidget(label(f"{e['type_conf'] * 100:.0f}%", "pct"))
        v.addLayout(top)
        v.addSpacing(8)
        v.addWidget(label(f"{mmss(e['start_s'])} – {mmss(e['end_s'])}  ·  Pewność typu pojazdu", "tiny"))
        v.addSpacing(9)
        role, text = {LIGHT_ACTIVE: ("stateOk", "Światła: Aktywne"), LIGHT_INACTIVE: ("stateNeu", "Światła: Nieaktywne"),
                      LIGHT_UNKNOWN: ("stateWarn", "Światła: Nie można ocenić")}[e["light"]]
        st = frame(role)
        st.setFixedHeight(31)
        sl = QHBoxLayout(st)
        sl.setContentsMargins(10, 0, 12, 0)
        a = QLabel(text)
        a.setStyleSheet("font-size:11px; font-weight:500;")
        b = QLabel("—" if e["light_conf"] is None else f"{e['light_conf'] * 100:.0f}%")
        b.setStyleSheet("font-size:11px; font-weight:600;")
        sl.addWidget(a)
        sl.addStretch(1)
        sl.addWidget(b)
        v.addWidget(st)
        v.addSpacing(5)
        v.addWidget(label("Widoczność świateł niewystarczająca" if e["light"] == LIGHT_UNKNOWN
                          else "Ocena świateł w całym oznaczonym przedziale", "micro"))
        return card

    def show_results(self, log: AnalysisLog) -> None:
        """Fill and show the results screen for an analysis."""
        self.result_log = log
        events = log.events()
        summ = log.summary(events)
        for k, w in self.stat_vals.items():
            w.setText(str(summ[k]))
        self.res_file.setText(log.path.name)
        w, h = log.size
        self.res_meta.setText(f"·  {mmss(log.duration_s)}  ·  {w} × {h}  ·  {when(log.added)}")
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
            self.events_lay.addWidget(label("Nie wykryto pojazdów służb w tym nagraniu.", "body12", wrap=True))
        self.events_lay.addStretch(1)
        while self.legend.count():
            it = self.legend.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        for vt in dict.fromkeys(e["type"] for e in events):
            lg = QLabel(f"● {SHORT_NAMES.get(vt, vt)}")
            lg.setStyleSheet(f"font-size:10px; color:{type_color(vt)}; background:transparent;")
            lg.setProperty("vtype", vt)
            self.legend.addWidget(lg)
        self.timeline_card.setFixedHeight(132 + 20 * len(log.alarms))
        self.timeline.set_data(events, log.duration_s, log.alarms)
        self.player.load(log)
        self.go("results")

    def _on_position(self, t: float) -> None:
        self.timeline.set_pos(t)
        for card, e in self.event_cards:
            hi = e["start_s"] - 0.05 <= t <= e["end_s"] + 0.05
            if card.property("hi") != hi:
                card.setProperty("hi", hi)
                repolish(card)

    # ---------------------------------------------------------- navigation, theme, dialogs
    def go(self, page: str) -> None:
        """Switch screen and update breadcrumb / navigation."""
        idx = {"upload": 0, "progress": 1, "results": 2}[page]
        if page != "results":
            self.player.pause()
        self.stack.setCurrentIndex(idx)
        self.crumb.setText("Wyniki analizy" if page == "results" else "Nowa analiza")
        for b, on in ((self.nav_new, page in ("upload", "progress")), (self.nav_reports, page == "results"),
                      (self.nav_recordings, False)):
            b.setProperty("active", on)
            repolish(b)

    def set_theme(self, name: str) -> None:
        """Apply the light or dark palette from the design."""
        self.theme = name
        T.clear()
        T.update(THEMES[name])
        QApplication.instance().setStyleSheet(qss())
        for b, n in ((self.btn_light, "light"), (self.btn_dark, "dark")):
            b.setProperty("selected", n == name)
            repolish(b)
        if self.result_log is not None and self.stack.currentIndex() == 2:
            for i in range(self.legend.count()):
                w = self.legend.itemAt(i).widget()
                if w is not None:
                    w.setStyleSheet(f"font-size:10px; color:{type_color(w.property('vtype'))}; background:transparent;")
        self._set_proc_step(getattr(self, "_proc_active", 1))
        self.update()
        for w in self.findChildren(QWidget):
            w.update()

    def _set_system(self, state: str) -> None:
        text, role = {"ready": ("System gotowy", "ok11"), "loading": ("Ładowanie modeli…", "num"),
                      "running": ("Analiza w toku", "num"), "error": ("Błąd analizy", "ok11")}[state]
        self.sys_text.setText(text)
        self.sys_dot.setObjectName(role)
        self.sys_dot.setStyleSheet(f"color:{T['warn_fg']};" if state == "error" else "")
        repolish(self.sys_dot)

    def _show_recordings(self) -> None:
        if self.busy:
            self.go("progress")
            return
        self.go("upload")
        sa: QScrollArea = self.page_upload
        QTimer.singleShot(0, lambda: sa.ensureWidgetVisible(self.recent))
        self.nav_new.setProperty("active", False)
        repolish(self.nav_new)
        self.nav_recordings.setProperty("active", True)
        repolish(self.nav_recordings)

    def _show_last_report(self) -> None:
        done = [lg for lg in self.history if lg.outputs.get("status") == "done"]
        if self.result_log is not None:
            self.go("results")
        elif done:
            self.show_results(done[-1])
        else:
            QMessageBox.information(self, "Raporty", "Brak raportów. Dodaj nagranie, aby rozpocząć analizę.")

    def _help(self) -> None:
        QMessageBox.information(
            self, "Centrum pomocy",
            "1. Dodaj film (przeciągnij go do okna lub kliknij „Wybierz plik”, Ctrl+O).\n"
            "2. Analiza: wykrywamy pojazdy, rozpoznajemy typ i oceniamy miganie świateł (Esc przerywa).\n"
            "3. Wyniki: odtwarzacz z ramkami pojazdów i świateł, oś czasu i lista wykryć. Kliknij wykrycie lub "
            "oś czasu, aby przejść do danego momentu; Spacja wstrzymuje odtwarzanie.\n\n"
            f"Metoda: {MODEL_NAME}. Wyniki zapisujemy w output/app (wideo z adnotacjami, JSONL, "
            "raport JSON).")

    def _settings(self) -> None:
        d = SettingsDialog(self, self.opts, self.devs)
        if d.exec():
            self.opts.update(d.values())

    def _space(self) -> None:
        if self.stack.currentIndex() == 2:
            self.player.toggle()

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
        """Start analysing a video (cancels a running analysis first)."""
        p = Path(path)
        if p.suffix.lower() not in VIDEO_EXT or not p.exists():
            QMessageBox.warning(self, "Nieobsługiwany plik", f"To nie jest plik wideo: {p.name}")
            return
        if self.busy:
            self.worker.stop_flag = True
            self._pending = str(p)
            return
        self._pending = None
        self.worker.stop_flag = False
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
        self.prog_file.setText(p.name)
        w, h = self.log.size
        self.prog_meta.setText(f"{human_size(p)}  ·  {mmss(n / fps if fps else 0)}  ·  {w} × {h}")
        self.ring.set_value(0)
        self.live.set_frame(None, [], "", {})
        self.prog_bar.set_value(0)
        self.prog_remain.setText("Przygotowanie…")
        self.prog_time.setText(f"00:00 z {mmss(n / fps if fps else 0)} nagrania")
        self.prog_frames.setText(f"0 / {n:,} klatek".replace(",", " "))
        self._proc_active = 2
        self._set_proc_step(2, {1: f"{human_size(p)} · plik wczytany", 2: "Ładowanie modeli OpenVINO…",
                                3: "Dwie niezależne oceny w toku", 4: "Pojazdy, światła i momenty wykryć"})
        self.busy = True
        self.go("progress")
        self._t0 = time.perf_counter()
        self.start_job.emit(str(p), dict(self.opts))

    def cancel(self) -> None:
        """Cancel the running analysis."""
        if self.busy:
            self.worker.stop_flag = True

    def on_status(self, status: str, msg: str) -> None:
        """Worker status: model loading or processing."""
        if status == "ready":
            if not self.busy:
                self._set_system("ready")
            return
        if status == "loading":
            self._set_system("loading")
            self.prog_status.setText("●  Ładowanie modeli")
        elif status == "running":
            self._set_system("running")
            self.prog_status.setText("●  Przetwarzanie nagrania")
            dev = msg.split()[0].split(":")[1] if msg.startswith("YOLO:") else self.opts["det_device"]
            self._proc_active = 3
            self._set_proc_step(3, {2: f"Modele gotowe · {dev}"})

    def on_state(self, st: dict) -> None:
        """Per-frame state from the worker."""
        img = st.pop("_frame", None)
        if self.log is None:
            return
        self.log.add(st)
        tot = st["total_frames"] or self.log.total_frames or 1
        done = st["frame_index"] + 1
        if img is not None:  # live view, drawn exactly like the results player
            i = st["frame_index"]
            objs = self.log.frames[i] if i < len(self.log.frames) else []
            self.live.set_frame(img, objs, f"●  {self.log.path.stem.upper()}   /   {mmss(st['t_s'])}",
                                self.log.alarms_at(i))
        frac = min(1.0, done / tot)
        if done % 3 and done < tot:   # the progress view does not need every frame
            return
        self.ring.set_value(frac)
        self.prog_bar.set_value(frac)
        fps = max(st["fps_avg"], 1e-3)
        self.prog_remain.setText(f"Pozostało około {max(0, (tot - done) / fps):.0f} s  ·  {st['fps_avg']:.0f} FPS")
        self.prog_time.setText(f"{mmss(st['t_s'])} z {mmss(tot / (st['src_fps'] or 30))} nagrania")
        self.prog_frames.setText(f"{done:,} / {tot:,} klatek".replace(",", " "))

    def on_finished(self, stats: dict) -> None:
        """Analysis finished or was cancelled."""
        self.busy = False
        log = self.log
        self._set_system("ready")
        if stats.get("interrupted"):
            log.outputs["status"] = "cancelled"
            self._refresh_recent()
            if self._pending:
                self.start(self._pending)
            else:
                self.go("upload")
            return
        self._proc_active = 4
        self._set_proc_step(4)
        self.ring.set_value(1.0)
        self.prog_bar.set_value(1.0)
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
        self._set_proc_step(5)
        self._refresh_recent()
        self.show_results(log)

    def on_failed(self, msg: str) -> None:
        """Analysis failed."""
        self.busy = False
        if self.log is not None:
            self.log.outputs["status"] = "error"
        self._set_system("error")
        self._refresh_recent()
        self.go("upload")
        QMessageBox.critical(self, "Błąd analizy", msg)

    def save_report(self) -> None:
        """Save the JSON report of the displayed analysis."""
        if self.result_log is None:
            return
        default = ROOT / "output" / "app" / f"{self.result_log.path.stem}_report.json"
        f, _ = QFileDialog.getSaveFileName(self, "Zapisz raport", str(default), "JSON (*.json)")
        if f:
            Path(f).write_text(json.dumps(self.result_log.to_report(), indent=1, ensure_ascii=False))

    def closeEvent(self, e):  # noqa: N802
        """Stop the worker before closing."""
        self.worker.stop_flag = True
        self.player.pause()
        self.thread.quit()
        self.thread.wait(3000)
        super().closeEvent(e)


def main() -> int:
    """Start the desktop app."""
    parser = argparse.ArgumentParser(description="Uruchom RESCUE LENS z modelem tcn_lab.")
    parser.add_argument("video", nargs="?", help="nagranie do analizy")
    args = parser.parse_args()
    app = QApplication([sys.argv[0]])
    app.setApplicationName("RESCUE LENS")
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
