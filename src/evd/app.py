"""Desktop app: drop a video into the window -> live result + events, FPS, devices, flashing waveform.

    python -m src.evd.app                   # empty window; drop a video or click "Open video"
    python -m src.evd.app path/to/video.mp4 # starts with this video
Shortcuts: SPACE pause · N next frame · Ctrl+O open · Esc stop
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

# Qt must be imported BEFORE cv2 (opencv-python sets its own Qt plugin path)
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
                               QSplitter, QVBoxLayout, QWidget)

_qt_plugin_env = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
import cv2  # noqa: E402
if _qt_plugin_env is None:
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

from . import devices  # noqa: E402
from .config import Config  # noqa: E402
from .main import ROOT, Pipeline  # noqa: E402
from .session import NAMES, Session  # noqa: E402

try:  # methods of the ev_pipeline package (variants A and B); optional
    from ev_pipeline.gui_backend import METHODS, GuiPipeline  # noqa: E402
except ImportError:  # pragma: no cover - GUI still works with the evd rules only
    METHODS, GuiPipeline = ("K: rules (evd)",), None

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
DATASET = Path("/app/dataset") if Path("/app/dataset").exists() else ROOT.parent / "dataset_ujednolicony"

C_BG, C_PANEL, C_PANEL2, C_LINE = "#0e1116", "#161b22", "#1c232c", "#2a323d"
C_TEXT, C_MUTED, C_RED, C_GREEN, C_BLUE, C_YELLOW, C_AMBER = (
    "#e6edf3", "#8b97a5", "#ff3b3b", "#2ecc71", "#3d8bff", "#ffe14d", "#ffb020")
LIGHT_COLOR = {"blue": C_BLUE, "red": C_RED, "blue+red": "#b45cff", "amber": C_AMBER}

STYLE = f"""
QWidget {{ background:{C_BG}; color:{C_TEXT}; font-size:13px; }}
QGroupBox {{ background:{C_PANEL}; border:1px solid {C_LINE}; border-radius:8px; margin-top:16px; padding:10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left:10px; padding:0 4px; color:{C_MUTED}; font-weight:700;
                    text-transform:uppercase; letter-spacing:1px; font-size:11px; }}
QPushButton {{ background:{C_PANEL2}; border:1px solid #3b4756; border-radius:6px; padding:6px 12px; font-weight:600; }}
QPushButton:hover {{ border-color:#566577; }}
QPushButton:disabled {{ color:#55606c; border-color:{C_LINE}; }}
QPushButton#primary {{ background:{C_BLUE}; border-color:{C_BLUE}; color:white; }}
QComboBox, QPlainTextEdit {{ background:{C_PANEL2}; border:1px solid #3b4756; border-radius:5px; padding:3px 6px; }}
QListWidget {{ background:{C_PANEL}; border:0; }}
QListWidget::item {{ padding:4px 6px; margin:1px 0; border-radius:5px; background:{C_PANEL2}; }}
QProgressBar {{ background:{C_PANEL2}; border:0; border-radius:3px; height:6px; }}
QProgressBar::chunk {{ background:{C_BLUE}; border-radius:3px; }}
QScrollArea {{ border:0; }}
QSplitter::handle {{ background:{C_LINE}; }}
"""


def bgr_to_qimage(frame) -> QImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


# ---------------------------------------------------------------- processing thread
class Worker(QObject):
    frame = Signal(QImage, dict)
    status = Signal(str, str)          # status, message
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.pipeline: Pipeline | None = None
        self.key = None
        self.paused = False
        self.step = False
        self.stop_flag = False
        self.max_width = 1600

    def run(self, path: str, opts: dict) -> None:
        try:
            method = opts.get("method", METHODS[0])
            key = (method, opts["detector_model"], opts["det_device"], opts["app_device"], opts["type_backend"],
                   int(opts["detect_every_n"]))
            if self.pipeline is None or key != self.key:
                self.status.emit("loading", "Loading models (the first start can take a few seconds)...")
                if method.startswith("K") or GuiPipeline is None:
                    cfg = Config()
                    cfg.detector_model, cfg.detector_device, cfg.appearance_device, cfg.type_backend = key[1:5]
                    self.pipeline = Pipeline(cfg)
                else:
                    self.pipeline = GuiPipeline(method, ROOT / "models", opts["det_device"], opts["app_device"],
                                                int(opts["detect_every_n"]))
                self.key = key
            cfg = self.pipeline.cfg
            cfg.detect_every_n, cfg.debug = int(opts["detect_every_n"]), bool(opts["debug"])
            self.status.emit("running", self.pipeline.info)
            stats = self.pipeline.process(path, ROOT / "output" / "app", write_video=True,
                                          realtime=opts["realtime"], hook=self._hook, verbose=False)
            stats["interrupted"] = self.stop_flag
            self.finished.emit(stats)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")

    def _hook(self, frame, state: dict) -> bool:
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        self.frame.emit(bgr_to_qimage(frame), state)
        if self.paused and not self.stop_flag:
            self.status.emit("paused", "Paused: SPACE resumes, N steps one frame")
            while self.paused and not self.stop_flag and not self.step:
                time.sleep(0.03)
            if not self.paused:
                self.status.emit("running", self.pipeline.info)
        self.step = False
        return not self.stop_flag


# ---------------------------------------------------------------- widgets
class VideoView(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._img: QImage | None = None
        self.setStyleSheet(f"background:#07090c; border:2px dashed #3b4756; border-radius:10px; color:{C_MUTED};"
                           "font-size:18px;")
        self.setText("Drop an MP4 video here\n\nor click \"Open video\" (Ctrl+O)")

    def set_image(self, img: QImage) -> None:
        if self._img is None:
            self.setStyleSheet("background:#07090c; border:1px solid #2a323d; border-radius:10px;")
        self._img = img
        self._refresh()

    def resizeEvent(self, e):  # noqa: N802
        self._refresh()
        super().resizeEvent(e)

    def _refresh(self):
        if self._img is not None:
            self.setPixmap(QPixmap.fromImage(self._img).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class WaveWidget(QWidget):
    """Flashing waveform: light-bar level + flashing quality; red background = alert."""

    def __init__(self, session_ref):
        super().__init__()
        self.session_ref = session_ref
        self.setMinimumHeight(130)

    def paintEvent(self, _):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(self.rect(), QColor(C_PANEL))
        pen = QPen(QColor(C_LINE))
        for k in range(5):
            y = 8 + k * (H - 16) / 4
            p.setPen(pen)
            p.drawLine(0, int(y), W, int(y))
        hist = list(self.session_ref().history)
        if not hist:
            p.setPen(QColor(C_MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "the strobe waveform will appear here")
            return
        n = self.session_ref().history.maxlen
        dx = W / n
        x0 = W - len(hist) * dx
        for i, h in enumerate(hist):
            if h["alert"]:
                p.fillRect(QRectF(x0 + i * dx, 0, dx + 0.6, H), QColor(255, 59, 59, 50))

        def line(key, color, width):
            p.setPen(QPen(QColor(color), width))
            pts = [QPointF(x0 + i * dx, H - 8 - h[key] * (H - 16)) for i, h in enumerate(hist)]
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
        line("score", C_BLUE, 1.4)
        line("level", C_YELLOW, 2.2)


def group(title: str, widget: QWidget) -> QGroupBox:
    g = QGroupBox(title)
    lay = QVBoxLayout(g)
    lay.setContentsMargins(8, 10, 8, 8)
    lay.addWidget(widget)
    return g


def metric(label: str) -> tuple[QWidget, QLabel]:
    w = QFrame()
    w.setStyleSheet(f"background:{C_PANEL2}; border-radius:7px;")
    lay = QVBoxLayout(w)
    lay.setContentsMargins(8, 6, 8, 6)
    k = QLabel(label)
    k.setStyleSheet(f"color:{C_MUTED}; font-size:11px; background:transparent;")
    v = QLabel("—")
    v.setStyleSheet("font: 700 20px monospace; background:transparent;")
    lay.addWidget(k)
    lay.addWidget(v)
    return w, v


STEPS = [
    ("decode", "Video decoding", "FFmpeg (OpenCV) on a background thread, frames prefetched"),
    ("detect", "Vehicle detection", "YOLO + ByteTrack: boxes and stable vehicle IDs"),
    ("flash", "Flashing analysis", "HSV on the vehicle roof: only pixels that switch on and off"),
    ("type", "Vehicle type", "CLIP / DINOv2, only for candidates with blue/red light"),
    ("decision", "Decision", "emergency type + flashing + confirmation + hysteresis"),
    ("draw", "Annotation", "boxes, light bar, FPS panel"),
]


# ---------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    start_job = Signal(str, dict)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Emergency Vehicle Detection — Edge AI · Intel OpenVINO")
        self.setAcceptDrops(True)
        self.resize(1500, 900)
        self.session = Session()
        self.devs = devices.available()

        # worker thread
        self.thread = QThread(self)
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.start_job.connect(self.worker.run)
        self.worker.frame.connect(self.on_frame)
        self.worker.status.connect(self.on_status)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.thread.start()
        self.busy = False

        # --- left side
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        self.banner = QLabel("No video")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setMinimumHeight(44)
        self._banner(None)
        head.addWidget(self.banner, 1)
        self.status_lbl = QLabel("IDLE")
        self.status_lbl.setStyleSheet(f"font:700 12px monospace; padding:6px 10px; background:{C_PANEL2}; border-radius:6px;")
        head.addWidget(self.status_lbl)
        for d in ("CPU", "GPU", "NPU"):
            on = any(a.startswith(d) for a in self.devs)
            chip = QLabel(d if on else f"{d} —")
            chip.setToolTip("available in OpenVINO" if on else "not available on this computer")
            chip.setStyleSheet(f"font:700 11px monospace; padding:5px 8px; border-radius:10px; border:1px solid "
                               f"{'#3b4756' if on else C_LINE}; color:{C_TEXT if on else C_MUTED};")
            head.addWidget(chip)
        lv.addLayout(head)

        self.view = VideoView()
        lv.addWidget(self.view, 1)

        ctr = QHBoxLayout()
        self.btn_open = QPushButton("📂  Open video")
        self.btn_open.setObjectName("primary")
        self.btn_open.clicked.connect(self.open_dialog)
        self.btn_pause = QPushButton("⏸  Pause")
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_step = QPushButton("⏭  Step")
        self.btn_step.clicked.connect(self.step)
        self.btn_stop = QPushButton("⏹  Stop")
        self.btn_stop.clicked.connect(self.stop)
        for b in (self.btn_open, self.btn_pause, self.btn_step, self.btn_stop):
            ctr.addWidget(b)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(8)
        ctr.addWidget(self.progress, 1)
        self.pos_lbl = QLabel("—")
        self.pos_lbl.setStyleSheet(f"color:{C_MUTED}; font-family:monospace;")
        ctr.addWidget(self.pos_lbl)
        lv.addLayout(ctr)

        self.wave_title = QLabel("Flashing signal: strobe waveform")
        self.wave_title.setStyleSheet(f"color:{C_MUTED}; font-weight:700; font-size:11px; text-transform:uppercase;")
        lv.addWidget(self.wave_title)
        self.wave = WaveWidget(lambda: self.session)
        lv.addWidget(self.wave)
        legend = QLabel(f"<span style='color:{C_YELLOW}'>━</span> light-bar level (0-1) &nbsp;&nbsp;"
                        f"<span style='color:{C_BLUE}'>━</span> flashing quality &nbsp;&nbsp;"
                        f"<span style='color:{C_RED}'>█</span> alert active")
        legend.setStyleSheet(f"color:{C_MUTED}; font-size:12px;")
        lv.addWidget(legend)

        # --- right side
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(4, 0, 4, 0)

        self.events = QListWidget()
        self.events.setMinimumHeight(220)
        self.events.setWordWrap(True)
        rv.addWidget(group("Events: what was detected and when", self.events))

        mw = QWidget()
        mg = QHBoxLayout(mw)
        mg.setContentsMargins(0, 0, 0, 0)
        col1, col2 = QVBoxLayout(), QVBoxLayout()
        f1, self.m_fps = metric("whole-pipeline FPS")
        f2, self.m_avg = metric("average FPS")
        f3, self.m_ttal = metric("first alert after")
        f4, self.m_pct = metric("frames with alert")
        col1.addWidget(f1)
        col1.addWidget(f3)
        col2.addWidget(f2)
        col2.addWidget(f4)
        mg.addLayout(col1)
        mg.addLayout(col2)
        rv.addWidget(group("Result", mw))

        self.active_lbl = QLabel("none")
        self.active_lbl.setWordWrap(True)
        self.active_lbl.setTextFormat(Qt.RichText)
        rv.addWidget(group("Active emergency vehicles", self.active_lbl))

        self.steps_lbl = QLabel()
        self.steps_lbl.setTextFormat(Qt.RichText)
        self.steps_lbl.setWordWrap(True)
        rv.addWidget(group("What runs where: stages and time per frame", self.steps_lbl))

        self.tracks_lbl = QLabel("—")
        self.tracks_lbl.setTextFormat(Qt.RichText)
        rv.addWidget(group("Tracked vehicles", self.tracks_lbl))

        sw = QWidget()
        form = QFormLayout(sw)
        self.opt_model = QComboBox()
        models = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "models").glob("*_openvino_model") if p.is_dir())
        self.opt_model.addItems(models or [Config().detector_model])
        if Config().detector_model in models:
            self.opt_model.setCurrentText(Config().detector_model)
        self.opt_type = QComboBox()
        self.opt_type.addItems(["auto", "clip", "dinov2", "none"])
        self.opt_det = QComboBox()
        self.opt_det.addItems(["GPU", "NPU", "CPU"])
        self.opt_app = QComboBox()
        self.opt_app.addItems(["GPU", "NPU", "CPU"])
        self.opt_n = QComboBox()
        self.opt_n.addItems(["1", "2", "3"])
        self.opt_rt = QCheckBox("real-time playback speed")
        self.opt_rt.setChecked(True)
        self.opt_dbg = QCheckBox("labels above vehicles")
        self.opt_dbg.setChecked(True)
        self.opt_method = QComboBox()
        self.opt_method.addItems(list(METHODS))
        self.opt_method.setToolTip("K: rule-based evd pipeline; A: CNN embedding + temporal network; "
                                   "B: photometric cascade + logistic regression")
        form.addRow("Method", self.opt_method)
        form.addRow("Detector", self.opt_model)
        form.addRow("YOLO device", self.opt_det)
        form.addRow("YOLO every N frames", self.opt_n)
        form.addRow("Vehicle type", self.opt_type)
        form.addRow("Type device", self.opt_app)
        form.addRow(self.opt_rt)
        form.addRow(self.opt_dbg)
        rv.addWidget(group("Settings (apply to the next video)", sw))

        self.json_box = QPlainTextEdit()
        self.json_box.setReadOnly(True)
        self.json_box.setMaximumHeight(150)
        self.json_box.setFont(QFont("monospace", 9))
        rv.addWidget(group("Current frame JSON", self.json_box))
        rv.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(right)
        scroll.setMinimumWidth(400)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(scroll)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1060, 430])
        container = QWidget()
        cl = QVBoxLayout(container)
        cl.setContentsMargins(10, 10, 10, 10)
        cl.addWidget(split)
        self.setCentralWidget(container)

        for seq, fn in ((QKeySequence("Ctrl+O"), self.open_dialog), (QKeySequence(Qt.Key_Space), self.toggle_pause),
                        (QKeySequence("N"), self.step), (QKeySequence(Qt.Key_Escape), self.stop)):
            a = QAction(self)
            a.setShortcut(seq)
            a.triggered.connect(fn)
            self.addAction(a)

        self._steps({}, "?", "?")
        self._buttons()
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self.wave.update)
        self.ui_timer.start(100)

    # ---------- start ----------
    def start(self, path: str) -> None:
        p = Path(path)
        if p.suffix.lower() not in VIDEO_EXT or not p.exists():
            self._log(None, "clear", f"Not a video file: {p.name}")
            return
        if self.busy:
            self.worker.stop_flag = True
            self.worker.paused = False
            self._pending = str(p)
            return
        self._pending = None
        self.session = Session()
        self.events.clear()
        self.worker.stop_flag = self.worker.paused = self.worker.step = False
        opts = {"method": self.opt_method.currentText(), "detector_model": self.opt_model.currentText(), "det_device": self.opt_det.currentText(),
                "app_device": self.opt_app.currentText(), "type_backend": self.opt_type.currentText(),
                "detect_every_n": int(self.opt_n.currentText()), "realtime": self.opt_rt.isChecked(),
                "debug": self.opt_dbg.isChecked()}
        self.current = p
        self.busy = True
        self._buttons()
        self.start_job.emit(str(p), opts)

    def open_dialog(self) -> None:
        start_dir = DATASET / "wideo" if (DATASET / "wideo").exists() else ROOT / "test_videos"
        f, _ = QFileDialog.getOpenFileName(self, "Choose a video", str(start_dir),
                                           "Video (*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;All files (*)")
        if f:
            self.start(f)

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        for u in e.mimeData().urls():
            if u.isLocalFile():
                self.start(u.toLocalFile())
                break

    # ---------- controls ----------
    def toggle_pause(self) -> None:
        if self.busy:
            self.worker.paused = not self.worker.paused

    def step(self) -> None:
        if self.busy:
            self.worker.paused, self.worker.step = True, True

    def stop(self) -> None:
        if self.busy:
            self.worker.stop_flag, self.worker.paused = True, False

    def _buttons(self) -> None:
        for b in (self.btn_pause, self.btn_step, self.btn_stop):
            b.setEnabled(self.busy)
        self.btn_pause.setText("▶  Resume" if self.worker.paused else "⏸  Pause")

    # ---------- slots from the worker ----------
    def on_status(self, status: str, msg: str) -> None:
        colors = {"running": C_GREEN, "paused": C_AMBER, "loading": C_BLUE, "error": C_RED}
        self.status_lbl.setText(status.upper())
        self.status_lbl.setStyleSheet(f"font:700 12px monospace; padding:6px 10px; background:{C_PANEL2}; "
                                      f"border-radius:6px; color:{colors.get(status, C_TEXT)};")
        if status == "running":
            self.type_dev = devices.pick(self.worker.pipeline.cfg.appearance_device)
        if status == "running" and not self.session.events:
            self.session.started(self.current, self.worker.pipeline)
            for ev in self.session.events:
                self._add_event(ev)
        self._buttons()

    def on_frame(self, img: QImage, st: dict) -> None:
        n_before = len(self.session.events)
        self.session.on_state(st)
        for ev in list(self.session.events)[n_before:]:
            self._add_event(ev)
        self.view.set_image(img)
        self._banner(st)
        self.m_fps.setText(f"{st['fps']:.1f}")
        self.m_avg.setText(f"{st['fps_avg']:.1f}")
        self.m_ttal.setText(f"{st['first_alert_s']:.2f} s" if st["first_alert_s"] is not None else "—")
        self.m_pct.setText(f"{100 * self.session.alert_frames / max(1, self.session.frames):.0f}%")
        tot = st["total_frames"] or 0
        self.progress.setMaximum(max(1, tot))
        self.progress.setValue(st["frame_index"] + 1)
        self.pos_lbl.setText(f"frame {st['frame_index'] + 1}/{tot} · {st['t_s']:.2f} s")
        w = st["wave"]
        self.wave_title.setText(f"Flashing signal: vehicle #{w['track']} ({w['color']})" if w["track"] is not None
                                else "Flashing signal: no candidate with blue/red light")
        # active vehicles
        if st["active"]:
            rows = []
            for v in st["active"]:
                rows.append(f"<div style='background:#5a1414;border-left:4px solid {C_RED};padding:6px;margin:2px 0'>"
                            f"<b style='font-size:15px'>{NAMES.get(v.get('type'), v.get('source', 'VEHICLE').upper())}</b>"
                            f" &nbsp; confidence <b>{v['confidence']:.2f}</b><br>"
                            f"<span style='color:#ffb3b3;font-family:monospace'>box {v['box_2d']}"
                            f"{'<br>light bar ' + str(v['lightbar_box_2d']) if v.get('lightbar_box_2d') else ''}</span></div>")
            self.active_lbl.setText("".join(rows))
        else:
            self.active_lbl.setText(f"<span style='color:{C_MUTED}'>none</span>")
        info = self.worker.pipeline.info if self.worker.pipeline else ""
        dev = info.split()[0].split(":")[1] if "YOLO:" in info else "?"
        typ = info.split("type:")[1] if "type:" in info else "?"
        self._steps(st["timings_ms"], dev, typ)
        # tracked vehicles
        trs = sorted(st["tracks"], key=lambda t: (t["active"], t["score"]), reverse=True)[:10]
        rows = "".join(
            f"<tr style='color:{C_RED if t['active'] else C_TEXT}'><td>#{t['id']}</td>"
            f"<td>{NAMES.get(t['type'], t['type'] or '?')} {t['type_conf']:.2f}</td>"
            f"<td><span style='color:{LIGHT_COLOR.get(t['color'], C_MUTED)}'>●</span> {t['color'] or '—'}</td>"
            f"<td>{t['transitions']}{' ⇄' if t['alternating'] else ''}</td><td>{t['score']:.2f}</td></tr>" for t in trs)
        self.tracks_lbl.setText(f"<table width='100%' style='font-family:monospace;font-size:12px'>"
                                f"<tr style='color:{C_MUTED}'><td>ID</td><td>type</td><td>light</td><td>on/off</td>"
                                f"<td>score</td></tr>{rows}</table>")
        import json
        self.json_box.setPlainText(json.dumps(st["record"], indent=1))

    def on_finished(self, stats: dict) -> None:
        self.session.finished(stats)
        self._add_event(self.session.events[-1])
        self._log(None, "info", f"Saved: output/app/{self.current.stem}_annotated.mp4 and {self.current.stem}.json")
        self.busy = False
        self.on_status("stopped" if stats.get("interrupted") else "done", "")
        self._buttons()
        if getattr(self, "_pending", None):
            self.start(self._pending)

    def on_failed(self, msg: str) -> None:
        self.busy = False
        self._log(None, "clear", f"ERROR: {msg}")
        self.on_status("error", msg)

    # ---------- helpers ----------
    def _log(self, t, level, text) -> None:
        self.session.event(t, level, text)
        self._add_event(self.session.events[-1])

    def _add_event(self, ev: dict) -> None:
        ts = "   —   " if ev["t"] is None else f"{ev['t']:6.2f} s"
        it = QListWidgetItem(f"{ts}   {ev['text']}")
        col = {"alert": ("#5a1414", "#ffd0d0"), "clear": ("#10351f", "#a6f0c2"), "fps": (C_PANEL2, "#9cc2ff"),
               "done": ("#3a3207", C_YELLOW), "info": (C_PANEL2, C_TEXT)}[ev["level"]]
        it.setBackground(QColor(col[0]))
        it.setForeground(QColor(col[1]))
        if ev["level"] == "alert":
            f = it.font()
            f.setBold(True)
            it.setFont(f)
        self.events.insertItem(0, it)

    def _banner(self, st) -> None:
        if st is None:
            text, bg, fg = "Drop a video into the window", C_PANEL2, C_MUTED
        elif st["emergency_active"]:
            text, bg, fg = f"🚨  EMERGENCY VEHICLE  ({len(st['active'])})", C_RED, "white"
        else:
            text, bg, fg = "no active emergency vehicle", "#10351f", C_GREEN
        self.banner.setText(text)
        self.banner.setStyleSheet(f"background:{bg}; color:{fg}; font-weight:800; font-size:16px; border-radius:8px;")

    def _steps(self, tm: dict, dev: str, typ: str) -> None:
        where = {"decode": "CPU", "detect": dev, "flash": "CPU",
                 "type": "off" if typ == "none" else f"{getattr(self, 'type_dev', '?')} · {typ}",
                 "decision": "CPU", "draw": "CPU"}
        mx = max([tm.get(k, 0) for k, *_ in STEPS] + [1])
        rows = []
        for i, (k, name, desc) in enumerate(STEPS, 1):
            ms = "" if k == "decode" else f" · {tm.get(k, 0):.1f} ms"
            bar = int(160 * tm.get(k, 0) / mx)
            rows.append(f"<tr><td style='color:{C_MUTED}'>{i}</td><td><b>{name}</b><br>"
                        f"<span style='color:{C_MUTED};font-size:11px'>{desc}</span><br>"
                        f"<span style='background:{C_BLUE}'>{'&nbsp;' * max(0, bar // 4)}</span></td>"
                        f"<td align='right' style='font-family:monospace;color:{C_MUTED}'>{where[k]}{ms}</td></tr>")
        total = tm.get("total")
        foot = f"<p style='color:{C_MUTED}'>whole frame: <b>{total:.0f} ms</b></p>" if total else ""
        self.steps_lbl.setText(f"<table width='100%' cellspacing='4'>{''.join(rows)}</table>{foot}")

    def closeEvent(self, e):  # noqa: N802
        self.worker.stop_flag = True
        self.worker.paused = False
        self.thread.quit()
        self.thread.wait(3000)
        super().closeEvent(e)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Emergency Vehicle Detection")
    app.setStyleSheet(STYLE)
    w = MainWindow()
    w.show()
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if args:
        QTimer.singleShot(300, lambda: w.start(args[0]))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
