"""GUI-independent session state: event log + flashing-signal history."""
from __future__ import annotations

from collections import deque
from pathlib import Path

from . import devices

NAMES = {"police": "POLICE", "fire_truck": "FIRE TRUCK", "ambulance": "AMBULANCE"}


class Session:
    def __init__(self, history_len: int = 300):
        self.events: deque = deque(maxlen=500)     # {"t": seconds | None, "level": info/alert/clear/fps/done, "text"}
        self.history: deque = deque(maxlen=history_len)
        self._prev_active: dict = {}
        self._last_fps_ev = 0.0
        self._had_alert = False
        self.alert_frames = 0
        self.frames = 0

    def event(self, t, level: str, text: str) -> None:
        self.events.append({"t": t, "level": level, "text": text})

    def started(self, path: Path, pipe) -> None:
        cfg = pipe.cfg
        det_dev = pipe.info.split()[0].split(":")[1]
        self.event(None, "info", f"Video: {Path(path).name}")
        self.event(None, "info", f"Detection: {Path(cfg.detector_model).name} on {det_dev}, every "
                                 f"{cfg.detect_every_n} frame(s); tracking: ByteTrack on CPU")
        typ = pipe.classifier.backend
        self.event(None, "info", "Flashing: HSV analysis on CPU; vehicle type: "
                   + ("off" if typ == "none" else f"{typ} on {devices.pick(cfg.appearance_device)}")
                   + "; decoding: FFmpeg (OpenCV) on a background thread")

    def on_state(self, st: dict) -> None:
        t = st["t_s"]
        self.frames += 1
        self.alert_frames += bool(st["emergency_active"])
        self.history.append({"t": t, "level": st["wave"]["level"], "score": st["wave"]["score"],
                             "alert": st["emergency_active"]})
        if st["frame_index"] == 0:
            w, h = st["size"]
            self.event(t, "info", f"Stream {w}x{h} @ {st['src_fps']} FPS, {st['total_frames']} frames")
        trk = {x["id"]: x for x in st["tracks"]}
        cur = {x["id"]: x for x in st["tracks"] if x["active"]}
        for tid, x in cur.items():
            if tid not in self._prev_active:
                first, self._had_alert = not self._had_alert, True
                typ = f", type confidence {x['type_conf']:.2f}" if x["type"] else ""
                self.event(t, "alert", f"{'FIRST ALERT' if first else 'ALERT'}: "
                                       f"{NAMES.get(x['type'], 'emergency vehicle')} #{tid}, {x['color'] or '?'} light"
                                       f"{', alternating' if x['alternating'] else ''}{typ}")
        for tid in self._prev_active:
            if tid not in cur:
                why = "vehicle left the frame" if tid not in trk else "lights stopped flashing"
                self.event(t, "clear", f"Alert #{tid} ended ({why})")
        self._prev_active = cur
        if t - self._last_fps_ev >= 5.0 and st["frame_index"] > 0:
            self._last_fps_ev = t
            self.event(t, "fps", f"FPS {st['fps']:.1f} (avg {st['fps_avg']:.1f}), "
                                 f"YOLO {st['timings_ms']['detect']:.0f} ms/frame")

    def finished(self, stats: dict) -> None:
        self.event(None, "done", f"Done: {stats['frames']} frames, avg {stats['fps']:.1f} FPS, "
                                 f"alert in {100 * stats['alert_frac']:.0f}% of frames"
                   + (f", first after {stats['first_alert_s']:.2f} s" if stats["first_alert_s"] is not None
                      else ", no alert"))
