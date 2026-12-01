"""GUI-independent aggregation of per-frame pipeline states into a results report.

The desktop app shows two independent assessments for every detected
emergency vehicle: its *type* (police / fire / ambulance / other service) and
the *state of its warning lights* (active / inactive / cannot be assessed).
:class:`AnalysisLog` collects the per-frame ``state`` dicts emitted by the
pipeline, keeps light-weight overlay data for the results player and turns
the tracks into events.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

TYPE_NAMES = {
    "ambulance": "Karetka pogotowia",
    "police": "Policja",
    "fire": "Straż pożarna",
    "fire_truck": "Straż pożarna",
    "other_service": "Inne służby",
    "emergency": "Pojazd uprzywilejowany",
}
SHORT_NAMES = {"ambulance": "Karetka", "police": "Policja", "fire": "Straż pożarna", "fire_truck": "Straż pożarna",
               "other_service": "Inne służby", "emergency": "Pojazd służb"}
LIGHT_ACTIVE, LIGHT_INACTIVE, LIGHT_UNKNOWN = "active", "inactive", "unknown"
ALARM_LABELS = {
    "emergency_vehicle_detected": "Pojazd uprzywilejowany",
    "warning_lights_detected": "Światła włączone",
}

EMERGENCY_MIN_PROB = 0.5      # mean P(emergency type) for a track to count as an emergency vehicle
ACTIVE_MIN_FRAMES = 3         # frames with an active decision needed for "lights active"
INACTIVE_MAX_LIGHT = 0.35     # mean P(lights) below which lights are reported as inactive
MIN_ASSESSED_S = 1.0          # seconds of assessment needed before "inactive" can be reported
MIN_EVENT_S = 0.5             # shorter non-active tracks are treated as noise


def canonical_type(t: str | None) -> str | None:
    """Map detector-specific type names to the names used by the GUI."""
    if t is None or t == "civilian":
        return None
    return "fire" if t == "fire_truck" else t


def _iou(a, b) -> float:
    """Intersection over union of two ``[x1, y1, x2, y2]`` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _TrackAgg:
    """Running statistics of one tracked vehicle."""

    first_t: float
    last_t: float
    votes: Counter = field(default_factory=Counter)
    ep_sum: float = 0.0
    lp_sum: float = 0.0
    n_assessed: int = 0
    n_active: int = 0
    lp_active_sum: float = 0.0
    independent: bool = False
    n_emergency: int = 0


class AnalysisLog:
    """Collects pipeline states of one video and produces events and a summary."""

    def __init__(self, path: str | Path, method: str = "") -> None:
        """Create an empty log for ``path``."""
        self.path = Path(path)
        self.method = method
        self.added = datetime.now()
        self.fps = 30.0
        self.total_frames = 0
        self.size = (0, 0)
        self.frames: list[list[dict]] = []   # overlay objects per frame index
        self.tracks: dict[int, _TrackAgg] = {}
        self.outputs: dict = {}
        self.alarms: dict[str, list[dict[str, float]]] = {}
        self.alarm_frames: dict[str, bytearray] = {}
        self._active_alarms: set[str] = set()
        self._combined_active = False

    @property
    def duration_s(self) -> float:
        """Length of the video in seconds (from the frame count reported by the decoder)."""
        n = max(self.total_frames, len(self.frames))
        return n / self.fps if self.fps else 0.0

    def add(self, st: dict) -> None:
        """Consume one per-frame ``state`` dict of the pipeline."""
        self.fps = float(st.get("src_fps") or self.fps)
        self.total_frames = int(st.get("total_frames") or self.total_frames)
        self.size = tuple(st.get("size") or self.size)
        t = float(st["t_s"])
        idx = int(st["frame_index"])
        self._combined_active |= bool(st.get("emergency_active"))
        for key in ALARM_LABELS:
            active = st.get(key)
            if active is None:
                continue
            intervals = self.alarms.setdefault(key, [])
            frames = self.alarm_frames.setdefault(key, bytearray())
            if idx >= len(frames):
                frames.extend(bytes(idx + 1 - len(frames)))
            frames[idx] = active
            if active:
                end = round(t + 1 / self.fps, 3)
                if key in self._active_alarms:
                    intervals[-1]["end_s"] = end
                else:
                    intervals.append({"start_s": t, "end_s": end})
                    self._active_alarms.add(key)
            else:
                self._active_alarms.discard(key)
        objs: list[dict] = []
        for tr in st["tracks"]:
            ep = float(tr.get("emergency_prob", 0.0))
            lp = float(tr.get("light_prob", 0.0))
            vt = canonical_type(tr.get("emergency_type") or tr.get("type"))
            assessed = bool(tr.get("assessed")) and vt is not None
            if not (assessed or tr["active"]):
                continue
            agg = self.tracks.setdefault(tr["id"], _TrackAgg(t, t))
            agg.last_t = t
            if assessed:
                agg.n_assessed += 1
                agg.ep_sum += ep
                agg.lp_sum += lp
                agg.votes[vt] += max(ep, 1e-3)
            emergency_alarm = tr.get("emergency_vehicle_detected")
            lights_alarm = tr.get("warning_lights_detected")
            vehicle = emergency_alarm if emergency_alarm is not None else tr["active"] or ep >= EMERGENCY_MIN_PROB
            lights = lights_alarm if lights_alarm is not None else tr["active"]
            if emergency_alarm is not None:
                agg.independent = True
                agg.n_emergency += emergency_alarm
            if lights:
                agg.n_active += 1
                agg.lp_active_sum += lp
            if vehicle or lights:
                objs.append({"id": tr["id"], "box": list(tr["box"]), "type": vt if vehicle else None, "ep": ep, "lp": lp,
                             "emergency": bool(vehicle), "active": bool(lights), "bar": None})
        for rec in st.get("active", []):
            bar = rec.get("lightbar_box_2d")
            best = max(objs, key=lambda o: _iou(o["box"], rec["box_2d"]), default=None)
            if best is not None and _iou(best["box"], rec["box_2d"]) > 0.3:
                best["bar"] = bar
                if not self.alarms:
                    best["active"] = True
                    best["conf"] = float(rec.get("confidence", best["lp"]))
            elif not self.alarms:
                objs.append({"id": None, "box": list(rec["box_2d"]), "type": None, "ep": 1.0,
                             "lp": float(rec.get("confidence", 1.0)), "active": True, "bar": bar,
                             "conf": float(rec.get("confidence", 1.0))})
        while len(self.frames) <= idx:
            self.frames.append([])
        self.frames[idx] = objs

    def alarms_at(self, index: int) -> dict[str, bool]:
        """Get independent alarm states for a playback frame."""
        return {key: bool(flags[index]) for key, flags in self.alarm_frames.items() if 0 <= index < len(flags)}

    def events(self) -> list[dict]:
        """One event per emergency vehicle, ordered by first appearance."""
        out = []
        min_assessed = max(1, int(round(self.fps * MIN_ASSESSED_S)))
        for tid, a in self.tracks.items():
            mean_ep = a.ep_sum / a.n_assessed if a.n_assessed else 0.0
            if a.independent:
                is_emergency = a.n_emergency >= ACTIVE_MIN_FRAMES
            else:
                is_emergency = a.n_active >= ACTIVE_MIN_FRAMES or (a.n_assessed and mean_ep >= EMERGENCY_MIN_PROB)
            if not is_emergency:
                continue
            if not a.independent and a.n_active < ACTIVE_MIN_FRAMES and a.last_t - a.first_t < MIN_EVENT_S:
                continue
            vtype = a.votes.most_common(1)[0][0] if a.votes else "emergency"
            mean_lp = a.lp_sum / a.n_assessed if a.n_assessed else 0.0
            if a.n_active >= ACTIVE_MIN_FRAMES:
                light, light_conf = LIGHT_ACTIVE, a.lp_active_sum / a.n_active
            elif a.n_assessed >= min_assessed and mean_lp <= INACTIVE_MAX_LIGHT:
                light, light_conf = LIGHT_INACTIVE, 1.0 - mean_lp
            else:
                light, light_conf = LIGHT_UNKNOWN, None
            out.append({
                "track_id": tid, "type": vtype, "type_name": TYPE_NAMES.get(vtype, vtype),
                "type_conf": round(mean_ep if a.n_assessed else 1.0, 3),
                "start_s": round(a.first_t, 2), "end_s": round(a.last_t, 2),
                "light": light, "light_conf": None if light_conf is None else round(min(1.0, light_conf), 3),
            })
        return sorted(out, key=lambda e: e["start_s"])

    def summary(self, events: list[dict] | None = None) -> dict:
        """Counts shown on the results page."""
        ev = self.events() if events is None else events
        c = Counter(e["light"] for e in ev)
        return {"vehicles": len(ev), LIGHT_ACTIVE: c[LIGHT_ACTIVE], LIGHT_INACTIVE: c[LIGHT_INACTIVE],
                LIGHT_UNKNOWN: c[LIGHT_UNKNOWN]}

    def to_report(self) -> dict:
        """JSON-serialisable report of the whole analysis."""
        ev = self.events()
        alarms = {key: {"first_s": spans[0]["start_s"] if spans else None, "intervals": spans}
                  for key, spans in self.alarms.items()}
        return {
            "video": str(self.path), "method": self.method, "analysed_at": self.added.isoformat(timespec="seconds"),
            "fps": round(self.fps, 3), "frames": max(self.total_frames, len(self.frames)),
            "size": list(self.size),
            "emergency_active": self._combined_active if alarms else any(e["light"] == LIGHT_ACTIVE for e in ev),
            "alarms": alarms, "summary": self.summary(ev), "events": ev, "outputs": self.outputs,
        }
