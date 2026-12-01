"""Fusion + hysteresis -> emergency_active.

A vehicle is active only when ALL conditions hold:
- type in {police, fire_truck, ambulance} with confidence >= type_min_conf
  (no classifier -> strict: alternating or blue+red flashing required)
- blue/red flashing (amber never on its own) with quality >= min_flash_score
- confirmed for >= min_frames_on frames
- a confident "civilian" blocks the alert
- small vehicle (< small_box_px, if enabled): type ignored, strong flashing required
Fast path (TTAL, if enabled): one on/off transition + confident type -> immediately.
The alert is held for hold_s after the conditions were last met.
"""
from dataclasses import dataclass

from .config import Config

EMERGENCY = {"police", "fire_truck", "ambulance"}


@dataclass
class ActiveVehicle:
    track_id: int
    box: tuple
    confidence: float
    vtype: str | None
    lightbar_box: tuple | None
    source: str = "model"


class DecisionEngine:
    def __init__(self, cfg: Config, fps: float, has_classifier: bool):
        self.cfg = cfg
        self.hold_frames = int(round(cfg.hold_s * fps))
        self.has_classifier = has_classifier
        self.on_count: dict[int, int] = {}
        self.last_ok: dict[int, int] = {}
        self.active_type: dict[int, str | None] = {}

    def _conditions(self, tr, vtype, tconf, fl) -> tuple[bool, float]:
        c = self.cfg
        if fl.color not in ("blue", "red", "blue+red"):
            return False, 0.0
        if fl.score < c.min_flash_score:
            return False, 0.0
        small = (tr.box[3] - tr.box[1]) < c.small_box_px
        if self.has_classifier and small:
            # small far-away crop: the type is unreliable, so it does not block, but flashing must be strong
            if not fl.flashing:
                return False, 0.0
            if not (fl.alternating or fl.color == "blue+red" or fl.score >= c.small_box_flash_score):
                return False, 0.0
            conf = 0.7 * fl.score + 0.3 * tr.det_conf
            return True, min(1.0, conf)
        if self.has_classifier:
            if vtype == "civilian" and tconf >= c.civilian_veto_conf:
                return False, 0.0
            type_ok = vtype in EMERGENCY and tconf >= c.type_min_conf
            if not type_ok:
                return False, 0.0
            if fl.flashing:
                pass
            elif fl.early and tconf >= c.early_type_conf:
                pass
            else:
                return False, 0.0
            conf = 0.45 * fl.score + 0.35 * tconf + 0.20 * tr.det_conf
        else:
            if not fl.flashing:
                return False, 0.0
            if c.strict_without_type and not (fl.alternating or fl.color == "blue+red"):
                return False, 0.0
            conf = 0.7 * fl.score + 0.3 * tr.det_conf
        return True, min(1.0, conf)

    def update(self, frame_id: int, tracks, types: dict, flashes: dict) -> list[ActiveVehicle]:
        out = []
        alive = set()
        for tr in tracks:
            tid = tr.track_id
            alive.add(tid)
            vtype, tconf = types.get(tid, (None, 0.0))
            fl = flashes.get(tid)
            ok, conf = self._conditions(tr, vtype, tconf, fl) if fl else (False, 0.0)

            if ok:
                self.on_count[tid] = self.on_count.get(tid, 0) + 1
            else:
                self.on_count[tid] = 0

            confirmed = self.on_count[tid] >= self.cfg.min_frames_on or (ok and fl.early is False and fl.score > 0.8)
            if ok and confirmed:
                self.last_ok[tid] = frame_id
                self.active_type[tid] = vtype

            last = self.last_ok.get(tid)
            if last is not None and frame_id - last <= self.hold_frames:
                if not ok:  # during the "off" phase keep the alert with reduced confidence
                    conf = 0.6 * max(conf, 0.5)
                lb = fl.lightbar_box if fl else None
                t = vtype if vtype in EMERGENCY else self.active_type.get(tid)
                out.append(ActiveVehicle(tid, tr.box, round(max(conf, 0.3), 3), t, lb))

        for tid in list(self.on_count):
            if tid not in alive:
                self.on_count.pop(tid, None)
                self.last_ok.pop(tid, None)
                self.active_type.pop(tid, None)
        return out
