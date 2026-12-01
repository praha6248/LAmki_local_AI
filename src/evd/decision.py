"""Decision: per-track score -> asymmetric hysteresis -> emergency_active.

score = flashing quality (path B) [+ capped appearance prior (path A) in "prior" mode]
Gates (all must pass, otherwise score = 0):
- colour blue / red / blue+red (amber never on its own)
- same track_id for >= min_track_age frames
- light-bar box exists, its width vs the vehicle width in rel_width, its aspect (w/h) in aspect
- flashing confirmed by the cascade (T2 or T3), or a T1 rising edge when provisional alerts are enabled
Type handling:
- "gate":  emergency type with confidence >= type_min_conf required, a confident civilian vetoes
           (no classifier -> strict: alternating or blue+red flashing required)
- "prior": prior = (p_emergency - p_civilian) * prior_cap is added to the score and can never flip it alone
Hysteresis: on after attack_frames frames with score >= attack_score, off after release_frames frames
with score < release_score.
"""
from __future__ import annotations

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
    def __init__(self, cfg: Config, fps: float, has_classifier: bool, probs_fn=None):
        self.cfg = cfg
        s = fps / 30.0
        self.attack = max(1, round(cfg.attack_frames * s))
        self.release = max(1, round(cfg.release_frames * s))
        self.has_classifier = has_classifier
        self.probs_fn = probs_fn          # tid -> np.ndarray over appearance.CLASSES (prior mode)
        self.age: dict[int, int] = {}
        self.on: dict[int, bool] = {}
        self.above: dict[int, int] = {}
        self.below: dict[int, int] = {}
        self.vtype: dict[int, str | None] = {}
        self.reason: dict[int, str] = {}  # last reason a track was rejected (GUI / debugging)

    def _gates(self, tr, fl) -> str | None:
        c = self.cfg
        if fl is None or fl.color not in ("blue", "red", "blue+red"):
            return "no blue/red flashing"
        if self.age.get(tr.track_id, 0) < c.min_track_age:
            return "track too young"
        if not (fl.flashing or (c.provisional and fl.early)):
            return "flashing not confirmed"
        lb = fl.lightbar_box
        if lb is None:
            return "no light bar"
        bw = max(1.0, tr.box[2] - tr.box[0])
        lw, lh = lb[2] - lb[0], max(1, lb[3] - lb[1])
        if not (c.rel_width[0] <= lw / bw <= c.rel_width[1]):
            return "light-bar width gate"
        if not (c.aspect[0] <= lw / lh <= c.aspect[1]):
            return "light-bar aspect gate"
        return None

    def _score(self, tr, vtype, tconf, fl) -> tuple[float, str | None]:
        c = self.cfg
        why = self._gates(tr, fl)
        if why:
            return 0.0, why
        score = fl.score
        if c.type_mode == "prior":
            p = self.probs_fn(tr.track_id) if (self.has_classifier and self.probs_fn) else None
            if p is not None:  # CLASSES = civilian, police, fire_truck, ambulance
                prior = float(p[1:].sum() - p[0])
                score += max(-c.prior_cap, min(c.prior_cap, prior * c.prior_cap))
            return min(1.0, score), None
        # gate mode
        if self.has_classifier:
            if vtype == "civilian" and tconf >= c.civilian_veto_conf:
                return 0.0, "vetoed: civilian"
            if not (vtype in EMERGENCY and tconf >= c.type_min_conf):
                return 0.0, "type not emergency"
        elif c.strict_without_type and not (fl.alternating or fl.color == "blue+red"):
            return 0.0, "strict mode: needs alternating or blue+red"
        return min(1.0, 0.7 * score + 0.3 * (tconf if self.has_classifier else score)), None

    def update(self, frame_id: int, tracks, types: dict, flashes: dict) -> list[ActiveVehicle]:
        c = self.cfg
        out = []
        alive = set()
        for tr in tracks:
            tid = tr.track_id
            alive.add(tid)
            self.age[tid] = self.age.get(tid, 0) + 1
            vtype, tconf = types.get(tid, (None, 0.0))
            fl = flashes.get(tid)
            score, why = self._score(tr, vtype, tconf, fl)
            self.reason[tid] = why or ""
            if score >= c.attack_score:
                self.above[tid] = self.above.get(tid, 0) + 1
            else:
                self.above[tid] = 0
            if score < c.release_score:
                self.below[tid] = self.below.get(tid, 0) + 1
            else:
                self.below[tid] = 0
            if not self.on.get(tid) and self.above[tid] >= self.attack:
                self.on[tid] = True
            elif self.on.get(tid) and self.below[tid] >= self.release:
                self.on[tid] = False
            if score > 0 and vtype in EMERGENCY:
                self.vtype[tid] = vtype
            if self.on.get(tid):
                conf = max(score, c.release_score)
                t = vtype if vtype in EMERGENCY else self.vtype.get(tid)
                out.append(ActiveVehicle(tid, tr.box, round(min(1.0, conf), 3), t, fl.lightbar_box if fl else None))
        for d in (self.age, self.on, self.above, self.below, self.vtype, self.reason):
            for tid in list(d):
                if tid not in alive:
                    d.pop(tid, None)
        return out
