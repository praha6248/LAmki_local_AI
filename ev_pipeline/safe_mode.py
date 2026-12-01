"""Uncertainty-aware safe mode between the detector and a traffic-signal controller (item c3).

The detector raises a hysteresis alarm per track. Acting on every alarm
silently is unsafe when the detector itself is unsure (two ensemble members
disagree, the light head is undecided, the track is short or fragmented, or the
scene is dark / rainy). This module turns the detector output plus an
uncertainty estimate into one of four controller requests:

``NONE``      keep the normal signal plan;
``PREEMPT``   confident alarm: give the emergency approach green (after the
              usual yellow / all-red clearance of the controller);
``CAUTION``   uncertain alarm: do **not** give priority green yet; extend the
              all-red clearance of the current phase change by
              ``all_red_extension_s`` (conflicting traffic is held, nobody is
              sent into the junction) and ask for a confirmation from a second
              source (second camera, V2X / siren detector, operator);
``CONFIRM``   no alarm, but a high-uncertainty near-miss (score close to the
              threshold): no signal change, only a confirmation request so a
              second source can still trigger priority.

Rules, evaluated every decision step per track:

1. sensor fault (no frames for ``stale_s``) -> controller keeps its fixed-time
   plan, ``fault`` is reported; the detector never issues ``PREEMPT``;
2. alarm and uncertainty below ``u_high`` and the scene not degraded
   -> ``PREEMPT``;
3. alarm and (uncertainty >= ``u_high`` or degraded scene) -> ``CAUTION``;
   a confirmation within ``confirm_timeout_s`` upgrades it to ``PREEMPT``;
   without it the request lapses after the timeout (no priority, the event is
   logged for review). With ``preempt_on_timeout`` the alarm is honoured after
   the timeout if it is still active (for sites where a missed emergency vehicle
   is judged worse than a needless preemption);
4. no alarm, ``score >= confirm_floor * threshold`` and uncertainty
   >= ``u_high`` -> ``CONFIRM``;
5. otherwise ``NONE``.

The uncertainty estimate (:class:`UncertaintyEstimator`) is a logistic error
predictor over five signals; its weights come from
``training/eval_c3_uncertainty.py`` (``combined_lr_model`` in the report,
fitted on the real valid split). ``u_high`` defaults to 0.8, the 80th
percentile of that estimator over the valid *alarm* windows: about 20 % of the
alarms go to ``CAUTION``. On real data the ensemble disagreement itself does
not flag false alarms (they look more certain than true alarms); the useful
part of the estimator is the distance of the score to the threshold. Missed
emergency vehicles are confident misses, so the safe mode limits needless
preemptions but does not recover misses (``reports/overnight_20261202_analysis.md``).

The module is independent of the runtime and of ``EdgeConfig``; nothing in the
default pipeline calls it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

SIGNAL_NAMES: tuple[str, ...] = ("ens_std", "ent_light", "margin", "track_gap", "env")


class Request(str, Enum):
    """Controller request issued by the safe mode."""

    NONE = "none"
    PREEMPT = "preempt"
    CAUTION = "caution"
    CONFIRM = "confirm"


def binary_entropy(p: float) -> float:
    """Binary entropy in bits."""
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return float((-p * math.log(p) - (1.0 - p) * math.log(1.0 - p)) / math.log(2.0))


def environment_score(frame: np.ndarray) -> float:
    """Scene difficulty in ``[0, 1]`` from one BGR frame: darkness and low sharpness.

    Same definition as the evaluation (``training/eval_c3_uncertainty.py``):
    grey frame downscaled to 320 px width, ``dark = (90 - mean) / 60``,
    ``blur = (150 - var(Laplacian)) / 120``, both clipped, maximum of the two.
    """
    import cv2

    g = cv2.cvtColor(cv2.resize(frame, (320, max(1, int(320 * frame.shape[0] / frame.shape[1])))), cv2.COLOR_BGR2GRAY)
    dark = float(np.clip((90.0 - float(g.mean())) / 60.0, 0.0, 1.0))
    blur = float(np.clip((150.0 - float(cv2.Laplacian(g, cv2.CV_32F).var())) / 120.0, 0.0, 1.0))
    return max(dark, blur)


@dataclass
class UncertaintyEstimator:
    """Logistic error predictor ``u = sigmoid(w . signals + b)`` (probability that the decision is wrong)."""

    coef: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    intercept: float = 0.0
    threshold: float = 0.45

    @classmethod
    def from_report(cls, path: Path) -> "UncertaintyEstimator":
        """Load ``combined_lr_model`` from an ``eval_c3_uncertainty`` report."""
        m = json.loads(Path(path).read_text())["combined_lr_model"]
        if tuple(m["features"]) != SIGNAL_NAMES:
            raise ValueError(f"unexpected features {m['features']}")
        return cls(tuple(float(c) for c in m["coef"]), float(m["intercept"]), float(m["threshold"]))

    def signals(self, member_scores: list[float] | np.ndarray, member_light: list[float] | np.ndarray,
                valid_slots: float, env: float) -> np.ndarray:
        """Raw signals of one track step: member decision scores and P(light), filled share of the window, scene difficulty."""
        s = np.asarray(member_scores, np.float64)
        mean = float(s.mean())
        return np.array([
            float(s.std()),
            binary_entropy(float(np.mean(member_light))),
            -abs(mean - self.threshold),
            1.0 - float(valid_slots),
            float(env),
        ])

    def __call__(self, signals: np.ndarray) -> float:
        """Uncertainty in ``[0, 1]``."""
        z = float(np.dot(self.coef, signals) + self.intercept)
        return 1.0 / (1.0 + math.exp(-z))


@dataclass
class SafeModeConfig:
    """Parameters of the safe-mode policy."""

    u_high: float = 0.8
    degraded_env: float = 0.7
    confirm_timeout_s: float = 4.0
    all_red_extension_s: float = 2.0
    confirm_floor: float = 0.6
    stale_s: float = 1.0
    preempt_on_timeout: bool = False


@dataclass
class _TrackState:
    caution_since: float | None = None
    request: Request = Request.NONE


@dataclass
class SafeModePolicy:
    """Per-track safe-mode state machine (see the module docstring for the rules)."""

    config: SafeModeConfig = field(default_factory=SafeModeConfig)
    _tracks: dict[int, _TrackState] = field(default_factory=dict)
    _last_frame_t: float | None = None
    log: list[dict] = field(default_factory=list)

    def frame(self, t: float) -> None:
        """Register a received camera frame at time ``t`` (sensor health)."""
        self._last_frame_t = t

    def fault(self, t: float) -> bool:
        """True when no frame arrived for ``stale_s`` seconds."""
        return self._last_frame_t is None or (t - self._last_frame_t) > self.config.stale_s

    def step(self, t: float, track_id: int, alarm: bool, score: float, threshold: float,
             uncertainty: float, env: float, confirmed: bool = False) -> Request:
        """Return the controller request of one track at time ``t``.

        ``confirmed`` is True when a second source (camera, V2X, siren
        detector, operator) confirms an emergency vehicle on this approach.
        """
        cfg = self.config
        st = self._tracks.setdefault(track_id, _TrackState())
        if self.fault(t):
            req = Request.NONE
            st.caution_since = None
        elif alarm:
            uncertain = uncertainty >= cfg.u_high or env >= cfg.degraded_env
            if not uncertain or confirmed:
                req = Request.PREEMPT
                st.caution_since = None
            else:
                if st.caution_since is None:
                    st.caution_since = t
                if t - st.caution_since <= cfg.confirm_timeout_s:
                    req = Request.CAUTION
                else:
                    req = Request.PREEMPT if cfg.preempt_on_timeout else Request.NONE
        else:
            st.caution_since = None
            near = score >= cfg.confirm_floor * threshold
            req = Request.CONFIRM if (near and uncertainty >= cfg.u_high and not confirmed) else (
                Request.PREEMPT if confirmed and near else Request.NONE)
        if req != st.request:
            self.log.append({"t": round(t, 3), "track": track_id, "from": st.request.value, "to": req.value,
                             "score": round(float(score), 3), "u": round(float(uncertainty), 3), "env": round(float(env), 3)})
            st.request = req
        return req

    def junction_request(self, requests: list[Request]) -> Request:
        """Aggregate the requests of all tracks of one approach (most decisive first)."""
        for r in (Request.PREEMPT, Request.CAUTION, Request.CONFIRM):
            if r in requests:
                return r
        return Request.NONE

    def drop(self, track_id: int) -> None:
        """Forget a finished track."""
        self._tracks.pop(track_id, None)
