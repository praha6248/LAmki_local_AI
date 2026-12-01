"""Variant B: adaptive photometry + three-window cascade + logistic decision.

Per track and per frame the roof ROI is described by ten photometric features.
The brightness threshold follows a rolling median of the previous frames of
the same track (not the mean of the current frame, which a lit light bar
inflates by itself). Very bright LEDs saturate the sensor, so their colour is
measured in a ring around the blown-out pixels (``ring_*``).

Three windows aggregate the per-frame signal:

* T1 (4 frames)  - rising edge, gives a fast first alarm;
* T2 (12 frames) - variance and colour, confirms;
* T3 (45 frames) - dominant frequency, duty cycle and left/right anti-phase.

A logistic regression turns the cascade features into a flash probability.
An optional appearance prior (DINOv2-S, PCA-32) shifts the probability by at
most ``+-prior_cap``. Asymmetric hysteresis and plausibility gates produce
the final per-track state, and the light bar box is the convex hull of the
flash mask accumulated by a temporal max over the last 12 frames.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

PHOTO_FEATURES: tuple[str, ...] = (
    "blue_frac",
    "red_frac",
    "amber_frac",
    "blown_frac",
    "ring_blue",
    "ring_red",
    "bright_frac",
    "peak_rel",
    "mean_rel",
    "chroma",
)
NUM_PHOTO = len(PHOTO_FEATURES)
T1, T2, T3 = 4, 12, 45  # configs/default.yaml (origin/luck)
ROI_SIZE = (96, 40)  # (width, height) of the normalised roof ROI


@dataclass
class PhotoConfig:
    """Parameters of the photometric extractor."""

    roof_fraction: float = 0.40
    k: float = 1.5
    min_threshold: float = 110.0
    history: int = 20
    min_saturation: int = 60
    blown_level: int = 248


def roof_roi(frame: np.ndarray, box: tuple[int, int, int, int], cfg: PhotoConfig) -> np.ndarray | None:
    """Return the roof band of a vehicle box resized to ``ROI_SIZE``."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    if x2 - x1 < 8 or h < 8:
        return None
    # The light bar can stick out slightly above the detector box.
    top = max(0, int(y1 - 0.08 * h))
    bottom = int(y1 + cfg.roof_fraction * h)
    roi = frame[top:bottom, max(0, x1) : x2]
    if roi.size == 0:
        return None
    return cv2.resize(roi, ROI_SIZE, interpolation=cv2.INTER_AREA)


class TrackPhotometry:
    """Stateful per-track photometric feature extractor."""

    def __init__(self, cfg: PhotoConfig | None = None) -> None:
        """Create empty brightness history."""
        self.cfg = cfg or PhotoConfig()
        self.levels: deque[float] = deque(maxlen=self.cfg.history)

    def __call__(self, roi: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
        """Return ``(features, flash_mask, (left, right))`` for one ROI."""
        cfg = self.cfg
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2].astype(np.float32)
        level = float(np.median(val))
        ref = float(np.median(self.levels)) if self.levels else level
        self.levels.append(level)
        ref = max(ref, 1.0)
        thd = min(max(ref * cfg.k, cfg.min_threshold), 245.0)
        bright = val >= thd
        colored = bright & (sat >= cfg.min_saturation)
        blue = colored & (hue >= 95) & (hue <= 135)
        red = colored & ((hue <= 7) | (hue >= 165))
        amber = colored & (hue >= 8) & (hue <= 24)
        blown = val >= cfg.blown_level
        n = float(val.size)
        feats = np.zeros(NUM_PHOTO, np.float32)
        feats[0], feats[1], feats[2] = blue.sum() / n, red.sum() / n, amber.sum() / n
        feats[3] = blown.sum() / n
        if blown.any():
            ring = cv2.dilate(blown.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~blown
            ring_sat = ring & (sat >= 40)
            rn = max(1.0, float(ring.sum()))
            feats[4] = float((ring_sat & (hue >= 95) & (hue <= 135)).sum()) / rn
            feats[5] = float((ring_sat & ((hue <= 7) | (hue >= 165))).sum()) / rn
        feats[6] = bright.sum() / n
        feats[7] = float(val.max()) / ref
        feats[8] = float(val.mean()) / ref
        if bright.any():
            cr = ycc[..., 1][bright].astype(np.float32) - 128.0
            cb = ycc[..., 2][bright].astype(np.float32) - 128.0
            feats[9] = float(np.mean(np.abs(cr) + np.abs(cb))) / 128.0
        signal = blue | red | amber | (blown & (feats[4] + feats[5] > 0.1))
        half = signal.shape[1] // 2
        lr = (float(signal[:, :half].mean()), float(signal[:, half:].mean()))
        return feats, signal.astype(np.uint8), lr


def _band_power_ratio(x: np.ndarray, fps: float, lo: float = 1.0, hi: float = 6.0) -> tuple[float, float]:
    """Return ``(power ratio in [lo, hi] Hz, dominant frequency)`` of a signal."""
    x = x - x.mean()
    if len(x) < 8 or not np.any(x):
        return 0.0, 0.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / fps)
    total = spec[1:].sum()
    if total <= 0:
        return 0.0, 0.0
    band = (freqs >= lo) & (freqs <= hi)
    dom = float(freqs[1:][np.argmax(spec[1:])])
    return float(spec[band].sum() / total), dom


CASCADE_FEATURES: tuple[str, ...] = (
    "t1_rise",
    "t1_color_max",
    "t2_color_mean",
    "t2_color_std",
    "t2_blown_std",
    "t2_peak_std",
    "t2_ring_mean",
    "t2_chroma_mean",
    "t3_band_ratio",
    "t3_dom_freq",
    "t3_duty",
    "t3_antiphase",
    "t3_color_std",
    "t3_onoff_transitions",
    "t3_blue_red_mean",
)
NUM_CASCADE = len(CASCADE_FEATURES)


def color_signal(f: np.ndarray) -> np.ndarray:
    """Scalar flash intensity per frame from photometric features ``(T, 10)``."""
    return f[:, 0] + f[:, 1] + f[:, 2] + f[:, 3] * (f[:, 4] + f[:, 5])


def cascade_features(feats: np.ndarray, lr: np.ndarray, fps: float) -> np.ndarray:
    """Aggregate the last up-to-45 frames of features into the cascade vector.

    ``feats`` is ``(T, 10)``, ``lr`` is ``(T, 2)`` with left/right signal shares.
    Missing history is handled by computing statistics on what is available.
    """
    out = np.zeros(NUM_CASCADE, np.float32)
    if len(feats) == 0:
        return out
    sig = color_signal(feats)
    s1, s2, s3 = sig[-T1:], sig[-T2:], sig[-T3:]
    f2 = feats[-T2:]
    out[0] = float(s1[-1] - s1.min()) if len(s1) > 1 else 0.0
    out[1] = float(s1.max())
    out[2] = float(s2.mean())
    out[3] = float(s2.std())
    out[4] = float(f2[:, 3].std())
    out[5] = float(f2[:, 7].std())
    out[6] = float((f2[:, 4] + f2[:, 5]).mean())
    out[7] = float(f2[:, 9].mean())
    ratio, dom = _band_power_ratio(s3, fps)
    out[8], out[9] = ratio, dom / 10.0
    if s3.max() > 0:
        mid = 0.5 * (s3.max() + s3.min())
        on = s3 > mid
        out[10] = float(on.mean())
        out[13] = float(np.abs(np.diff(on.astype(np.int8))).sum()) / max(1, len(s3) - 1)
    l3 = lr[-T3:]
    if len(l3) >= 8 and l3[:, 0].std() > 1e-6 and l3[:, 1].std() > 1e-6:
        out[11] = float(-np.corrcoef(l3[:, 0], l3[:, 1])[0, 1])
    out[12] = float(s3.std())
    f3 = feats[-T3:]
    out[14] = float((f3[:, 0] + f3[:, 1]).mean())
    return out


@dataclass
class LogisticModel:
    """Standardised logistic regression ``sigmoid(w . (x - mu) / sd + b)``."""

    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float

    def logit(self, x: np.ndarray) -> np.ndarray:
        """Return the decision logit."""
        return ((x - self.mean) / self.std) @ self.coef + self.intercept

    def proba(self, x: np.ndarray) -> np.ndarray:
        """Return the positive class probability."""
        return 1.0 / (1.0 + np.exp(-self.logit(x)))

    def to_dict(self) -> dict:
        """Serialise to plain lists."""
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "coef": self.coef.tolist(), "intercept": float(self.intercept)}

    @classmethod
    def from_dict(cls, d: dict) -> LogisticModel:
        """Deserialise from :meth:`to_dict` output."""
        return cls(np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32), np.asarray(d["coef"], np.float32), float(d["intercept"]))


@dataclass
class HysteresisConfig:
    """Asymmetric hysteresis and plausibility gates."""

    on_threshold: float = 0.6
    off_threshold: float = 0.35
    attack: int = 2
    release: int = 10
    min_track_age: int = 3
    min_bar_width: float = 0.30
    max_bar_width: float = 0.95
    min_bar_aspect: float = 1.5
    max_bar_aspect: float = 12.0
    prior_cap: float = 0.15
    accumulate: int = 12


@dataclass
class TrackState:
    """Streaming state of one track in variant B."""

    photometry: TrackPhotometry = field(default_factory=TrackPhotometry)
    feats: deque = field(default_factory=lambda: deque(maxlen=T3))
    lr: deque = field(default_factory=lambda: deque(maxlen=T3))
    masks: deque = field(default_factory=lambda: deque(maxlen=12))
    age: int = 0
    above: int = 0
    below: int = 0
    active: bool = False
    prior: float = 0.0
    prob: float = 0.0
    appearance: np.ndarray | None = None
    flash_history: deque = field(default_factory=lambda: deque(maxlen=90))


class CascadeDecider:
    """Per-track streaming decision of variant B."""

    def __init__(
        self,
        light_model: LogisticModel,
        prior_model: LogisticModel | None = None,
        cfg: HysteresisConfig | None = None,
        photo: PhotoConfig | None = None,
        fusion_model: LogisticModel | None = None,
    ) -> None:
        """Store the calibrated models and the configuration.

        With ``fusion_model`` the probability comes from one logistic model on
        the cascade features concatenated with the PCA-32 appearance vector;
        otherwise the light model is used and the appearance prior can shift
        it by at most ``cfg.prior_cap``.
        """
        self.light_model, self.prior_model, self.fusion_model = light_model, prior_model, fusion_model
        self.cfg, self.photo = cfg or HysteresisConfig(), photo or PhotoConfig()
        self.tracks: dict[int, TrackState] = {}

    def set_prior(self, track_id: int, appearance: np.ndarray) -> None:
        """Update the appearance prior of a track from a PCA-32 embedding."""
        st = self.tracks.setdefault(track_id, TrackState(TrackPhotometry(self.photo)))
        st.appearance = appearance.astype(np.float32)
        if self.prior_model is None:
            return
        p = float(self.prior_model.proba(appearance[None])[0])
        st.prior = float(np.clip((p - 0.5) * 2 * self.cfg.prior_cap, -self.cfg.prior_cap, self.cfg.prior_cap))

    def update(self, track_id: int, frame: np.ndarray, box: tuple[int, int, int, int], fps: float) -> tuple[bool, float, tuple[int, int, int, int] | None]:
        """Feed one frame of a track; return ``(active, probability, lightbar_box)``."""
        cfg = self.cfg
        st = self.tracks.setdefault(track_id, TrackState(TrackPhotometry(self.photo)))
        roi = roof_roi(frame, box, self.photo)
        st.age += 1
        if roi is None:
            return st.active, st.prob, None
        feats, mask, lr = st.photometry(roi)
        st.feats.append(feats)
        st.lr.append(lr)
        st.masks.append(mask)
        x = cascade_features(np.asarray(st.feats), np.asarray(st.lr), fps)
        if self.fusion_model is not None:
            app = st.appearance if st.appearance is not None else np.zeros(self.fusion_model.coef.shape[0] - len(x), np.float32)
            p = float(self.fusion_model.proba(np.concatenate([x, app])[None])[0])
        else:
            p = float(self.light_model.proba(x[None])[0]) + st.prior
        st.prob = float(np.clip(p, 0.0, 1.0))
        st.flash_history.append(float(color_signal(feats[None])[0]))
        bar = self._lightbar(st, box)
        gates = st.age >= cfg.min_track_age and bar is not None
        if bar is not None:
            width = (bar[2] - bar[0]) / max(1, box[2] - box[0])
            aspect = (bar[2] - bar[0]) / max(1, bar[3] - bar[1])
            gates = gates and cfg.min_bar_width <= width <= cfg.max_bar_width and cfg.min_bar_aspect <= aspect <= cfg.max_bar_aspect
        if st.prob >= cfg.on_threshold and gates:
            st.above += 1
            st.below = 0
        elif st.prob < cfg.off_threshold or not gates:
            st.below += 1
            st.above = 0
        if not st.active and st.above >= cfg.attack:
            st.active = True
        elif st.active and st.below >= cfg.release:
            st.active = False
        return st.active, st.prob, bar if st.active else None

    def _lightbar(self, st: TrackState, box: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
        """Convex hull of the temporally max-accumulated flash mask, in frame pixels."""
        if not st.masks:
            return None
        stack = np.stack(list(st.masks)).astype(np.uint16)
        count = stack.sum(0)
        # Keep flickering pixels only; steady saturated paint is not a light bar.
        acc = ((count >= 1) & (count <= max(1, int(0.85 * len(st.masks))))).astype(np.uint8)
        if not acc.any():
            acc = (count > 0).astype(np.uint8)
        pts = cv2.findNonZero(acc)
        if pts is None or len(pts) < 2:
            return None
        hull = cv2.convexHull(pts)
        hx, hy, hw, hh = cv2.boundingRect(hull)
        x1, y1, x2, y2 = box
        h = y2 - y1
        top = max(0, int(y1 - 0.08 * h))
        bottom = int(y1 + self.photo.roof_fraction * h)
        sx = (x2 - max(0, x1)) / ROI_SIZE[0]
        sy = (bottom - top) / ROI_SIZE[1]
        return (int(max(0, x1) + hx * sx), int(top + hy * sy), int(max(0, x1) + (hx + hw) * sx), int(top + (hy + hh) * sy))

    def drop(self, alive: set[int]) -> None:
        """Forget tracks that are no longer alive."""
        for tid in list(self.tracks):
            if tid not in alive:
                del self.tracks[tid]
