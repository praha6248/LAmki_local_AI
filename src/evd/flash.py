"""Path B: per-track adaptive photometry + three-window temporal cascade.

Per frame (CPU, every frame):
1. ROI = upper part of the vehicle box (+ margin above for the light bar), resampled to a fixed 64x32 grid.
2. Coloured-light masks (blue / red / amber) from saturated hue; a blown-out core (V high, S low) gets the
   colour of its surrounding ring, because a bright LED saturates the sensor and colour survives only in the glow.
3. A cell counts as lit only if it is also brighter than bright_k x its rolling median over the previous
   baseline_window frames (adaptive threshold: steady livery and steady lamps never become "lit").
Over time (cascade):
- flicker map: cells that switch on AND off inside the T3 window, kept only as coherent blobs (a lamp blinks as
  a whole, compression noise does not);
- T1 (~130 ms): rising edge of the signal -> provisional;
- T2 (~400 ms): >= 2 on/off transitions with enough amplitude -> confirmed;
- T3 (~1.5 s): flashing frequency inside freq_band_hz, duty cycle, periodicity (autocorrelation) and
  anti-phase (blue vs red or left vs right) -> high confidence.
lightbar_box: convex hull of the flicker blobs accumulated over the recent frames.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config

GRID_W, GRID_H = 64, 32
COLORS = ("blue", "red", "amber")


@dataclass
class FlashState:
    flashing: bool = False          # T2 or T3 confirmed
    early: bool = False             # T1 rising edge only (provisional)
    color: str | None = None        # blue / red / blue+red / amber
    score: float = 0.0              # 0..1 flashing quality
    presence: float = 0.0           # max share of blue/red pixels in the ROI
    alternating: bool = False
    transitions: int = 0
    freq_hz: float = 0.0
    periodic: bool = False
    t1: bool = False
    t2: bool = False
    t3: bool = False
    lightbar_box: tuple | None = None
    level: float = 0.0              # current signal 0..1 (live waveform)


def _roi(box, shape, cfg: Config):
    h_img, w_img = shape[:2]
    x1, y1, x2, y2 = box
    h = y2 - y1
    rx1, rx2 = int(max(0, x1)), int(min(w_img, x2))
    ry1 = int(max(0, y1 - cfg.roof_expand_up * h))
    ry2 = int(min(h_img, y1 + cfg.roof_fraction * h))
    return rx1, ry1, rx2, ry2


def _hue_mask(h: np.ndarray, ranges) -> np.ndarray:
    m = np.zeros(h.shape, bool)
    for lo, hi in ranges:
        m |= (h >= lo) & (h <= hi)
    return m


def _transitions(sig: np.ndarray) -> int:
    lo, hi = sig.min(), sig.max()
    if hi - lo <= 1e-6:
        return 0
    on = sig > (lo + hi) / 2
    return int(np.count_nonzero(on[1:] != on[:-1]))


def _anti(a: np.ndarray, b: np.ndarray, min_amp: float = 0.3) -> bool:
    """Negative correlation of two signals that both actually flash."""
    if a.max() - a.min() < min_amp or b.max() - b.min() < min_amp:
        return False
    if a.std() < 1e-6 or b.std() < 1e-6:
        return False
    return float(np.corrcoef(a, b)[0, 1]) < -0.3


def _periodicity(sig: np.ndarray, fps: float, band) -> float:
    """Highest normalised autocorrelation at lags matching the flashing frequency band."""
    x = sig - sig.mean()
    if len(x) < 8 or x.std() < 1e-6:
        return 0.0
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac = ac / (ac[0] + 1e-9)
    lo = max(2, int(fps / band[1]))
    hi = min(len(ac) - 1, int(fps / band[0]))
    return float(ac[lo:hi + 1].max()) if hi > lo else 0.0


class FlashAnalyzer:
    def __init__(self, cfg: Config, fps: float):
        self.cfg = cfg
        self.fps = fps
        s = fps / 30.0
        self.t1 = max(2, round(cfg.t1_window * s))
        self.t2 = max(4, round(cfg.t2_window * s))
        self.t3 = max(self.t2, round(cfg.t3_window * s))
        self.base_n = max(3, round(cfg.baseline_window * s))
        self.grids = defaultdict(lambda: deque(maxlen=self.t3))       # tid -> (3, H, W) lit cells
        self.vbuf = defaultdict(lambda: deque(maxlen=self.base_n))    # tid -> (H, W) mean V per cell
        self.raw = defaultdict(lambda: deque(maxlen=self.t3))         # tid -> max(blue, red) share in the ROI
        self.roi = {}
        self.smooth = {}
        self.lb_hist = defaultdict(lambda: deque(maxlen=9))
        self.state: dict[int, FlashState] = {}
        k = 2 * max(1, cfg.ring_px) + 1
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    # ---------- per frame ----------
    def _masks(self, hsv: np.ndarray):
        c = self.cfg
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        colored = (s >= c.sat_min) & (v >= c.val_min)
        masks = [colored & _hue_mask(h, r) for r in (c.blue_h, c.red_h, c.amber_h)]
        blown = (v >= c.blown_v) & (s <= c.blown_s)
        if blown.any():
            blown_u8 = blown.astype(np.uint8)
            ring = cv2.dilate(blown_u8, self._kernel).astype(bool) & ~blown
            for i, m in enumerate(masks):
                ring_c = (ring & m).astype(np.uint8)
                if ring_c.any():  # blown pixels touching a ring of this colour take that colour
                    masks[i] = m | (blown & cv2.dilate(ring_c, self._kernel).astype(bool))
        return masks, v

    def update(self, frame: np.ndarray, track) -> FlashState:
        tid = track.track_id
        prev = self.smooth.get(tid)
        a = self.cfg.box_smooth
        box = track.box if prev is None else tuple((1 - a) * p + a * b for p, b in zip(prev, track.box))
        self.smooth[tid] = box
        x1, y1, x2, y2 = _roi(box, frame.shape, self.cfg)
        if x2 - x1 < 8 or y2 - y1 < 4:
            return self.state.get(tid, FlashState())
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        masks, v = self._masks(hsv)
        size = (GRID_W, GRID_H)
        cells = np.stack([cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.25 for m in masks])
        vcell = cv2.resize(v.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        if len(self.vbuf[tid]) >= 3:  # adaptive threshold vs the rolling median of PREVIOUS frames
            base = np.median(np.stack(self.vbuf[tid]), axis=0)
            cells &= (vcell >= self.cfg.bright_k * base)[None]
        self.vbuf[tid].append(vcell)
        self.grids[tid].append(cells)
        self.raw[tid].append(max(masks[0].mean(), masks[1].mean()))
        self.roi[tid] = (x1, y1, x2, y2)
        st = self._analyze(tid)
        self.state[tid] = st
        return st

    # ---------- over time ----------
    def _color(self, M: np.ndarray):
        """M: (T, H, W) bool -> (flicker_map, signal | None, area)."""
        frac = M.mean(0)
        tog = np.count_nonzero(M[1:] != M[:-1], axis=0)
        loose = ((tog >= 1) & (frac > 0.0) & (frac < 1.0)).astype(np.uint8)
        flick = np.zeros_like(loose, bool)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(loose, connectivity=8)
        for k in range(1, n):
            x, y, w, h, a = stats[k]
            if a < self.cfg.min_blob_cells:
                continue
            if (x == 0 or x + w == GRID_W or y + h == GRID_H) and min(w, h) <= 2:
                continue  # thin strip along the ROI border = box jitter
            comp = lab == k
            sc = M[:, comp].mean(1)
            coherence = float(np.maximum(sc, 1 - sc).mean())
            if sc.max() - sc.min() >= self.cfg.rel_amp_min and coherence >= self.cfg.min_coherence:
                flick |= comp
        area = float(flick.mean())
        if area < self.cfg.presence_min:
            return flick, None, area
        return flick, M[:, flick].mean(1), area

    def _cascade(self, s: np.ndarray) -> dict:
        c = self.cfg
        s2 = s[-self.t2:]
        amp2 = float(s2.max() - s2.min())
        tr2 = _transitions(s2)
        tr3 = _transitions(s)
        dur = len(s) / self.fps
        freq = tr3 / 2.0 / dur if dur > 0 else 0.0
        # sustained toggling faster than any beacon = box jitter / compression noise, not a lamp
        too_fast = len(s) >= self.t2 and freq > c.freq_band_hz[1]
        max_tr2 = int(2 * c.freq_band_hz[1] * len(s2) / self.fps)
        t2 = 2 <= tr2 <= max_tr2 and amp2 >= c.rel_amp_min and not too_fast
        mid = (s.min() + s.max()) / 2
        duty = float((s > mid).mean())
        per = _periodicity(s, self.fps, c.freq_band_hz)
        periodic = per >= c.min_periodicity
        t3 = (len(s) >= self.t2 and tr3 >= 3 and c.freq_band_hz[0] <= freq <= c.freq_band_hz[1]
              and c.duty_range[0] <= duty <= c.duty_range[1] and periodic)
        s1 = s[-self.t1:]
        prev = float(s1[:-1].mean()) if len(s1) > 1 else 0.0
        t1 = len(s1) > 1 and s1[-1] >= c.rel_amp_min and s1[-1] >= c.t1_edge_min * (prev + 0.05)
        return {"t1": t1, "t2": t2, "t3": t3, "tr": max(tr2, tr3), "amp": float(s.max() - s.min()),
                "freq": freq, "periodic": periodic}

    def _analyze(self, tid: int) -> FlashState:
        G = np.stack(self.grids[tid])  # (T, 3, H, W)
        presence = float(max(self.raw[tid]))
        if len(G) < 3:
            return FlashState(presence=presence)
        res = {n: self._color(G[:, i]) for i, n in enumerate(COLORS)}
        casc = {n: self._cascade(r[1]) for n, r in res.items() if r[1] is not None}
        ok = {n: n in casc and casc[n]["amp"] >= self.cfg.rel_amp_min for n in COLORS}

        cand = [n for n in ("blue", "red") if ok[n]]
        if not cand:
            return FlashState(color="amber" if ok["amber"] else None, presence=presence)
        br_area = max(res[n][2] for n in cand)
        if ok["amber"] and res["amber"][2] > 1.5 * br_area:  # amber dominates -> hazard lights / tow truck
            return FlashState(color="amber", presence=presence)

        color = "blue+red" if len(cand) == 2 else cand[0]
        best = max(cand, key=lambda n: (casc[n]["t3"], casc[n]["t2"], casc[n]["amp"]))
        cb = casc[best]
        t1 = any(casc[n]["t1"] for n in cand)
        t2 = any(casc[n]["t2"] for n in cand)
        t3 = any(casc[n]["t3"] for n in cand)

        alternating = len(cand) == 2 and _anti(res["blue"][1], res["red"][1])
        if not alternating:
            for n in cand:
                flick, M = res[n][0], G[:, COLORS.index(n)]
                L, R = flick.copy(), flick.copy()
                L[:, GRID_W // 2:] = False
                R[:, :GRID_W // 2] = False
                if L.any() and R.any() and _anti(M[:, L].mean(1), M[:, R].mean(1)):
                    alternating = True
                    break

        flashing = t2 or t3
        early = (not flashing) and t1
        score = min(1.0, 0.4 * cb["amp"] + 0.2 * t2 + 0.2 * t3 + 0.1 * alternating + 0.1 * (color == "blue+red"))
        if early:
            score = max(score, 0.3 * cb["amp"])

        lb = self._lightbar(tid, [res[n][0] for n in cand])
        level = float(max(res[n][1][-1] for n in cand))
        return FlashState(flashing=flashing, early=early, color=color, score=score, presence=presence,
                          alternating=alternating, transitions=cb["tr"], freq_hz=round(cb["freq"], 2),
                          periodic=cb["periodic"], t1=t1, t2=t2, t3=t3, lightbar_box=lb, level=level)

    def _lightbar(self, tid: int, flicks) -> tuple | None:
        """Convex hull of the largest flicker blobs; median over recent frames keeps the box stable."""
        union = np.zeros((GRID_H, GRID_W), np.uint8)
        for f in flicks:
            union |= f.astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
        if n <= 1:
            return None
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.isin(lab, 1 + np.nonzero(areas >= 0.3 * areas.max())[0])
        pts = np.column_stack(np.nonzero(keep)[::-1]).astype(np.int32)  # (x, y) cells
        hx, hy, hw, hh = cv2.boundingRect(cv2.convexHull(pts))
        self.lb_hist[tid].append((hx / GRID_W, hy / GRID_H, (hx + hw) / GRID_W, (hy + hh) / GRID_H))
        m = np.median(np.array(self.lb_hist[tid]), axis=0)
        x1, y1, x2, y2 = self.roi[tid]
        return (int(x1 + m[0] * (x2 - x1)), int(y1 + m[1] * (y2 - y1)),
                int(x1 + m[2] * (x2 - x1)), int(y1 + m[3] * (y2 - y1)))

    def is_candidate(self, tid: int) -> bool:
        """Any blue/red in the ROI? Only then is the vehicle type classified."""
        buf = self.raw.get(tid)
        return bool(buf) and float(max(buf)) >= self.cfg.presence_min

    def forget(self, alive: set[int]) -> None:
        for tid in list(self.grids):
            if tid not in alive:
                for d in (self.grids, self.vbuf, self.raw, self.roi, self.state, self.smooth, self.lb_hist):
                    d.pop(tid, None)
