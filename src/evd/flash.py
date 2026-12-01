"""Per-track flashing-light analysis in HSV.

1. ROI = upper part of the vehicle box (extended upwards for the light bar), resampled to a fixed
   64x32 grid so vehicle motion does not shift pixels inside the buffer.
2. Every frame: masks of bright, saturated blue / red / amber pixels.
3. A buffer of the last ~0.7 s per track.
4. "Flicker map" = cells that switch on AND off inside the window. Steady colour (police livery,
   a blue bus, a steady lamp) never enters it.
5. Signal = share of lit cells of the flicker map; flashing = high amplitude + on/off transitions.
6. Bonus: alternation left/right half or blue/red.
lightbar_box = outline of the flicker map (stretch goal).
"""
from collections import defaultdict, deque
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config

GRID_W, GRID_H = 64, 32
COLORS = ("blue", "red", "amber")


@dataclass
class FlashState:
    flashing: bool = False
    early: bool = False             # only one transition so far (fast TTAL path)
    color: str | None = None        # blue / red / blue+red / amber
    score: float = 0.0              # 0..1
    presence: float = 0.0           # max share of blue/red pixels in the ROI
    alternating: bool = False
    transitions: int = 0
    lightbar_box: tuple | None = None
    level: float = 0.0              # current flashing signal 0..1 (for the live waveform)


def _roi(box, shape, cfg: Config):
    h_img, w_img = shape[:2]
    x1, y1, x2, y2 = box
    h = y2 - y1
    rx1, rx2 = int(max(0, x1)), int(min(w_img, x2))
    ry1 = int(max(0, y1 - cfg.roof_expand_up * h))
    ry2 = int(min(h_img, y1 + cfg.roof_fraction * h))
    return rx1, ry1, rx2, ry2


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


class FlashAnalyzer:
    def __init__(self, cfg: Config, fps: float):
        self.cfg = cfg
        self.win = max(6, int(round(cfg.flash_window_s * fps)))
        self.grids = defaultdict(lambda: deque(maxlen=self.win))   # tid -> (3, H, W) bool
        self.raw = defaultdict(lambda: deque(maxlen=self.win))     # tid -> max(blue, red) share in the ROI
        self.roi = {}                                              # tid -> last ROI (absolute px)
        self.smooth = {}                                           # tid -> smoothed box (EMA)
        self.lb_hist = defaultdict(lambda: deque(maxlen=9))        # tid -> recent light-bar boxes
        self.state: dict[int, FlashState] = {}

    def _masks(self, hsv: np.ndarray):
        c = self.cfg
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        bright = (s >= c.sat_min) & (v >= c.val_min)
        blue = bright & (h >= c.blue_h[0]) & (h <= c.blue_h[1])
        red = bright & ((h <= c.red_h[1]) | (h >= c.red_h[2]))
        amber = bright & (h >= c.amber_h[0]) & (h <= c.amber_h[1])
        return blue, red, amber

    def update(self, frame: np.ndarray, track) -> FlashState:
        tid = track.track_id
        # optional box smoothing so detector jitter does not make body edges "flash"
        prev = self.smooth.get(tid)
        a = self.cfg.box_smooth
        box = track.box if prev is None else tuple((1 - a) * p + a * b for p, b in zip(prev, track.box))
        self.smooth[tid] = box
        x1, y1, x2, y2 = _roi(box, frame.shape, self.cfg)
        if x2 - x1 < 8 or y2 - y1 < 4:
            return self.state.get(tid, FlashState())
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        masks = self._masks(hsv)

        g = np.stack([cv2.resize(m.astype(np.float32), (GRID_W, GRID_H), interpolation=cv2.INTER_AREA) > 0.25
                      for m in masks])
        self.grids[tid].append(g)
        self.raw[tid].append(max(masks[0].mean(), masks[1].mean()))
        self.roi[tid] = (x1, y1, x2, y2)
        st = self._analyze(tid)
        self.state[tid] = st
        return st

    def _color(self, M: np.ndarray):
        """M: (T, H, W) bool -> (flicker_map, signal, transitions, amplitude, area)."""
        frac = M.mean(0)
        tog = np.count_nonzero(M[1:] != M[:-1], axis=0)
        loose = ((tog >= 1) & (frac > 0.0) & (frac < 1.0)).astype(np.uint8)
        # keep only coherent blobs that switch on and off together (lamps),
        # drop thin strips along the ROI border (box jitter)
        flick = np.zeros_like(loose, bool)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(loose, connectivity=8)
        for k in range(1, n):
            x, y, w, h, a = stats[k]
            if a < self.cfg.min_blob_cells:
                continue
            touches = x == 0 or x + w == GRID_W or y + h == GRID_H
            if touches and min(w, h) <= 2:
                continue
            comp = lab == k
            sc = M[:, comp].mean(1)
            # coherence: a lamp blinks as a whole, compression noise flickers randomly
            coherence = float(np.maximum(sc, 1 - sc).mean())
            if sc.max() - sc.min() >= self.cfg.rel_amp_min and coherence >= self.cfg.min_coherence:
                flick |= comp
        area = float(flick.mean())
        if area < self.cfg.presence_min:
            return flick, None, 0, 0.0, area
        s = M[:, flick].mean(1)
        return flick, s, _transitions(s), float(s.max() - s.min()), area

    def _analyze(self, tid: int) -> FlashState:
        c = self.cfg
        G = np.stack(self.grids[tid])  # (T, 3, H, W)
        presence = float(max(self.raw[tid]))
        if len(G) < 3:
            return FlashState(presence=presence)

        res = {name: self._color(G[:, i]) for i, name in enumerate(COLORS)}
        ok = {n: r[1] is not None and r[3] >= c.rel_amp_min for n, r in res.items()}

        cand = [n for n in ("blue", "red") if ok[n]]
        if not cand:
            return FlashState(color="amber" if ok["amber"] else None, presence=presence)

        br_area = max(res[n][4] for n in cand)
        if ok["amber"] and res["amber"][4] > 1.5 * br_area:   # amber dominates -> hazard lights / tow truck
            return FlashState(color="amber", presence=presence)

        tr = max(res[n][2] for n in cand)
        amp = max(res[n][3] for n in cand)
        color = "blue+red" if len(cand) == 2 else cand[0]

        # alternation: blue vs red, or left vs right half of the flicker map
        alternating = len(cand) == 2 and _anti(res["blue"][1], res["red"][1])
        if not alternating:
            for n in cand:
                flick = res[n][0]
                M = G[:, COLORS.index(n)]
                L, R = flick.copy(), flick.copy()
                L[:, GRID_W // 2:] = False
                R[:, :GRID_W // 2] = False
                if L.any() and R.any() and _anti(M[:, L].mean(1), M[:, R].mean(1)):
                    alternating = True
                    break

        flashing = tr >= c.min_transitions
        early = (not flashing) and c.early_transitions > 0 and tr >= c.early_transitions
        score = min(1.0, 0.45 * amp + 0.1 * min(tr, 4) + (0.15 if alternating else 0.0)
                    + (0.1 if color == "blue+red" else 0.0))

        flick_all = np.zeros((GRID_H, GRID_W), bool)
        for n in cand:
            flick_all |= res[n][0]
        lb = None
        # light bar = the largest flashing blobs (small compression artefacts are dropped)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(flick_all.astype(np.uint8), connectivity=8)
        if n > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = 1 + np.nonzero(areas >= 0.3 * areas.max())[0]
            flick_all = np.isin(lab, keep)
        ys, xs = np.nonzero(flick_all)
        if len(xs):
            x1, y1, x2, y2 = self.roi[tid]
            # stored relative to the ROI (0..1); the median of recent frames keeps the box stable
            self.lb_hist[tid].append((xs.min() / GRID_W, ys.min() / GRID_H,
                                      (xs.max() + 1) / GRID_W, (ys.max() + 1) / GRID_H))
            m = np.median(np.array(self.lb_hist[tid]), axis=0)
            lb = (int(x1 + m[0] * (x2 - x1)), int(y1 + m[1] * (y2 - y1)),
                  int(x1 + m[2] * (x2 - x1)), int(y1 + m[3] * (y2 - y1)))

        level = float(max(res[n][1][-1] for n in cand))
        return FlashState(flashing=flashing, early=early, color=color, score=score, presence=presence,
                          alternating=alternating, transitions=tr, lightbar_box=lb, level=level)

    def is_candidate(self, tid: int) -> bool:
        """Any blue/red in the ROI? Only then is the vehicle type classified."""
        buf = self.raw.get(tid)
        return bool(buf) and float(max(buf)) >= self.cfg.presence_min

    def forget(self, alive: set[int]) -> None:
        for tid in list(self.grids):
            if tid not in alive:
                for d in (self.grids, self.raw, self.roi, self.state, self.smooth, self.lb_hist):
                    d.pop(tid, None)
