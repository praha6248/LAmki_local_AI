"""Approach direction and time of arrival (ETA) of tracked vehicles from a fixed monocular camera.

The estimator only needs the track boxes over time. For a vehicle on a flat road seen by a
pinhole camera, both the box height ``h`` and the distance of the box bottom below the horizon
``g = y_bottom - y_horizon`` are proportional to ``1 / Z`` (``Z`` = distance along the optical
axis). Hence

* ``k = d ln(h) / dt`` (equally ``d ln(g) / dt``) is the inverse time to contact with the camera
  plane: ``k > 0`` approaching, ``k < 0`` receding (scale-expansion TTC, no calibration needed);
* the stop line is a configurable image row (or polygon) ``y_sl``; the ratio
  ``Z_sl / Z = g / (y_sl - y_horizon)`` gives, at constant speed,
  ``ETA = (1 / k) * (1 - g / (y_sl - y_horizon))``. Only the horizon row and the stop-line row are
  required, e.g. clicked once at installation;
* with an optional metric calibration (focal length in pixels and camera height) the distance
  ``Z = f * H_cam / g`` and the closing speed ``Z * k`` are reported as well.

Directions: ``approaching`` (expanding faster than ``min_rate``), ``receding`` (shrinking),
``crossing`` (lateral motion of more than ``cross_rate`` box heights per second and more than
``cross_ratio`` times the expansion rate) and ``stationary``. Only ``approaching`` tracks with a finite ETA should get priority.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np


@dataclass
class ApproachConfig:
    """Geometry and thresholds of the approach estimator.

    Image coordinates are normalised to ``[0, 1]`` (``y`` grows downwards) so the same
    configuration works for any resolution. ``stop_line_y`` is the image row where the
    vehicle's box bottom crosses the stop line of its approach; ``stop_region`` is an optional
    polygon (normalised ``(x, y)`` points) of the stop-line area, whose topmost row is used when
    ``stop_line_y`` is not given and which also decides ``in_region``. With neither, the ETA
    refers to the camera plane (plain time to contact).
    """

    horizon_y: float = 0.5
    stop_line_y: float | None = None
    stop_region: Sequence[tuple[float, float]] | None = None
    focal_px: float | None = None        # focal length in pixels (for metric distance / speed)
    camera_height_m: float | None = None
    image_height_px: float | None = None  # needed with focal_px to convert normalised rows
    window_s: float = 1.0                 # regression window
    min_points: int = 6
    min_rate: float = 0.04                # 1/s; expansion rate below this is "not approaching"
    cross_rate: float = 0.6               # lateral motion [box heights / s] that counts as crossing
    cross_ratio: float = 6.0              # ... when it is also this many times the expansion rate
    max_eta_s: float = 60.0
    min_box_px: float = 6.0               # boxes smaller than this (height, pixels) are ignored
    max_gap_s: float = 0.5                # a longer gap restarts the history of a track

    def stop_row(self) -> float | None:
        """Image row (normalised) of the stop line, or None for the camera plane."""
        if self.stop_line_y is not None:
            return float(self.stop_line_y)
        if self.stop_region:
            return float(min(p[1] for p in self.stop_region))
        return None


@dataclass
class ApproachState:
    """Estimate for one track at one time."""

    direction: str = "unknown"            # approaching / receding / crossing / stationary / unknown
    rate: float | None = None             # d ln(scale) / dt [1/s] (inverse time to contact)
    ttc_s: float | None = None            # time to contact with the camera plane
    eta_s: float | None = None            # time until the box bottom reaches the stop line
    in_region: bool = False               # box bottom already at / inside the stop-line region
    distance_m: float | None = None       # metric distance along the axis (calibrated only)
    distance_to_stop_m: float | None = None
    speed_mps: float | None = None        # closing speed (calibrated only)
    lateral_rate: float | None = None     # lateral motion in box heights per second
    points: int = 0

    @property
    def approaching(self) -> bool:
        """True for an approaching vehicle with a usable ETA (the priority condition)."""
        return self.direction == "approaching" and (self.eta_s is not None or self.in_region)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dictionary (rounded)."""
        def r(v, n=3):
            return None if v is None else round(float(v), n)
        return {"direction": self.direction, "rate": r(self.rate), "ttc_s": r(self.ttc_s, 2), "eta_s": r(self.eta_s, 2),
                "in_region": self.in_region, "distance_m": r(self.distance_m, 1),
                "distance_to_stop_m": r(self.distance_to_stop_m, 1), "speed_mps": r(self.speed_mps, 2),
                "lateral_rate": r(self.lateral_rate), "points": self.points}


def _point_in_polygon(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0:
            inside = not inside
    return inside


def _slope(t: np.ndarray, v: np.ndarray) -> float:
    """Least-squares slope of v(t)."""
    tc = t - t.mean()
    den = float((tc * tc).sum())
    return 0.0 if den <= 0 else float((tc * (v - v.mean())).sum() / den)


class ApproachEstimator:
    """Keeps a short box history per track and estimates direction and ETA.

    Usage: call :meth:`update` once per frame with ``{track_id: box}`` (pixel ``x0, y0, x1, y1``)
    and the frame time; it returns ``{track_id: ApproachState}`` for the tracks of that frame.
    """

    def __init__(self, config: ApproachConfig | None = None, image_size: tuple[int, int] | None = None) -> None:
        self.cfg = config or ApproachConfig()
        self.size = image_size
        self.hist: dict[Any, deque] = {}

    def reset(self) -> None:
        """Forget all tracks."""
        self.hist.clear()

    def update(self, t: float, boxes: dict[Any, Sequence[float]], image_size: tuple[int, int] | None = None
               ) -> dict[Any, ApproachState]:
        """Add the boxes of one frame (time ``t`` in seconds) and return the estimates."""
        w, h = image_size or self.size or (1, 1)
        out = {}
        for tid, b in boxes.items():
            x0, y0, x1, y1 = (float(v) for v in b)
            dq = self.hist.get(tid)
            if dq is None or (dq and t - dq[-1][0] > self.cfg.max_gap_s):
                dq = self.hist[tid] = deque()
            dq.append((t, x0 / w, y0 / h, x1 / w, y1 / h, (y1 - y0)))
            while dq and t - dq[0][0] > self.cfg.window_s + 1e-6:
                dq.popleft()
            out[tid] = self._estimate(dq, h)
        for tid in [k for k, dq in self.hist.items() if dq and t - dq[-1][0] > 5 * self.cfg.max_gap_s]:
            del self.hist[tid]
        return out

    def _estimate(self, dq: Iterable, img_h: float) -> ApproachState:
        c = self.cfg
        a = np.array([p for p in dq if p[5] >= c.min_box_px], dtype=np.float64)
        st = ApproachState(points=len(a))
        if len(a) < c.min_points:
            return st
        t, x0, y0, x1, y1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
        bh = y1 - y0
        g = y1 - c.horizon_y
        rates = [_slope(t, np.log(np.maximum(bh, 1e-6)))]
        if (g > 0.01).all():
            rates.append(_slope(t, np.log(g)))
        k = float(np.mean(rates))
        lat = abs(_slope(t, (x0 + x1) / 2)) / max(float(bh.mean()), 1e-6)
        st.rate, st.lateral_rate = k, lat
        # A head-on vehicle at lateral offset X (vehicle height Hv) has lateral_rate / k = X / Hv (about 2 for
        # the next lane); traffic crossing in front moves sideways much faster than it expands.
        crossing = lat > c.cross_rate and lat > c.cross_ratio * abs(k)
        if k > c.min_rate and not crossing:
            st.direction = "approaching"
        elif k < -c.min_rate:
            st.direction = "receding"
        else:
            st.direction = "crossing" if lat > c.cross_rate else "stationary"
        g_now = float(np.median(g[-3:]))
        ysl = c.stop_row()
        xc_now = float(np.median(((x0 + x1) / 2)[-3:]))
        y_now = float(np.median(y1[-3:]))
        if c.stop_region:
            st.in_region = _point_in_polygon(xc_now, y_now, c.stop_region)
        elif ysl is not None:
            st.in_region = y_now >= ysl
        if k > 0:
            # The regression rate belongs to the middle of the window; at constant speed the time to
            # contact shrinks by one second per second, so move it to the current frame.
            st.ttc_s = max(1.0 / k - (t[-1] - t.mean()), 1e-3)
            if ysl is None:
                eta = st.ttc_s
            else:
                g_sl = ysl - c.horizon_y
                eta = 0.0 if st.in_region or g_now >= g_sl else st.ttc_s * (1.0 - g_now / g_sl) if g_sl > 0 else None
            st.eta_s = None if eta is None or eta > c.max_eta_s else eta
        if c.focal_px and c.camera_height_m and g_now > 0:
            ih = c.image_height_px or img_h
            z = c.focal_px * c.camera_height_m / (g_now * ih)
            st.distance_m = z
            st.speed_mps = z / st.ttc_s if st.ttc_s else z * k
            if ysl is not None and ysl > c.horizon_y:
                st.distance_to_stop_m = z - c.focal_px * c.camera_height_m / ((ysl - c.horizon_y) * ih)
        return st


def horizon_row(fov_deg: float, pitch_deg: float, width: int, height: int) -> float:
    """Normalised horizon row of a pinhole camera (pitch < 0 looks down, CARLA convention)."""
    f = width / (2 * math.tan(math.radians(fov_deg) / 2))
    return (height / 2 + f * math.tan(math.radians(pitch_deg))) / height


def ground_row(distance_m: float, cam_height_m: float, fov_deg: float, pitch_deg: float, width: int, height: int) -> float:
    """Normalised image row of a ground point ``distance_m`` ahead of a pinhole camera."""
    f = width / (2 * math.tan(math.radians(fov_deg) / 2))
    ang = math.atan2(cam_height_m, distance_m) + math.radians(pitch_deg)
    return (height / 2 + f * math.tan(ang)) / height
