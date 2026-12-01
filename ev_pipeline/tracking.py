"""ByteTrack wrapper with box extrapolation on frames without detection."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker


class _Detections:
    """Minimal NumPy detection container accepted by ``BYTETracker.update``."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray) -> None:
        """Store boxes and scores."""
        self.xyxy = xyxy.astype(np.float32).reshape(-1, 4)
        self.conf = conf.astype(np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), np.float32)

    @property
    def xywh(self) -> np.ndarray:
        """Boxes as centre x, centre y, width, height."""
        b = self.xyxy
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)

    def __len__(self) -> int:
        """Number of detections."""
        return len(self.conf)

    def __getitem__(self, idx) -> _Detections:
        """Boolean or integer indexing."""
        return _Detections(self.xyxy[idx], self.conf[idx])


@dataclass
class Track:
    """Current state of a tracked vehicle."""

    track_id: int
    box: tuple[int, int, int, int]
    score: float
    detected: bool


class VehicleTracker:
    """ByteTrack over detections, extrapolating boxes when the detector is skipped."""

    def __init__(self, frame_rate: float = 30.0, detect_every: int = 1, keep_s: float = 1.0, high: float = 0.25, low: float = 0.1, new: float = 0.25) -> None:
        """Create the ByteTrack instance; lost tracks are kept for ``keep_s`` seconds."""
        buffer = max(5, round(frame_rate * keep_s / detect_every))
        args = SimpleNamespace(track_high_thresh=high, track_low_thresh=low, new_track_thresh=new, track_buffer=buffer, match_thresh=0.8, fuse_score=True)
        self.tracker = BYTETracker(args)
        self._last: dict[int, tuple[np.ndarray, np.ndarray, float, int]] = {}
        self._frame = 0
        self._tracks: list[Track] = []

    def update(self, boxes: np.ndarray, scores: np.ndarray, size: tuple[int, int]) -> list[Track]:
        """Update with detections of the current frame."""
        self._frame += 1
        out = self.tracker.update(_Detections(boxes, scores))
        tracks = []
        alive = set()
        for row in out:
            x1, y1, x2, y2, tid, score = row[:6]
            tid = int(tid)
            box = np.array([x1, y1, x2, y2], np.float32)
            prev = self._last.get(tid)
            vel = np.zeros(4, np.float32)
            if prev is not None and self._frame > prev[3]:
                vel = (box - prev[0]) / (self._frame - prev[3])
            self._last[tid] = (box, vel, float(score), self._frame)
            alive.add(tid)
            tracks.append(Track(tid, self._clip(box, size), float(score), True))
        for tid in list(self._last):
            if tid not in alive and self._frame - self._last[tid][3] > 30:
                del self._last[tid]
        self._tracks = tracks
        return tracks

    def predict(self, size: tuple[int, int]) -> list[Track]:
        """Return tracks on a frame without detection by linear extrapolation."""
        self._frame += 1
        tracks = []
        for t in self._tracks:
            box, vel, score, last = self._last[t.track_id]
            pred = box + vel * (self._frame - last)
            tracks.append(Track(t.track_id, self._clip(pred, size), score, False))
        return tracks

    @staticmethod
    def _clip(box: np.ndarray, size: tuple[int, int]) -> tuple[int, int, int, int]:
        """Clip a float box to integer frame coordinates (``size`` is ``(h, w)``)."""
        h, w = size
        x1, y1, x2, y2 = box
        return (int(max(0, min(w - 1, x1))), int(max(0, min(h - 1, y1))), int(max(0, min(w - 1, x2))), int(max(0, min(h - 1, y2))))
