"""Vehicle detection (YOLO, OpenVINO) + ByteTrack tracking, optionally every N frames."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from . import devices
from .config import Config


@dataclass
class Track:
    track_id: int
    box: tuple  # x_min, y_min, x_max, y_max (px)
    det_conf: float
    coco_class: int


class VehicleDetector:
    def __init__(self, cfg: Config, root: Path):
        self.cfg = cfg
        path = root / cfg.detector_model
        if path.exists():
            self.model = YOLO(str(path), task="detect")
            self.device = devices.ultralytics_device(cfg.detector_device)
        else:
            print(f"[detector] {path} not found -> using yolo26s.pt (PyTorch, CPU). "
                  f"Run scripts/export_models.py to get the OpenVINO model.")
            self.model = YOLO("yolo26s.pt")
            self.device = "cpu"
        self.reset()

    def reset(self) -> None:
        """New video: clean tracker state (IDs restart)."""
        self._last: list[Track] = []        # last returned tracks (including extrapolated ones)
        self._last_det: list[Track] = []    # last tracks actually detected by YOLO
        self._vel: dict[int, tuple] = {}
        self._n = 0
        pred = getattr(getattr(self, "model", None), "predictor", None)
        if pred is not None and getattr(pred, "trackers", None):
            for t in pred.trackers:
                t.reset()

    def update(self, frame: np.ndarray) -> list[Track]:
        """Detect every cfg.detect_every_n frames; in between, boxes move with their last velocity."""
        n = max(1, self.cfg.detect_every_n)
        i = self._n
        self._n += 1
        if i % n != 0 and self._last:
            out = []
            for t in self._last:
                v = self._vel.get(t.track_id, (0, 0, 0, 0))
                out.append(Track(t.track_id, tuple(b + dv for b, dv in zip(t.box, v)), t.det_conf, t.coco_class))
            self._last = out
            return out
        tracks = self._detect(frame)
        prev = {t.track_id: t for t in self._last_det}
        self._vel = {}
        for t in tracks:  # per-frame velocity = box change / n
            if t.track_id in prev:
                self._vel[t.track_id] = tuple((a - b) / n for a, b in zip(t.box, prev[t.track_id].box))
        self._last = self._last_det = tracks
        return tracks

    def _detect(self, frame: np.ndarray) -> list[Track]:
        r = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=list(self.cfg.vehicle_classes),
            conf=self.cfg.det_conf, imgsz=self.cfg.imgsz, device=self.device, verbose=False,
        )[0]
        b = r.boxes
        if b is None or b.id is None:
            return []
        xyxy = b.xyxy.cpu().numpy()
        ids = b.id.cpu().numpy().astype(int)
        confs = b.conf.cpu().numpy()
        cls = b.cls.cpu().numpy().astype(int)
        return [Track(int(i), tuple(map(float, bb)), float(c), int(k))
                for bb, i, c, k in zip(xyxy, ids, confs, cls)]
