"""Adapter running the rule-based ``src.evd`` pipeline (variant K) behind the common detector API.

The ``src.evd`` package (branch ``test``) combines YOLO26s + ByteTrack, a
rule-based flash analyser, a DINOv2-S / CLIP vehicle-type classifier and a
rule-based decision with hold time. This adapter exposes it with the same
``start_video(fps)`` / ``detect(frame)`` interface as variants A and B, so all
methods are evaluated by the same code.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .detection import Detection, clip_box

ROOT = Path(__file__).resolve().parents[1]


class EvdDetector:
    """Variant K: ``src.evd`` components wrapped as a frame-by-frame detector."""

    name = "K"

    def __init__(self, detector_device: str = "CPU", appearance_device: str = "CPU", detect_every: int = 1, type_backend: str = "auto") -> None:
        """Load the YOLO detector and the type classifier of ``src.evd``."""
        from src.evd.appearance import TypeClassifier
        from src.evd.config import Config
        from src.evd.detector import VehicleDetector

        self.cfg = Config()
        self.cfg.detector_device = detector_device
        self.cfg.appearance_device = appearance_device
        self.cfg.detect_every_n = detect_every
        self.cfg.type_backend = type_backend
        self.detector = VehicleDetector(self.cfg, ROOT)
        self.classifier = TypeClassifier(self.cfg, ROOT)
        self.timings: dict[str, float] = {}
        self.track_debug: dict[int, dict] = {}
        self.start_video(30.0)

    def start_video(self, fps: float) -> None:
        """Reset all per-video state."""
        from src.evd.decision import DecisionEngine
        from src.evd.flash import FlashAnalyzer

        self.detector.reset()
        self.classifier.reset()
        self.flash = FlashAnalyzer(self.cfg, fps)
        self.decision = DecisionEngine(self.cfg, fps, has_classifier=self.classifier.backend != "none")
        self.index = 0
        self.last_tracks = []

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Process one BGR frame and return active emergency vehicles."""
        t0 = time.perf_counter()
        tracks = self.detector.update(frame)
        t1 = time.perf_counter()
        alive = {t.track_id for t in tracks}
        flashes = {t.track_id: self.flash.update(frame, t) for t in tracks}
        t2 = time.perf_counter()
        for t in tracks:
            self.classifier.maybe_update(frame, t, self.index, self.flash.is_candidate(t.track_id))
        types = {t.track_id: self.classifier.get(t.track_id) for t in tracks}
        t3 = time.perf_counter()
        active = self.decision.update(self.index, tracks, types, flashes)
        self.flash.forget(alive)
        self.classifier.forget(alive)
        t4 = time.perf_counter()
        self.index += 1
        self.timings = {"detect": t1 - t0, "flash": t2 - t1, "type": t3 - t2, "decision": t4 - t3}
        h, w = frame.shape[:2]
        act = {a.track_id for a in active}
        self.last_tracks = tracks
        self.track_debug = {}
        for t in tracks:
            fl = flashes.get(t.track_id)
            vt, vc = types.get(t.track_id, (None, 0.0))
            self.track_debug[t.track_id] = {
                "box": tuple(int(v) for v in t.box), "det_conf": t.det_conf, "type": vt, "type_conf": vc,
                "score": fl.score if fl else 0.0, "level": fl.level if fl else 0.0, "color": fl.color if fl else None,
                "transitions": fl.transitions if fl else 0, "flashing": bool(fl and fl.flashing),
                "alternating": bool(fl and fl.alternating), "active": t.track_id in act,
            }
        return [
            Detection(
                box_2d=clip_box(a.box, w, h),
                confidence=float(a.confidence),
                lightbar_box_2d=clip_box(a.lightbar_box, w, h) if a.lightbar_box else None,
                vehicle_type=a.vtype,
                track_id=a.track_id,
            )
            for a in active
        ]
