"""End-to-end detectors implementing both architectures on OpenVINO.

* :class:`EmbeddingTemporalDetector` (variant A): YOLO11n -> ByteTrack ->
  [path A: ResNet18-D/CBAM embedding | path B: adaptive flash features] run in
  parallel -> 16-frame buffer -> TCN or GRU with temporal attention -> type +
  light heads.
* :class:`CascadeDetector` (variant B): YOLO11n every N-th frame -> ByteTrack
  with box extrapolation -> rolling-median photometry every frame -> T1/T2/T3
  cascade -> logistic regression (+ capped DINOv2-S prior) -> hysteresis.

Both return :class:`~ev_pipeline.detection.Detection` objects only for
emergency vehicles with active lights, each with a vehicle box and a separate
light-bar box.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .cascade import CascadeDecider, HysteresisConfig, LogisticModel
from .detection import Detection, clip_box
from .edge import WINDOW
from .flash import FlashAnalyzer
from .labels import CIVILIAN, VEHICLE_TYPES
from .ov_runtime import YoloDetector, compile_with_fallback
from .tracking import Track, VehicleTracker

log = logging.getLogger(__name__)

_MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255.0
_STD = np.array([0.229, 0.224, 0.225], np.float32) * 255.0
GRID = 32
# Rows of the accumulation grid covering the roof band of the expanded crop.
ROOF_ROWS = 12


def expand_box(box: tuple[int, int, int, int], size: tuple[int, int], margin: float = 0.1) -> tuple[int, int, int, int]:
    """Enlarge a pixel box by ``margin`` on each side and clip it to the frame."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    h, w = size
    return (max(0, int(x1 - bw * margin)), max(0, int(y1 - bh * margin)), min(w, int(x2 + bw * margin)), min(h, int(y2 + bh * margin)))


def letterbox_batch(crops: list[np.ndarray], size: int, batch: int | None = None) -> np.ndarray:
    """Letterbox + ImageNet-normalise crops into an ``NCHW`` array (padded to ``batch``)."""
    n = batch or len(crops)
    out = np.zeros((n, 3, size, size), np.float32)
    for i, crop in enumerate(crops):
        h, w = crop.shape[:2]
        s = size / max(h, w)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        img = np.full((size, size, 3), 114, np.uint8)
        px, py = (size - nw) // 2, (size - nh) // 2
        img[py : py + nh, px : px + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        out[i] = ((img[..., ::-1].astype(np.float32) - _MEAN) / _STD).transpose(2, 0, 1)
    return out


def flicker_mask(masks: list[np.ndarray], steady_fraction: float = 0.85) -> np.ndarray:
    """Pixels that are lit in some, but not almost all, frames of the window.

    Saturated paint (e.g. a red fire engine) is "lit" in every frame, while
    beacons alternate. When nothing flickers the plain temporal max is used.
    """
    stack = np.stack(masks).astype(np.uint16)
    count = stack.sum(0)
    flick = (count >= 1) & (count <= max(1, int(steady_fraction * len(masks))))
    if flick.any():
        return flick.astype(np.uint8)
    return (count > 0).astype(np.uint8)


def hull_box(grid: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """Bounding box of the convex hull of a ``GRID`` x ``GRID`` mask mapped into ``rect``."""
    pts = cv2.findNonZero(grid)
    if pts is None:
        return None
    x, y, w, h = cv2.boundingRect(cv2.convexHull(pts))
    rx1, ry1, rx2, ry2 = rect
    sx, sy = (rx2 - rx1) / GRID, (ry2 - ry1) / GRID
    return (int(rx1 + x * sx), int(ry1 + y * sy), int(rx1 + (x + w) * sx), int(ry1 + (y + h) * sy))


@dataclass
class EdgeConfig:
    """Paths and runtime options shared by both variants."""

    models_dir: Path = Path("models")
    detector_device: str = "GPU,CPU"
    embed_device: str = "NPU,GPU,CPU"
    temporal_device: str = "CPU"
    detect_every: int = 1
    det_conf: float = 0.2
    threshold: float = 0.5
    attack: int = 2
    release: int = 5
    temporal: str = "tcn"
    sample_fps: float = 15.0
    embed_batch: int = 8
    max_tracks: int = 16
    min_box: int = 16
    lamp_every: int = 3
    lamp_conf: float = 0.25
    detector_model: str = "yolo11n_int8_openvino_model/yolo11n.xml"
    min_updates: int = 1   # temporal decisions a track needs before it may raise an alarm
    min_samples: int | None = None  # defaults to half of the exported temporal window
    emergency_threshold: float = 0.5
    warning_lights_threshold: float = 0.5



# Variant A settings selected on valid and evaluated on test. The original TCN
# settings were used for reports/e2e_quality.json, and tcn_lab for run 20261201_1628.
_VEHICLE_DETECTOR = "yolo11n_vehicle_ft_int8_openvino_model/yolo11n_vehicle_ft.xml"

TUNED_A = {
    "tcn": {
        "detector_model": _VEHICLE_DETECTOR,
        "threshold": 0.90,
        "attack": 4,
        "release": 8,
        "min_updates": 6,
    },
    "tcn_lab": {
        "detector_model": _VEHICLE_DETECTOR,
        "threshold": 0.45,
        "emergency_threshold": 0.85,
        "warning_lights_threshold": 0.55,
        "attack": 1,
        "release": 12,
        "min_updates": 4,
    },
}


def tuned_config(variant: str, temporal: str, **kwargs) -> EdgeConfig:
    """``EdgeConfig`` with the tuned preset of variant A applied (explicit ``kwargs`` win).

    Variant A's TCN uses the labelled model when its OpenVINO files and tuned
    vehicle detector are available. Older model directories keep the original TCN.
    """
    cfg = EdgeConfig(temporal=temporal, **kwargs)
    if variant == "A" and temporal == "tcn":
        lab = cfg.models_dir / "temporal_tcn_lab"
        detector = cfg.models_dir / _VEHICLE_DETECTOR
        if detector.is_file() and all(lab.with_suffix(ext).is_file() for ext in (".xml", ".bin")):
            cfg.temporal = "tcn_lab"
    preset = TUNED_A.get(cfg.temporal) if variant == "A" else None
    if preset and (cfg.models_dir / preset["detector_model"]).exists():
        for key, value in preset.items():
            if key not in kwargs:
                setattr(cfg, key, value)
    return cfg

@dataclass
class _AlarmState:
    """Hysteresis state for one score on one track."""

    above: int = 0
    below: int = 0
    active: bool = False


@dataclass
class _TrackBuffer:
    """Fixed-length sliding window of per-frame features of one track."""

    feats: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    masks: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    flash: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    combined: _AlarmState = field(default_factory=_AlarmState)
    emergency: _AlarmState = field(default_factory=_AlarmState)
    warning_lights: _AlarmState = field(default_factory=_AlarmState)
    score: float = 0.0
    vehicle_type: int = CIVILIAN
    p_emergency: float = 0.0
    p_light: float = 0.0
    assessed: bool = False
    updates: int = 0
    trace: deque = field(default_factory=lambda: deque(maxlen=90))


class _BaseEdgeDetector:
    """Detection + tracking front end shared by both variants."""

    name = "base"

    def __init__(self, cfg: EdgeConfig) -> None:
        """Compile the YOLO detector."""
        self.cfg = cfg
        self.yolo = YoloDetector(cfg.models_dir / cfg.detector_model, cfg.detector_device, conf=cfg.det_conf)
        self.fps = 30.0
        self.frame_index = 0
        self.tracker = VehicleTracker()
        self.timings: dict[str, float] = {}
        self.track_debug: dict[int, dict] = {}
        lamp_path = cfg.models_dir / "lamp_int8_openvino_model" / "best.xml"
        self.lamp = YoloDetector(lamp_path, cfg.detector_device, conf=cfg.lamp_conf, classes=(0,)) if lamp_path.exists() else None
        self._lamp_cache: dict[int, tuple[int, tuple[float, float, float, float] | None]] = {}

    def _lamp_box(self, frame: np.ndarray, track: Track) -> tuple[int, int, int, int] | None:
        """Light-bar box from the beacon detector, run on the upper part of an active vehicle.

        The result is cached per track for ``lamp_every`` frames and stored
        relative to the vehicle box, so it follows the vehicle in between.
        """
        if self.lamp is None:
            return None
        x1, y1, x2, y2 = track.box
        cached = self._lamp_cache.get(track.track_id)
        if cached is None or self.frame_index - cached[0] >= self.cfg.lamp_every:
            h, w = frame.shape[:2]
            bh = y2 - y1
            rx1, ry1, rx2, ry2 = expand_box((x1, y1, x2, int(y1 + 0.7 * bh)), (h, w), 0.15)
            roi = frame[ry1:ry2, rx1:rx2]
            rel = None
            if roi.size:
                boxes, _ = self.lamp(roi)
                if len(boxes):
                    bx = np.array([boxes[:, 0].min() + rx1, boxes[:, 1].min() + ry1, boxes[:, 2].max() + rx1, boxes[:, 3].max() + ry1], np.float32)
                    bw = max(1, x2 - x1)
                    rel = ((bx[0] - x1) / bw, (bx[1] - y1) / max(1, bh), (bx[2] - x1) / bw, (bx[3] - y1) / max(1, bh))
            cached = (self.frame_index, rel)
            self._lamp_cache[track.track_id] = cached
        rel = cached[1]
        if rel is None:
            return None
        bw, bh = x2 - x1, y2 - y1
        return (int(x1 + rel[0] * bw), int(y1 + rel[1] * bh), int(x1 + rel[2] * bw), int(y1 + rel[3] * bh))

    def start_video(self, fps: float) -> None:
        """Reset all state for a new video."""
        self.fps = fps
        self.frame_index = 0
        self.tracker = VehicleTracker(frame_rate=fps, detect_every=self.cfg.detect_every)
        self._lamp_cache = {}

    def _tracks(self, frame: np.ndarray) -> list[Track]:
        """Run detection (every ``detect_every`` frames) and tracking."""
        size = frame.shape[:2]
        t0 = time.perf_counter()
        if self.frame_index % self.cfg.detect_every == 0:
            boxes, scores = self.yolo(frame)
            tracks = self.tracker.update(boxes, scores, size)
        else:
            tracks = self.tracker.predict(size)
        self.frame_index += 1
        tracks = [t for t in tracks if min(t.box[2] - t.box[0], t.box[3] - t.box[1]) >= self.cfg.min_box]
        tracks.sort(key=lambda t: -(t.box[2] - t.box[0]) * (t.box[3] - t.box[1]))
        self.timings = {"detect": time.perf_counter() - t0, "flash": 0.0, "type": 0.0, "decision": 0.0}
        return tracks[: self.cfg.max_tracks]

    def _hysteresis(self, st: _AlarmState, score: float, threshold: float, ready: bool) -> None:
        """Asymmetric hysteresis on one per-track score."""
        if score >= threshold:
            st.above += 1
            st.below = 0
        else:
            st.below += 1
            st.above = 0
        if not st.active and st.above >= self.cfg.attack and ready:
            st.active = True
        elif st.active and st.below >= self.cfg.release:
            st.active = False


class EmbeddingTemporalDetector(_BaseEdgeDetector):
    """Variant A: CNN embedding + flash features + temporal TCN/GRU with attention."""

    name = "A"

    def __init__(self, cfg: EdgeConfig) -> None:
        """Compile the embedding (NPU/static batch) and temporal (CPU) models."""
        if not np.isfinite(cfg.sample_fps) or cfg.sample_fps <= 0:
            raise ValueError("sample_fps must be a positive, finite number")
        super().__init__(cfg)
        self.embed, self.embed_device = compile_with_fallback(cfg.models_dir / "student_int8.xml", cfg.embed_device)
        self.embed_req = self.embed.create_infer_request()
        self.embed_size = int(self.embed.input(0).get_partial_shape()[2].get_length())
        self.temporal, _ = compile_with_fallback(cfg.models_dir / f"temporal_{cfg.temporal}.xml", cfg.temporal_device)
        self.temporal_req = self.temporal.create_infer_request()
        # Window length is a property of the exported temporal model.
        self.window = int(self.temporal.input(0).get_partial_shape()[1].get_length())
        self.min_samples = max(1, self.window // 2) if cfg.min_samples is None else cfg.min_samples
        if not 1 <= self.min_samples <= self.window:
            raise ValueError(f"min_samples must be between 1 and {self.window}")
        self.flash = FlashAnalyzer()
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.buffers: dict[int, _TrackBuffer] = {}

    @property
    def independent_alerts(self) -> tuple[bool, bool]:
        """Return the vehicle and warning-lights alarms for the latest frame."""
        return (
            any(track["emergency_vehicle_detected"] for track in self.track_debug.values()),
            any(track["warning_lights_detected"] for track in self.track_debug.values()),
        )

    def _update_alarms(self, buf: _TrackBuffer) -> None:
        """Update each alarm from its own evidence."""
        ready_to_alarm = buf.updates >= self.cfg.min_updates
        self._hysteresis(buf.combined, buf.score, self.cfg.threshold, ready_to_alarm)
        self._hysteresis(buf.emergency, buf.p_emergency, self.cfg.emergency_threshold, True)
        self._hysteresis(buf.warning_lights, buf.p_light, self.cfg.warning_lights_threshold, ready_to_alarm)

    def _new_buffer(self) -> _TrackBuffer:
        """Track buffer sized to the temporal window of the loaded model."""
        w = self.window
        return _TrackBuffer(feats=deque(maxlen=w), masks=deque(maxlen=w), flash=deque(maxlen=w))

    def start_video(self, fps: float) -> None:
        """Reset tracker and buffers."""
        super().start_video(fps)
        self.buffers = {}
        self.track_debug = {}

    def _embed(self, crops: list[np.ndarray]) -> np.ndarray:
        """Embed crops with the static-batch model (padded to ``embed_batch``)."""
        out = []
        b = self.cfg.embed_batch
        for i in range(0, len(crops), b):
            chunk = crops[i : i + b]
            self.embed_req.infer({0: letterbox_batch(chunk, self.embed_size, b)})
            out.append(self.embed_req.get_output_tensor(0).data[: len(chunk)].copy())
        return np.concatenate(out) if out else np.zeros((0, 128), np.float32)

    def _flash(self, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Flash features and the mask resized to the accumulation grid."""
        feats, mask = self.flash.analyze(crop)
        grid = (cv2.resize(mask.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        return feats, grid

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Process one BGR frame and return active emergency vehicles."""
        index = self.frame_index
        tracks = self._tracks(frame)
        size = frame.shape[:2]
        step = max(1, round(self.fps / self.cfg.sample_fps))
        alive = {t.track_id for t in tracks}
        for tid in list(self.buffers):
            if tid not in alive:
                del self.buffers[tid]
        if index % step == 0 and tracks:
            rects = [expand_box(t.box, size) for t in tracks]
            crops = [frame[r[1] : r[3], r[0] : r[2]] for r in rects]
            # Path A (embedding on NPU) and path B (OpenCV on CPU) run concurrently.
            t0 = time.perf_counter()
            flash_future = self.pool.map(self._flash, crops)
            emb = self._embed(crops)
            flash = list(flash_future)
            t1 = time.perf_counter()
            self.timings["flash"], self.timings["type"] = t1 - t0, t1 - t0
            ready = []
            for t, e, (f, grid) in zip(tracks, emb, flash):
                if t.track_id not in self.buffers:
                    self.buffers[t.track_id] = self._new_buffer()
                buf = self.buffers[t.track_id]
                buf.feats.append(np.concatenate([e, f]))
                buf.masks.append(1.0)
                buf.flash.append(grid)
                buf.trace.append(float(f[:3].sum()))
                if len(buf.feats) >= self.min_samples:
                    ready.append(t.track_id)
            if ready:
                x = np.zeros((len(ready), self.window, emb.shape[1] + 6), np.float32)
                m = np.zeros((len(ready), self.window), np.float32)
                for i, tid in enumerate(ready):
                    buf = self.buffers[tid]
                    n = len(buf.feats)
                    x[i, self.window - n :] = np.stack(buf.feats)
                    m[i, self.window - n :] = 1.0
                t2 = time.perf_counter()
                res = self.temporal_req.infer({0: x, 1: m})
                type_logits, light_logit = res[0], res[1]
                pt = np.exp(type_logits - type_logits.max(1, keepdims=True))
                pt /= pt.sum(1, keepdims=True)
                pl = 1.0 / (1.0 + np.exp(-light_logit.reshape(-1)))
                for i, tid in enumerate(ready):
                    buf = self.buffers[tid]
                    buf.p_emergency, buf.p_light = float(1.0 - pt[i, CIVILIAN]), float(pl[i])
                    buf.assessed = True
                    buf.updates += 1
                    buf.score = buf.p_emergency * buf.p_light
                    em = pt[i].copy()
                    em[CIVILIAN] = -1
                    buf.vehicle_type = int(em.argmax())
                    self._update_alarms(buf)
                self.timings["decision"] = time.perf_counter() - t2
        out = []
        self.track_debug = {}
        for t in tracks:
            buf = self.buffers.get(t.track_id)
            if buf is not None:
                self.track_debug[t.track_id] = {
                    "box": t.box, "det_conf": t.score, "type": VEHICLE_TYPES[buf.vehicle_type] if buf.combined.active else None,
                    "type_conf": buf.score, "score": buf.score, "level": buf.trace[-1] if buf.trace else 0.0,
                    "color": None, "transitions": 0, "flashing": buf.score >= self.cfg.threshold, "alternating": False, "active": buf.combined.active,
                    # Two independent assessments (shown separately by the GUI).
                    "assessed": buf.assessed, "emergency_type": VEHICLE_TYPES[buf.vehicle_type],
                    "emergency_prob": buf.p_emergency, "light_prob": buf.p_light, "updates": buf.updates,
                    "emergency_vehicle_detected": buf.emergency.active,
                    "warning_lights_detected": buf.warning_lights.active,
                }
            if buf is None or not buf.combined.active:
                continue
            rect = expand_box(t.box, size)
            bar = self._lamp_box(frame, t)
            if bar is None and len(buf.flash) >= 3:
                grid = flicker_mask(list(buf.flash))
                roof = grid.copy()
                roof[ROOF_ROWS:] = 0  # light bars sit on the roof; lower rows are mostly paint
                bar = hull_box(roof if roof.any() else grid, rect)
            out.append(
                Detection(
                    box_2d=clip_box(t.box, size[1], size[0]),
                    confidence=buf.score,
                    lightbar_box_2d=clip_box(bar, size[1], size[0]) if bar else None,
                    vehicle_type=VEHICLE_TYPES[buf.vehicle_type],
                    track_id=t.track_id,
                    flash_trace=tuple(buf.trace),
                )
            )
        return out


class CascadeDetector(_BaseEdgeDetector):
    """Variant B: photometric cascade + logistic regression + hysteresis."""

    name = "B"

    def __init__(self, cfg: EdgeConfig, use_prior: bool = True, fusion: bool = False, app_every: int = 10, hysteresis: HysteresisConfig | None = None) -> None:
        """Load the calibrated logistic models and, optionally, DINOv2-S."""
        super().__init__(cfg)
        params = json.loads((cfg.models_dir / "cascade_model.json").read_text())
        self.pca_mean = np.asarray(params["pca"]["mean"], np.float32)
        self.pca_comp = np.asarray(params["pca"]["components"], np.float32)
        self.models = {k: LogisticModel.from_dict(params[k]) for k in ("light", "prior", "fusion")}
        self.use_prior, self.fusion, self.app_every = use_prior or fusion, fusion, app_every
        self.hyst = hysteresis or HysteresisConfig(on_threshold=cfg.threshold)
        self.dino = None
        if self.use_prior:
            self.dino, self.dino_device = compile_with_fallback(cfg.models_dir / "dinov2_small.xml", cfg.embed_device)
            self.dino_req = self.dino.create_infer_request()
        self._new_decider()

    def _new_decider(self) -> None:
        """Create a fresh per-video decision state."""
        self.decider = CascadeDecider(
            self.models["light"],
            self.models["prior"] if self.use_prior and not self.fusion else None,
            self.hyst,
            fusion_model=self.models["fusion"] if self.fusion else None,
        )

    def start_video(self, fps: float) -> None:
        """Reset tracker and decision state."""
        super().start_video(fps)
        self._new_decider()

    def _appearance(self, crops: list[np.ndarray]) -> np.ndarray:
        """DINOv2-S CLS -> L2 normalisation -> PCA-32."""
        out = []
        for crop in crops:
            self.dino_req.infer({0: letterbox_batch([crop], 224)})
            v = self.dino_req.get_output_tensor(0).data[0].astype(np.float32)
            out.append(v / (np.linalg.norm(v) + 1e-6))
        emb = np.stack(out)
        return (emb - self.pca_mean) @ self.pca_comp.T

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Process one BGR frame and return active emergency vehicles."""
        index = self.frame_index
        tracks = self._tracks(frame)
        size = frame.shape[:2]
        self.decider.drop({t.track_id for t in tracks})
        if self.dino is not None:
            due = [t for t in tracks if (index + t.track_id) % self.app_every == 0 or t.track_id not in self.decider.tracks]
            if due:
                rects = [expand_box(t.box, size) for t in due]
                ta = time.perf_counter()
                app = self._appearance([frame[r[1] : r[3], r[0] : r[2]] for r in rects])
                self.timings["type"] = time.perf_counter() - ta
                for t, a in zip(due, app):
                    self.decider.set_prior(t.track_id, a)
        out = []
        self.track_debug = {}
        t0 = time.perf_counter()
        for t in tracks:
            active, prob, bar = self.decider.update(t.track_id, frame, t.box, self.fps)
            st = self.decider.tracks[t.track_id]
            self.track_debug[t.track_id] = {
                "box": t.box, "det_conf": t.score, "type": "emergency" if active else None, "type_conf": st.prior + 0.5,
                "score": prob, "level": st.flash_history[-1] if st.flash_history else 0.0, "color": None,
                "transitions": 0, "flashing": prob >= self.hyst.on_threshold, "alternating": False, "active": active,
            }
            if not active:
                continue
            bar = self._lamp_box(frame, t) or bar
            out.append(
                Detection(
                    box_2d=clip_box(t.box, size[1], size[0]),
                    confidence=prob,
                    lightbar_box_2d=clip_box(bar, size[1], size[0]) if bar else None,
                    track_id=t.track_id,
                    flash_trace=tuple(st.flash_history),
                )
            )
        self.timings["flash"] = time.perf_counter() - t0
        return out


def build_detector(variant: str, cfg: EdgeConfig, **kwargs):
    """Create the detector of the given variant (``A``, ``B``, ``B-fusion`` or ``B-noprior``)."""
    if variant == "A":
        return EmbeddingTemporalDetector(cfg)
    if variant == "B":
        return CascadeDetector(cfg, use_prior=True, **kwargs)
    if variant == "B-fusion":
        return CascadeDetector(cfg, fusion=True, **kwargs)
    if variant == "B-noprior":
        return CascadeDetector(cfg, use_prior=False, **kwargs)
    raise ValueError(f"unknown variant {variant}")
