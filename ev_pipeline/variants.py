"""Variant A: vehicle tracking, visual and flash features, and a two-head TCN."""

from __future__ import annotations

import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .detection import Detection, FlickerHeatmap, clip_box
from .edge import WINDOW
from .flash import NUM_EXTENDED_FLASH_FEATURES, NUM_FLASH_FEATURES, FlashAnalyzer
from .flash_legacy import LegacyFlashAnalyzer
from .flicker import NUM_GRID_FEATURES, TOP_FRACTION, flicker_grid, flicker_stats, heatmap_from_window, mask_heatmap
from .labels import CIVILIAN, VEHICLE_TYPES
from .ov_runtime import StudentEmbedder, YoloDetector, compile_with_fallback

if TYPE_CHECKING:  # ByteTrack pulls in ultralytics/PyTorch; the DL Streamer path does not need it
    from .tracking import Track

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
    return (
        max(0, int(x1 - bw * margin)),
        max(0, int(y1 - bh * margin)),
        min(w, int(x2 + bw * margin)),
        min(h, int(y2 + bh * margin)),
    )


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
        img[py : py + nh, px : px + nw] = cv2.resize(
            crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        )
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
    """Model paths, runtime options, and tuned alarm thresholds for tcn_lab."""

    models_dir: Path = Path("models")
    detector_device: str = "GPU,CPU"
    embed_device: str = "NPU,GPU,CPU"
    temporal_device: str = "CPU"
    detect_every: int = 1
    det_conf: float = 0.2
    threshold: float = 0.45
    attack: int = 1
    release: int = 12
    temporal: str = "tcn_lab"
    sample_fps: float = 15.0
    embed_batch: int = 8
    max_tracks: int = 16
    min_box: int = 16
    lamp_every: int = 3
    lamp_conf: float = 0.25
    detector_model: str = "yolo11n_vehicle_ft_int8_openvino_model/yolo11n_vehicle_ft.xml"
    min_updates: int = 4   # temporal decisions a track needs before it may raise an alarm
    min_samples: int | None = None  # defaults to half of the exported temporal window
    emergency_threshold: float = 0.85
    warning_lights_threshold: float = 0.55
    min_type_prob: float = 0.0  # optional gate on p_emergency before combined decision alarm
    min_light_prob: float = 0.0  # optional gate on p_light: the alarm needs flash evidence on its own, not only a high product
    # Optional second temporal model whose light probability replaces the main model's
    # (composite decision: vehicle type from ``temporal``, flashing from ``light_temporal``).
    # ``temporal="tcn_lab+tcn2d_grid"`` is a shorthand for the same.
    light_temporal: str | None = None
    buffer_ttl_s: float = 1.0  # keep track buffers alive across short ByteTrack occlusions
    # Training-free flash gate: the alarm also needs 1-5 Hz flicker of the roof grid (ev_pipeline.flicker.flicker_stats).
    min_flicker: float = 0.0       # 0 disables the gate
    flicker_stat: str = "intra"   # mean chroma change frame-to-frame per roof cell (best separation on real valid)
    flicker_debug: bool = False    # compute the flicker statistics even with the gate off (tuning)
    handover_iou: float = 0.3  # a new track id overlapping a recently lost one takes over its buffer and alarm (0 disables)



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
    grids: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    feats_light: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    combined: _AlarmState = field(default_factory=_AlarmState)
    emergency: _AlarmState = field(default_factory=_AlarmState)
    warning_lights: _AlarmState = field(default_factory=_AlarmState)
    roof_levels: deque = field(default_factory=lambda: deque(maxlen=20))
    score: float = 0.0
    vehicle_type: int = CIVILIAN
    p_emergency: float = 0.0
    p_light: float = 0.0
    flicker: dict = field(default_factory=dict)
    assessed: bool = False
    updates: int = 0
    last_seen: int = 0
    box: tuple | None = None   # last tracked box, used to hand the buffer over to a new ByteTrack id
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
        from .tracking import VehicleTracker

        self.tracker = VehicleTracker()
        self.timings: dict[str, float] = {}
        self.track_debug: dict[int, dict] = {}
        lamp_path = cfg.models_dir / "lamp_int8_openvino_model" / "best.xml"
        self.lamp = (
            YoloDetector(lamp_path, cfg.detector_device, conf=cfg.lamp_conf, classes=(0,))
            if lamp_path.exists()
            else None
        )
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
                    bx = np.array(
                        [
                            boxes[:, 0].min() + rx1,
                            boxes[:, 1].min() + ry1,
                            boxes[:, 2].max() + rx1,
                            boxes[:, 3].max() + ry1,
                        ],
                        np.float32,
                    )
                    bw = max(1, x2 - x1)
                    rel = (
                        (bx[0] - x1) / bw,
                        (bx[1] - y1) / max(1, bh),
                        (bx[2] - x1) / bw,
                        (bx[3] - y1) / max(1, bh),
                    )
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
        from .tracking import VehicleTracker

        self.tracker = VehicleTracker(frame_rate=fps, detect_every=self.cfg.detect_every, keep_s=max(1.0, self.cfg.buffer_ttl_s))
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


def _box_iou(a, b) -> float:
    """Intersection over union of two ``x1, y1, x2, y2`` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def flicker_cells_box(hm: FlickerHeatmap, rel: float = 0.6) -> tuple[int, int, int, int] | None:
    """Pixel box of the flicker-grid cells whose 1-5 Hz energy is at least ``rel`` of the peak."""
    rows, cols = np.where(hm.energy >= rel)
    if not len(rows):
        return None
    x1, y1, x2, y2 = hm.rect
    nr, nc = hm.energy.shape
    cw, ch = (x2 - x1) / nc, (y2 - y1) / nr
    return (int(x1 + cols.min() * cw), int(y1 + rows.min() * ch), int(x1 + (cols.max() + 1) * cw), int(y1 + (rows.max() + 1) * ch))


class EmbeddingTemporalDetector(_BaseEdgeDetector):
    """Variant A: CNN embedding + flash features + temporal TCN with attention."""

    name = "A"

    def __init__(self, cfg: EdgeConfig) -> None:
        """Compile the embedding (NPU/static batch) and temporal (CPU) models."""
        if not np.isfinite(cfg.sample_fps) or cfg.sample_fps <= 0:
            raise ValueError("sample_fps must be a positive, finite number")
        super().__init__(cfg)
        self.embedder = StudentEmbedder(
            cfg.models_dir / "student_int8.xml",
            cfg.embed_device,
            static_batch=cfg.embed_batch,
            max_batch=max(cfg.embed_batch, cfg.max_tracks),
        )
        self.embed_device = self.embedder.device
        self.embed_size = self.embedder.size
        main_temporal, _, light_temporal = cfg.temporal.partition("+")
        light_temporal = cfg.light_temporal or light_temporal or None
        self.temporal, _ = compile_with_fallback(cfg.models_dir / f"temporal_{main_temporal}.xml", cfg.temporal_device)
        self.temporal_req = self.temporal.create_infer_request()
        # Window length is a property of the exported temporal model.
        t_shape = self.temporal.input(0).get_partial_shape()
        self.window = int(t_shape[1].get_length())
        self.feat_dim = int(t_shape[2].get_length())
        self.flash_dim = self.feat_dim - self.embedder.embed_dim
        self.min_samples = max(1, self.window // 2) if cfg.min_samples is None else cfg.min_samples
        if not 1 <= self.min_samples <= self.window:
            raise ValueError(f"min_samples must be between 1 and {self.window}")
        # Flicker-grid models append NUM_GRID_FEATURES threshold-free values (see flicker.py).
        self.use_grid = self.flash_dim - NUM_GRID_FEATURES in (NUM_FLASH_FEATURES, NUM_EXTENDED_FLASH_FEATURES)
        base_dim = self.flash_dim - (NUM_GRID_FEATURES if self.use_grid else 0)
        extended = base_dim == NUM_EXTENDED_FLASH_FEATURES
        self.flash = FlashAnalyzer(extended=extended)
        # 6-D models without a grid (tcn_lab) were trained on the legacy photometry, see flash_legacy.py
        self.legacy_flash = None if extended or self.use_grid else LegacyFlashAnalyzer()
        self.light_head = self._load_light_head(light_temporal) if light_temporal else None
        self._need_flicker = cfg.min_flicker > 0 or cfg.flicker_debug
        self._prev_frame: np.ndarray | None = None
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.buffers: dict[int, _TrackBuffer] = {}

    def _load_light_head(self, name: str) -> SimpleNamespace:
        """Compile the optional light model and work out its feature layout."""
        model, _ = compile_with_fallback(self.cfg.models_dir / f"temporal_{name}.xml", self.cfg.temporal_device)
        shape = model.input(0).get_partial_shape()
        window, feat_dim = int(shape[1].get_length()), int(shape[2].get_length())
        if window != self.window:
            raise ValueError(f"light model window {window} differs from the main model window {self.window}")
        flash_dim = feat_dim - self.embedder.embed_dim
        use_grid = flash_dim - NUM_GRID_FEATURES in (NUM_FLASH_FEATURES, NUM_EXTENDED_FLASH_FEATURES)
        extended = flash_dim - (NUM_GRID_FEATURES if use_grid else 0) == NUM_EXTENDED_FLASH_FEATURES
        return SimpleNamespace(name=name, req=model.create_infer_request(), feat_dim=feat_dim, use_grid=use_grid,
                               flash=FlashAnalyzer(extended=extended),
                               legacy=None if extended or use_grid else LegacyFlashAnalyzer())

    def _light_feats(self, crop: np.ndarray, ref: float | None, grid: np.ndarray | None) -> tuple[np.ndarray, float]:
        """Flash (and flicker-grid) features of one crop in the light model's layout, plus its roof median."""
        head = self.light_head
        if head.legacy is not None:
            feats, _ = head.legacy.analyze(crop)
            roof_med = 0.0
        else:
            feats, _, roof_med = head.flash.analyze_with_level(crop, ref_value=ref)
        if head.use_grid:
            feats = np.concatenate([feats, grid])
        return feats, roof_med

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
        gated = buf.p_emergency >= self.cfg.min_type_prob and buf.p_light >= self.cfg.min_light_prob
        if self.cfg.min_flicker > 0:
            gated = gated and buf.flicker.get(self.cfg.flicker_stat, 0.0) >= self.cfg.min_flicker
        gated_score = buf.score if gated else 0.0
        self._hysteresis(buf.combined, gated_score, self.cfg.threshold, ready_to_alarm)
        self._hysteresis(buf.emergency, buf.p_emergency, self.cfg.emergency_threshold, True)
        self._hysteresis(buf.warning_lights, buf.p_light, self.cfg.warning_lights_threshold, ready_to_alarm)

    def _new_buffer(self, frame_idx: int = 0) -> _TrackBuffer:
        """Track buffer sized to the temporal window of the loaded model."""
        w = self.window
        return _TrackBuffer(feats=deque(maxlen=w), masks=deque(maxlen=w), flash=deque(maxlen=w), grids=deque(maxlen=w),
                            last_seen=frame_idx)

    def start_video(self, fps: float) -> None:
        """Reset tracker and shared temporal buffers."""
        super().start_video(fps)
        self.buffers = {}
        self.track_debug = {}
        self._prev_frame = None

    def _embed(self, crops: list[np.ndarray]) -> np.ndarray:
        """Embed crops with dynamic batching (CPU/GPU) or static batch chunks (NPU)."""
        return self.embedder(crops)

    def _flash_item(self, item: tuple[np.ndarray, float | None]) -> tuple[np.ndarray, np.ndarray, float]:
        """Flash features, accumulation grid and roof median for one crop."""
        crop, ref = item
        if self.legacy_flash is not None:
            feats, mask = self.legacy_flash.analyze(crop)
            roof_med = 0.0  # the rolling roof baseline is not used by the legacy features
        else:
            feats, mask, roof_med = self.flash.analyze_with_level(crop, ref_value=ref)
        grid = (cv2.resize(mask.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        return feats, grid, roof_med

    def _explain(self, buf: _TrackBuffer, box, rect, size) -> FlickerHeatmap | None:
        """Flicker heatmap of an active alarm: grid cells and frequency (b4 explainability).

        Uses the 1-5 Hz energy of the flicker grid when the model has one,
        otherwise the switching share of the thresholded flash masks over the
        expanded crop (``flicker_mask`` data) with the dominant frequency of the
        track's flash trace.
        """
        try:
            if self.use_grid and len(buf.grids) >= 4:
                energy, freq, _ = heatmap_from_window(np.stack(buf.grids), fps=self.cfg.sample_fps)
                x1, y1, x2, y2 = box
                region = (x1, y1, x2, int(y1 + (y2 - y1) * TOP_FRACTION))
                src = "grid"
            elif len(buf.flash) >= 3:
                energy, freq = mask_heatmap(list(buf.flash), list(buf.trace)[-self.window:], self.cfg.sample_fps)
                region, src = rect, "mask"
            else:
                return None
        except Exception:  # explanation must never break detection
            log.debug("flicker heatmap failed", exc_info=True)
            return None
        peak = float(energy.max())
        if peak <= 0:
            return None
        return FlickerHeatmap(clip_box(region, size[1], size[0]), (energy / peak).astype(np.float32), freq.astype(np.float32), src)

    def _hand_over_lost(self, tracks, alive: set[int]) -> None:
        """Re-key the buffer of a recently lost track to a new track id that appears in the same place.

        ByteTrack sometimes gives the same vehicle a new id after a missed detection; without this the
        new id starts from an empty window and the alarm drops out until ``min_updates`` samples pass.
        """
        if self.cfg.handover_iou <= 0:
            return
        lost = {tid: buf for tid, buf in self.buffers.items() if tid not in alive and buf.box is not None}
        for t in tracks:
            if t.track_id in self.buffers or not lost:
                continue
            best, best_iou = None, self.cfg.handover_iou
            for tid, buf in lost.items():
                ov = _box_iou(buf.box, t.box)
                if ov >= best_iou:
                    best, best_iou = tid, ov
            if best is not None:
                self.buffers[t.track_id] = self.buffers.pop(best)
                if best in self._lamp_cache:
                    self._lamp_cache[t.track_id] = self._lamp_cache.pop(best)
                del lost[best]

    def _prune_and_gap_fill(self, alive: set[int], index: int, sampled: bool) -> None:
        """Drop expired buffers and insert zero-masked gap slots for occluded tracks."""
        ttl_frames = max(0, round(self.fps * self.cfg.buffer_ttl_s))
        zero_feat = np.zeros(self.feat_dim, dtype=np.float32)
        for tid in list(self.buffers):
            if tid in alive:
                continue
            buf = self.buffers[tid]
            if index - buf.last_seen > ttl_frames:
                del self.buffers[tid]
                self._lamp_cache.pop(tid, None)
            elif sampled:
                buf.feats.append(zero_feat)
                buf.masks.append(0.0)
                if self.light_head is not None:
                    buf.feats_light.append(np.zeros(self.light_head.feat_dim, dtype=np.float32))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Process one BGR frame and return active emergency vehicles."""
        index = self.frame_index
        prev_frame, self._prev_frame = self._prev_frame, frame
        tracks = self._tracks(frame)
        size = frame.shape[:2]
        step = max(1, round(self.fps / self.cfg.sample_fps))
        sampled = index % step == 0
        alive = {t.track_id for t in tracks}
        self._hand_over_lost(tracks, alive)
        for t in tracks:
            if t.track_id in self.buffers:
                self.buffers[t.track_id].last_seen = index
                self.buffers[t.track_id].box = tuple(t.box)
        self._prune_and_gap_fill(alive, index, sampled)

        if sampled and tracks:
            rects = [expand_box(t.box, size) for t in tracks]
            crops = [frame[r[1] : r[3], r[0] : r[2]] for r in rects]
            refs = [
                float(np.median(self.buffers[t.track_id].roof_levels))
                if t.track_id in self.buffers and self.buffers[t.track_id].roof_levels
                else None
                for t in tracks
            ]
            # Path A (embedding) and path B (photometric flash on CPU) run concurrently.
            t_f0 = time.perf_counter()
            flash_future = self.pool.submit(lambda items: [self._flash_item(it) for it in items], list(zip(crops, refs)))
            t_e0 = time.perf_counter()
            emb = self._embed(crops)
            self.timings["type"] = time.perf_counter() - t_e0
            flash = flash_future.result()
            grids = None
            if self.use_grid or self._need_flicker or (self.light_head is not None and self.light_head.use_grid):
                grids = [flicker_grid(frame, prev_frame, t.box) for t in tracks]
            if self.use_grid:
                flash = [(np.concatenate([f, g]), grid, rm) for (f, grid, rm), g in zip(flash, grids)]
            light = None
            if self.light_head is not None:
                light = [self._light_feats(c, r, None if grids is None else g)
                         for c, r, g in zip(crops, refs, grids if grids is not None else [None] * len(crops))]
            self.timings["flash"] = max(0.0, time.perf_counter() - t_f0 - self.timings["type"])
            ready = []
            for k, (t, e, (f, grid, roof_med)) in enumerate(zip(tracks, emb, flash)):
                if t.track_id not in self.buffers:
                    self.buffers[t.track_id] = self._new_buffer(index)
                buf = self.buffers[t.track_id]
                buf.last_seen = index
                if light is not None and roof_med <= 0:
                    roof_med = light[k][1]   # legacy main model: roof baseline from the light model's photometry
                if roof_med > 0:
                    buf.roof_levels.append(roof_med)
                buf.feats.append(np.concatenate([e, f]))
                if light is not None:
                    buf.feats_light.append(np.concatenate([e, light[k][0]]).astype(np.float32))
                buf.masks.append(1.0)
                buf.flash.append(grid)
                if self.use_grid:
                    buf.grids.append(f[-NUM_GRID_FEATURES:])
                elif self._need_flicker:
                    buf.grids.append(grids[k])
                buf.trace.append(float(f[:3].sum()))
                if sum(buf.masks) >= self.min_samples:   # valid (non gap-filled) samples
                    ready.append(t.track_id)
            if ready:
                x = np.zeros((len(ready), self.window, self.feat_dim), np.float32)
                m = np.zeros((len(ready), self.window), np.float32)
                for i, tid in enumerate(ready):
                    buf = self.buffers[tid]
                    n = len(buf.feats)
                    x[i, self.window - n :] = np.stack(buf.feats)
                    m[i, self.window - n :] = np.asarray(buf.masks, dtype=np.float32)
                t2 = time.perf_counter()
                res = self.temporal_req.infer({0: x, 1: m})
                type_logits, light_logit = res[0], res[1]
                pt = np.exp(type_logits - type_logits.max(1, keepdims=True))
                pt /= pt.sum(1, keepdims=True)
                pl = 1.0 / (1.0 + np.exp(-light_logit.reshape(-1)))
                if self.light_head is not None:
                    x2 = np.zeros((len(ready), self.window, self.light_head.feat_dim), np.float32)
                    for i, tid in enumerate(ready):
                        feats = self.buffers[tid].feats_light
                        x2[i, self.window - len(feats):] = np.stack(feats)
                    res2 = self.light_head.req.infer({0: x2, 1: m})
                    pl = 1.0 / (1.0 + np.exp(-np.asarray(res2[1]).reshape(-1)))
                for i, tid in enumerate(ready):
                    buf = self.buffers[tid]
                    buf.p_emergency, buf.p_light = float(1.0 - pt[i, CIVILIAN]), float(pl[i])
                    buf.assessed = True
                    buf.updates += 1
                    buf.score = buf.p_emergency * buf.p_light
                    if self._need_flicker:
                        buf.flicker = flicker_stats(np.stack(buf.grids), self.cfg.sample_fps)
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
                    "flicker": buf.flicker,
                }
            if buf is None or not buf.combined.active:
                continue
            rect = expand_box(t.box, size)
            bar = self._lamp_box(frame, t)
            flicker = self._explain(buf, t.box, rect, size)
            if bar is None and flicker is not None and flicker.source == "grid":
                bar = flicker_cells_box(flicker)   # small or unlit-looking beacons: locate them by their 1-5 Hz flicker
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
                    flicker=flicker,
                )
            )
        return out
