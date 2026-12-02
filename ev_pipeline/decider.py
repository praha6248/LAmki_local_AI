"""Stateful temporal decision core of the Intel DL Streamer backend.

It mirrors the decision logic of
:class:`~ev_pipeline.variants.EmbeddingTemporalDetector` (the Python runtime):
track buffers with occlusion retention (zero-masked gap slots), the temporal
model read from ``models/temporal_<name>.xml`` (window and feature size taken
from the exported model, extended flash features when the model expects
them), a rolling per-track roof brightness baseline, three independent
hysteresis alarms (combined, emergency vehicle, warning lights) and the
flicker-hull light-bar fallback. Changes of that logic must be made in both
places; ``tests/test_dlstreamer.py`` checks the parity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detection import Detection, clip_box
from .edge import EMBED_DIM, WINDOW
from .flash import NUM_EXTENDED_FLASH_FEATURES, NUM_FLASH_FEATURES, FlashAnalyzer
from .flash_legacy import LegacyFlashAnalyzer
from .flicker import _cell_means, grid_roi, heatmap_from_window
from .labels import CIVILIAN, VEHICLE_TYPES
from .ov_runtime import compile_with_fallback

GRID = 32
ROOF_ROWS = 12


def expand_box(box: tuple[int, int, int, int], size: tuple[int, int], margin: float = 0.1) -> tuple[int, int, int, int]:
    """Enlarge a pixel box by ``margin`` on each side and clip it to ``size`` ``(h, w)``."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    h, w = size
    return (
        max(0, int(x1 - bw * margin)),
        max(0, int(y1 - bh * margin)),
        min(w, int(x2 + bw * margin)),
        min(h, int(y2 + bh * margin)),
    )


def flicker_mask(masks: list[np.ndarray], steady_fraction: float = 0.85) -> np.ndarray:
    """Pixels lit in some, but not almost all, frames of the window."""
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
class AlarmState:
    """Hysteresis state for one score on one track."""

    above: int = 0
    below: int = 0
    active: bool = False


@dataclass
class TrackBuffer:
    """Fixed-length sliding window of per-frame features and alarm state for one track."""

    feats: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    masks: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    flash: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    combined: AlarmState = field(default_factory=AlarmState)
    emergency: AlarmState = field(default_factory=AlarmState)
    warning_lights: AlarmState = field(default_factory=AlarmState)
    roof_levels: deque = field(default_factory=lambda: deque(maxlen=20))
    score: float = 0.0
    vehicle_type: int = CIVILIAN
    p_emergency: float = 0.0
    p_light: float = 0.0
    assessed: bool = False
    updates: int = 0
    last_seen: int = 0
    trace: deque = field(default_factory=lambda: deque(maxlen=90))
    # Threshold-free flicker grid of the roof area (flicker.py): one [frame, previous frame] grid
    # per sample and the strongest 1-5 Hz cell energy of the window (the flicker gate's evidence).
    grids: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    prev_grid: np.ndarray | None = None
    flicker: float = 0.0

    @property
    def active(self) -> bool:
        """Combined alarm (emergency vehicle with active warning lights)."""
        return self.combined.active


@dataclass
class TemporalDecisionConfig:
    """Parameters of the shared temporal decision engine."""

    models_dir: Path = Path("models")
    temporal: str = "tcn_lab"
    temporal_device: str = "CPU"
    sample_fps: float = 15.0
    threshold: float = 0.45
    attack: int = 1
    release: int = 12
    min_updates: int = 4
    min_samples: int | None = None  # defaults to half of the exported temporal window
    emergency_threshold: float = 0.85
    warning_lights_threshold: float = 0.55
    buffer_ttl_s: float = 1.0
    # Flicker gate: the combined and the warning-light alarms need real 1-5 Hz flicker above the
    # roof (strongest cell energy of the window). tcn_lab alone also fires on emergency vehicles
    # with the lights off. 0 disables the gate.
    flicker_gate: float = 0.0


class TrackTemporalDecider:
    """Backend-agnostic per-track temporal windowing, OpenVINO TCN/GRU scoring and hysteresis."""

    def __init__(self, cfg: TemporalDecisionConfig) -> None:
        """Compile the temporal OpenVINO model and initialise per-track state."""
        self.cfg = cfg
        model_path = cfg.models_dir / f"temporal_{cfg.temporal}.xml"
        if not model_path.is_file() and cfg.temporal == "tcn_lab":
            model_path = cfg.models_dir / "temporal_tcn.xml"
        self.temporal, self.device = compile_with_fallback(model_path, cfg.temporal_device)
        self.temporal_req = self.temporal.create_infer_request()
        shape = self.temporal.input(0).get_partial_shape()
        self.window = int(shape[1].get_length())
        self.feat_dim = int(shape[2].get_length())
        self.flash_dim = self.feat_dim - EMBED_DIM
        self.flash = FlashAnalyzer(extended=(self.flash_dim == NUM_EXTENDED_FLASH_FEATURES))
        # 6-D models (tcn_lab) were trained on the legacy photometry, as in EmbeddingTemporalDetector
        # (see flash_legacy.py); the new photometry switches their light alarm off.
        self.legacy_flash = LegacyFlashAnalyzer() if self.flash_dim == NUM_FLASH_FEATURES else None
        self.min_samples = max(1, self.window // 2) if cfg.min_samples is None else cfg.min_samples
        if not 1 <= self.min_samples <= self.window:
            raise ValueError(f"min_samples must be between 1 and {self.window}")
        self.fps = 30.0
        self.buffers: dict[int, TrackBuffer] = {}

    def reset(self, fps: float = 30.0) -> None:
        """Clear all track buffers at the start of a stream."""
        self.fps = fps if fps > 0 else 30.0
        self.buffers = {}

    def sample_step(self) -> int:
        """Frame stride matching ``sample_fps``."""
        return max(1, round(self.fps / self.cfg.sample_fps))

    def is_sampled_frame(self, frame_index: int) -> bool:
        """Return True when embeddings and flash features should be sampled on ``frame_index``."""
        return frame_index % self.sample_step() == 0

    def extract_flash(self, crop: np.ndarray, track_id: int | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        """Flash vector, ``GRID x GRID`` accumulation mask and roof median for ``crop``.

        The roof brightness baseline of ``track_id`` (rolling median) is used as
        the reference level, as in the Python runtime.
        """
        if self.legacy_flash is not None:
            feats, mask = self.legacy_flash.analyze(crop)
            roof_med = 0.0  # the rolling roof baseline is not used by the legacy features
        else:
            buf = self.buffers.get(track_id) if track_id is not None else None
            ref = float(np.median(buf.roof_levels)) if buf is not None and buf.roof_levels else None
            feats, mask, roof_med = self.flash.analyze_with_level(crop, ref_value=ref)
        grid = (cv2.resize(mask.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        return feats, grid, roof_med

    def observe_grid(self, track_id: int, frame: np.ndarray, box: tuple[int, int, int, int], frame_index: int, sampled: bool) -> None:
        """Measure the roof flicker grid of a track on every frame (a sample keeps [frame, previous frame])."""
        buf = self.buffers.get(track_id)
        if buf is None:
            buf = self.buffers[track_id] = self._new_buffer(frame_index)
        cur = _cell_means(grid_roi(frame, box))
        if sampled:
            prev = buf.prev_grid if buf.prev_grid is not None else cur
            buf.grids.append(np.concatenate([cur, prev]))
            if len(buf.grids) >= 4:
                energy, _, _ = heatmap_from_window(np.stack(buf.grids), fps=self.cfg.sample_fps)
                buf.flicker = float(energy.max())
        buf.prev_grid = cur

    def _new_buffer(self, frame_index: int) -> TrackBuffer:
        w = self.window
        return TrackBuffer(feats=deque(maxlen=w), masks=deque(maxlen=w), flash=deque(maxlen=w), last_seen=frame_index)

    def _hysteresis(self, st: AlarmState, score: float, threshold: float, ready: bool) -> None:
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

    def _update_alarms(self, buf: TrackBuffer) -> None:
        """Update each alarm from its own evidence (same rules as the Python runtime)."""
        ready = buf.updates >= self.cfg.min_updates
        flickers = self.cfg.flicker_gate <= 0 or buf.flicker >= self.cfg.flicker_gate
        self._hysteresis(buf.combined, buf.score if flickers else 0.0, self.cfg.threshold, ready)
        self._hysteresis(buf.emergency, buf.p_emergency, self.cfg.emergency_threshold, True)
        self._hysteresis(buf.warning_lights, buf.p_light if flickers else 0.0, self.cfg.warning_lights_threshold, ready)

    def prune(self, alive: set[int], frame_index: int, sampled: bool) -> None:
        """Retain occluded tracks up to ``buffer_ttl_s`` and drop expired ones."""
        ttl_frames = max(0, round(self.fps * self.cfg.buffer_ttl_s))
        zero_feat = np.zeros(self.feat_dim, dtype=np.float32)
        for tid in list(self.buffers):
            if tid in alive:
                self.buffers[tid].last_seen = frame_index
                continue
            buf = self.buffers[tid]
            if frame_index - buf.last_seen > ttl_frames:
                del self.buffers[tid]
            elif sampled:
                buf.feats.append(zero_feat)
                buf.masks.append(0.0)

    def update_sampled(
        self,
        frame_index: int,
        track_ids: list[int],
        embeddings: np.ndarray,
        flash_outputs: list[tuple],
    ) -> None:
        """Append sampled features to each track buffer and run batched temporal inference.

        ``flash_outputs`` holds ``(features, grid)`` or ``(features, grid, roof_median)``.
        """
        ready: list[int] = []
        for tid, emb, flash_out in zip(track_ids, embeddings, flash_outputs):
            f_vec, grid = flash_out[0], flash_out[1]
            roof_med = flash_out[2] if len(flash_out) > 2 else 0.0
            if tid not in self.buffers:
                self.buffers[tid] = self._new_buffer(frame_index)
            buf = self.buffers[tid]
            buf.last_seen = frame_index
            if roof_med > 0:
                buf.roof_levels.append(roof_med)
            buf.feats.append(np.concatenate([emb, f_vec]).astype(np.float32))
            buf.masks.append(1.0)
            buf.flash.append(grid)
            buf.trace.append(float(f_vec[:3].sum()))
            if sum(buf.masks) >= self.min_samples:   # valid (non gap-filled) samples
                ready.append(tid)

        if not ready:
            return
        x = np.zeros((len(ready), self.window, self.feat_dim), dtype=np.float32)
        m = np.zeros((len(ready), self.window), dtype=np.float32)
        for i, tid in enumerate(ready):
            buf = self.buffers[tid]
            n = len(buf.feats)
            x[i, self.window - n :] = np.stack(buf.feats)
            m[i, self.window - n :] = np.asarray(buf.masks, dtype=np.float32)
        res = self.temporal_req.infer({0: x, 1: m})
        type_logits, light_logit = res[0], res[1]
        pt = np.exp(type_logits - type_logits.max(1, keepdims=True))
        pt /= pt.sum(1, keepdims=True)
        pl = 1.0 / (1.0 + np.exp(-light_logit.reshape(-1)))
        for i, tid in enumerate(ready):
            buf = self.buffers[tid]
            buf.p_emergency = float(1.0 - pt[i, CIVILIAN])
            buf.p_light = float(pl[i])
            buf.assessed = True
            buf.updates += 1
            buf.score = buf.p_emergency * buf.p_light
            em = pt[i].copy()
            em[CIVILIAN] = -1.0
            buf.vehicle_type = int(em.argmax())
            self._update_alarms(buf)

    def fallback_lightbar_box(self, track_id: int, box: tuple[int, int, int, int], frame_size: tuple[int, int]) -> tuple[int, int, int, int] | None:
        """Compute the convex-hull light-bar box from the accumulated flash grid."""
        buf = self.buffers.get(track_id)
        if buf is None or len(buf.flash) < 3:
            return None
        rect = expand_box(box, frame_size)
        grid = flicker_mask(list(buf.flash))
        roof = grid.copy()
        roof[ROOF_ROWS:] = 0
        return hull_box(roof if roof.any() else grid, rect)

    def collect_detections(
        self,
        tracks: list[tuple[int, tuple[int, int, int, int], float]],
        frame_size: tuple[int, int],
        lamp_boxes: dict[int, tuple[int, int, int, int] | None] | None = None,
    ) -> tuple[list[Detection], dict[int, dict]]:
        """Build active :class:`Detection` records and GUI/debug track state."""
        h, w = frame_size
        detections: list[Detection] = []
        debug: dict[int, dict] = {}
        for tid, box, det_conf in tracks:
            buf = self.buffers.get(tid)
            if buf is None:
                continue
            debug[tid] = {
                "box": box,
                "det_conf": det_conf,
                "type": VEHICLE_TYPES[buf.vehicle_type] if buf.active else None,
                "type_conf": buf.score,
                "score": buf.score,
                "level": buf.trace[-1] if buf.trace else 0.0,
                "color": None,
                "transitions": 0,
                "flashing": buf.score >= self.cfg.threshold,
                "alternating": False,
                "active": buf.active,
                "assessed": buf.assessed,
                "emergency_type": VEHICLE_TYPES[buf.vehicle_type],
                "emergency_prob": buf.p_emergency,
                "light_prob": buf.p_light,
                "updates": buf.updates,
                "emergency_vehicle_detected": buf.emergency.active,
                "warning_lights_detected": buf.warning_lights.active,
                "flicker": buf.flicker,
            }
            if not buf.active:
                continue
            bar = (lamp_boxes or {}).get(tid) or self.fallback_lightbar_box(tid, box, frame_size)
            detections.append(
                Detection(
                    box_2d=clip_box(box, w, h),
                    confidence=buf.score,
                    lightbar_box_2d=clip_box(bar, w, h) if bar else None,
                    vehicle_type=VEHICLE_TYPES[buf.vehicle_type],
                    track_id=tid,
                    flash_trace=tuple(buf.trace),
                )
            )
        return detections, debug
