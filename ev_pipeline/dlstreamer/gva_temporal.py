"""``gvapython`` element bridging Intel DL Streamer metadata to :class:`TrackTemporalDecider`.

Upstream GStreamer elements perform hardware-accelerated decoding, primary
detection (``gvadetect`` with ``yolo11n_vehicle_ft.xml``), C++ tracking
(``gvatrack``) and batched crop embedding on NPU/GPU (``gvaclassify`` with
``student_int8.xml``). This module reads the attached ``RegionOfInterest``
objects and 128-D embedding tensors, samples HSV flash features on roof/grille
ROIs at ``sample_fps``, runs the shared 16-frame OpenVINO TCN/GRU model with
asymmetric hysteresis, updates ``gvawatermark`` labels and emits LAmki JSON
records (both to ``JsonMetadataWriter`` and as ``GstGVAMeta`` messages for
``gvametapublish`` -> file / MQTT / Kafka).
"""

from __future__ import annotations

import atexit
import contextlib
import json
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

# Absolute imports: gvapython loads this file by path, outside its package.
from ev_pipeline.decider import TemporalDecisionConfig, TrackTemporalDecider, expand_box
from ev_pipeline.detection import FrameResult
from ev_pipeline.fps import FpsMeter
from ev_pipeline.gui_backend import track_states, visible_track_ids
from ev_pipeline.metadata import JsonMetadataWriter
from ev_pipeline.ov_runtime import StudentEmbedder
from ev_pipeline.variants import EdgeConfig

ALLOWED_ROI_LABELS: frozenset[str] = frozenset({"", "vehicle", "car", "motorcycle", "bus", "truck"})
LIGHTBAR_LABEL = ""  # unlabeled box: its text would cover the vehicle label just above


class GvaTemporalDecider:
    """Stateful ``gvapython`` callback class (``process_frame(frame) -> bool``)."""

    def __init__(
        self,
        models_dir: str = "models",
        temporal: str = EdgeConfig.temporal,
        temporal_device: str = "CPU",
        embed_device: str = "CPU",
        threshold: float | None = None,
        sample_fps: float = 15.0,
        fps: float = 30.0,
        min_box: int = 16,
        max_tracks: int = 16,
        buffer_ttl_s: float = 1.0,
        hsv_flash: bool = True,
        preload_embedder: bool = False,
        flicker_gate: float = 0.0,
        json_out: str = "",
        tracks_out: str = "",
        stream_id: str = "cam0",
    ) -> None:
        """Initialise the shared temporal decision engine from ``gvapython`` ``kwarg``."""
        extra = {} if threshold is None or threshold <= 0 else {"threshold": float(threshold)}
        edge_cfg = EdgeConfig(
            temporal=temporal,
            models_dir=Path(models_dir),
            temporal_device=temporal_device,
            embed_device=embed_device,
            sample_fps=float(sample_fps),
            buffer_ttl_s=float(buffer_ttl_s),
            **extra,
        )
        self.decider = TrackTemporalDecider(
            TemporalDecisionConfig(
                models_dir=edge_cfg.models_dir,
                temporal=edge_cfg.temporal,
                temporal_device=edge_cfg.temporal_device,
                sample_fps=edge_cfg.sample_fps,
                threshold=edge_cfg.threshold,
                attack=edge_cfg.attack,
                release=edge_cfg.release,
                min_updates=edge_cfg.min_updates,
                min_samples=edge_cfg.min_samples,
                emergency_threshold=edge_cfg.emergency_threshold,
                warning_lights_threshold=edge_cfg.warning_lights_threshold,
                buffer_ttl_s=edge_cfg.buffer_ttl_s,
                flicker_gate=float(flicker_gate),
            )
        )
        self.decider.reset(float(fps))
        self.models_dir = edge_cfg.models_dir
        self.embed_device = embed_device
        self.embed_batch = edge_cfg.embed_batch
        self.max_tracks_cfg = edge_cfg.max_tracks
        self._embedder: StudentEmbedder | None = None

        self.fps = float(fps) if fps > 0 else 30.0
        self.min_box = int(min_box)
        self.max_tracks = int(max_tracks)
        self.hsv_flash = bool(hsv_flash)
        self.stream_id = stream_id
        self.frame_index = 0
        self._next_fallback_id = 100_000
        self._prev_boxes: dict[int, tuple[int, int, int, int]] = {}
        self.meter = FpsMeter()
        self._last_ts = time.perf_counter()
        self.emergency_frames = 0
        self.writer = JsonMetadataWriter(json_out, video={"stream_id": stream_id, "fps": self.fps}) if json_out else None
        # Optional per-frame track states (JSON Lines) for the desktop app's live view.
        self.emergency_threshold = edge_cfg.emergency_threshold
        self.tracks_file = open(tracks_out, "w", encoding="utf-8", buffering=1) if tracks_out else None
        # gvapython has no end-of-stream hook: finish the JSON document when the
        # element is released or, at the latest, when the interpreter exits.
        atexit.register(self.close)
        if preload_embedder:
            # Embeddings come from this element (no gvaclassify): compile the embedder now, not on
            # the first vehicle, so start-up (and the app's warm-up run) covers it too.
            self._ensure_embedder()

    def _ensure_embedder(self) -> StudentEmbedder:
        """Compile the student embedder once (NPU/GPU, OpenVINO compile cache)."""
        if self._embedder is None:
            self._embedder = StudentEmbedder(
                self.models_dir / "student_int8.xml",
                self.embed_device,
                static_batch=self.embed_batch,
                max_batch=max(self.embed_batch, self.max_tracks_cfg),
            )
        return self._embedder

    def _embed_fallback(self, crops: list[np.ndarray]) -> np.ndarray:
        """128-D embeddings of the (expanded) vehicle crops when ``gvaclassify`` attached none.

        This is the default DL Streamer path: it uses the Python backend's
        ``StudentEmbedder`` (same crops, letterbox and NPU/GPU model), so both
        backends feed the TCN identical features.
        """
        return self._ensure_embedder()(crops)

    @staticmethod
    def _roi_box(roi: Any, width: int, height: int) -> tuple[int, int, int, int]:
        """Extract clipped ``(x1, y1, x2, y2)`` pixel coordinates from a ``gstgva`` ROI."""
        rect = roi.rect()
        x1 = int(max(0, min(width - 1, rect.x)))
        y1 = int(max(0, min(height - 1, rect.y)))
        x2 = int(max(0, min(width, rect.x + rect.w)))
        y2 = int(max(0, min(height, rect.y + rect.h)))
        return (x1, y1, x2, y2)

    @staticmethod
    def _extract_tensor_embedding(roi: Any, expected_dim: int = 128) -> np.ndarray | None:
        """Read the L2-normalised 128-D embedding attached to ``roi`` by ``gvaclassify``."""
        for tensor in roi.tensors():
            if hasattr(tensor, "is_detection") and tensor.is_detection():
                continue
            arr = np.asarray(tensor.data(), dtype=np.float32).reshape(-1)
            if arr.size == expected_dim:
                norm = float(np.linalg.norm(arr))
                return arr / norm if norm > 1e-6 and abs(norm - 1.0) > 1e-2 else arr.copy()
        return None

    def _resolve_track_id(self, roi: Any, box: tuple[int, int, int, int]) -> int:
        """Return ``gvatrack`` object_id, or match by IoU when ``object_id`` is unset."""
        oid = roi.object_id() if hasattr(roi, "object_id") else None
        if oid is not None and int(oid) > 0:
            tid = int(oid)
            self._prev_boxes[tid] = box
            return tid
        best_tid, best_iou = None, 0.3
        for tid, prev in self._prev_boxes.items():
            ix = max(0, min(box[2], prev[2]) - max(box[0], prev[0]))
            iy = max(0, min(box[3], prev[3]) - max(box[1], prev[1]))
            inter = ix * iy
            union = max(1, (box[2] - box[0]) * (box[3] - box[1]) + (prev[2] - prev[0]) * (prev[3] - prev[1]) - inter)
            score = inter / union
            if score > best_iou:
                best_tid, best_iou = tid, score
        if best_tid is None:
            best_tid = self._next_fallback_id
            self._next_fallback_id += 1
        self._prev_boxes[best_tid] = box
        return best_tid

    @staticmethod
    @contextlib.contextmanager
    def _mapped(frame: Any) -> Iterator[np.ndarray]:
        """Map the frame's pixels for the duration of the ``with`` block.

        ``gstgva.VideoFrame.data()`` is a context manager that unmaps the buffer
        on exit; plain arrays (as returned by test doubles) are yielded as is.
        """
        data = frame.data()
        if hasattr(data, "__enter__"):
            with data as arr:
                yield arr
        else:
            yield data

    @classmethod
    def _frame_dimensions(cls, frame: Any) -> tuple[int, int]:
        """Resolve ``(height, width)`` from ``gstgva.VideoFrame.video_info()`` without mapping pixels."""
        if hasattr(frame, "video_info"):
            info = frame.video_info()
            return int(info.height), int(info.width)
        with cls._mapped(frame) as arr:
            return int(arr.shape[0]), int(arr.shape[1])

    def process_frame(self, frame: Any) -> bool:
        """Process one ``gstgva.VideoFrame`` buffer in-place and return ``True``."""
        now = time.perf_counter()
        self.meter.update(max(1e-6, now - self._last_ts))
        self._last_ts = now

        idx = self.frame_index
        self.frame_index += 1
        h, w = self._frame_dimensions(frame)
        size = (h, w)

        candidates = []
        for roi in frame.regions():
            label = (roi.label() or "").strip().lower() if hasattr(roi, "label") else ""
            if label not in ALLOWED_ROI_LABELS and not label.startswith("emergency"):
                continue
            box = self._roi_box(roi, w, h)
            bw, bh = box[2] - box[0], box[3] - box[1]
            if min(bw, bh) < self.min_box:
                continue
            conf = float(roi.confidence()) if hasattr(roi, "confidence") else 1.0
            candidates.append((bw * bh, roi, box, conf))

        candidates.sort(key=lambda item: -item[0])
        selected = candidates[: self.max_tracks]

        roi_by_tid: dict[int, Any] = {}
        tracks: list[tuple[int, tuple[int, int, int, int], float]] = []
        for _, roi, box, conf in selected:
            tid = self._resolve_track_id(roi, box)
            roi_by_tid[tid] = roi
            tracks.append((tid, box, conf))

        sampled = self.decider.is_sampled_frame(idx)
        alive = {tid for tid, _, _ in tracks}
        self.decider.prune(alive, idx, sampled)

        # IMPORTANT for Zero-Copy (VAMemory): never call frame.data() on unsampled frames
        # or when no vehicles are present.
        if tracks and self.hsv_flash:
            # Roof flicker grid of every track on every frame (frames are in system memory here;
            # the zero-copy mode keeps them on the GPU and skips it).
            with self._mapped(frame) as pixels:
                bgr = pixels[..., :3] if pixels.ndim == 3 and pixels.shape[2] >= 3 else pixels
                for tid, box, _ in tracks:
                    self.decider.observe_grid(tid, bgr, box, idx, sampled)

        if sampled and tracks:
            need_pixels = self.hsv_flash
            embs: list[np.ndarray | None] = []
            for tid, _, _ in tracks:
                emb = self._extract_tensor_embedding(roi_by_tid[tid])
                if emb is None:
                    need_pixels = True
                embs.append(emb)

            crops: list[np.ndarray] = []
            if need_pixels:
                with self._mapped(frame) as pixels:
                    # Handle BGRA/BGRX 4-channel VA-API surfaces transparently. Crops are
                    # copied because the buffer is unmapped when the block ends.
                    bgr = pixels[..., :3] if pixels.ndim == 3 and pixels.shape[2] >= 3 else pixels
                    for _, box, _ in tracks:
                        r = expand_box(box, size)
                        crops.append(np.ascontiguousarray(bgr[r[1] : r[3], r[0] : r[2]]))

            missing_idx = [i for i, e in enumerate(embs) if e is None]
            if missing_idx and crops:
                fb = self._embed_fallback([crops[i] for i in missing_idx])
                for k, pos in enumerate(missing_idx):
                    embs[pos] = fb[k]

            emb_matrix = np.stack([e if e is not None else np.zeros(128, np.float32) for e in embs])
            if self.hsv_flash and crops:
                flash_out = [self.decider.extract_flash(c, tid) for c, (tid, _, _) in zip(crops, tracks)]
            else:
                zero_f = (np.zeros(self.decider.flash_dim, dtype=np.float32), np.zeros((32, 32), dtype=np.uint8))
                flash_out = [zero_f for _ in tracks]

            self.decider.update_sampled(idx, [tid for tid, _, _ in tracks], emb_matrix, flash_out)

        detections, debug = self.decider.collect_detections(tracks, size)

        self._publish_regions(frame, detections)

        result = FrameResult(
            frame_index=idx,
            timestamp_ms=idx * 1000.0 / self.fps,
            vehicles=detections,
            pipeline_fps=self.meter.current,
            # The two separate alarms, as in the Python backend's report.
            emergency_vehicle_detected=any(t["emergency_vehicle_detected"] for t in debug.values()),
            warning_lights_detected=any(t["warning_lights_detected"] for t in debug.values()),
        )
        self.emergency_frames += int(result.emergency_active)
        payload = result.to_dict()
        payload["stream_id"] = self.stream_id
        if hasattr(frame, "add_message"):
            frame.add_message(json.dumps(payload, separators=(",", ":")))
        if self.writer is not None:
            self.writer.write(result)
            # gst-launch may exit without finalising Python: never keep frames buffered.
            self.writer.flush()
        if self.tracks_file is not None:
            tracks = track_states(debug, visible_track_ids(debug, self.emergency_threshold))
            self.tracks_file.write(json.dumps({"frame_index": idx, "tracks": tracks}, separators=(",", ":")) + "\n")
        return True

    @staticmethod
    def _publish_regions(frame: Any, detections: list) -> None:
        """Add regions for active emergency vehicles (and their light bars).

        gstgva regions have no label setter, so the decision is attached as new
        regions labelled ``EMERGENCY <type>`` / ``lightbar``. The detector's own
        ``vehicle`` regions stay (removing them leaves the GstAnalytics metadata
        inconsistent); ``gvawatermark displ-cfg=hide-roi=vehicle`` hides them.
        """
        if not hasattr(frame, "add_region"):
            return
        for det in detections:
            x1, y1, x2, y2 = (int(v) for v in det.box_2d)
            frame.add_region(x1, y1, max(1, x2 - x1), max(1, y2 - y1), label=f"EMERGENCY {det.vehicle_type or ''}".strip(), confidence=float(det.confidence))
            if det.lightbar_box_2d is not None:
                lx1, ly1, lx2, ly2 = (int(v) for v in det.lightbar_box_2d)
                frame.add_region(lx1, ly1, max(1, lx2 - lx1), max(1, ly2 - ly1), label=LIGHTBAR_LABEL, confidence=float(det.confidence))

    def __del__(self) -> None:
        """Finish the JSON document when gvapython releases the callback object."""
        with contextlib.suppress(Exception):
            self.close()

    def close(self) -> None:
        """Flush and close the optional JSON metadata and track writers (idempotent)."""
        if getattr(self, "tracks_file", None) is not None:
            self.tracks_file.close()
            self.tracks_file = None
        if getattr(self, "writer", None) is not None:
            self.writer.close(
                {
                    "frames": self.frame_index,
                    "average_pipeline_fps": round(self.meter.average, 2),
                    "emergency_frames": self.emergency_frames,
                    "interrupted": False,
                }
            )
            self.writer = None
