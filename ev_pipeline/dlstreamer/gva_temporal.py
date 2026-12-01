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

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..decider import TemporalDecisionConfig, TrackTemporalDecider, expand_box
from ..detection import FrameResult
from ..fps import FpsMeter
from ..metadata import JsonMetadataWriter
from ..ov_runtime import compile_with_fallback
from ..variants import EdgeConfig, letterbox_batch

ALLOWED_ROI_LABELS: frozenset[str] = frozenset({"", "vehicle", "car", "motorcycle", "bus", "truck"})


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
        json_out: str = "",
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
            )
        )
        self.decider.reset(float(fps))
        self.models_dir = edge_cfg.models_dir
        self.embed_device = embed_device
        self.embed_batch = edge_cfg.embed_batch
        self._fallback_embed_req = None
        self._embed_size = 160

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

    def _ensure_fallback_embedder(self) -> None:
        """Lazily compile ``student_int8.xml`` only if upstream ``gvaclassify`` omitted a tensor."""
        if self._fallback_embed_req is not None:
            return
        compiled, _ = compile_with_fallback(self.models_dir / "student_int8.xml", self.embed_device)
        self._fallback_embed_req = compiled.create_infer_request()
        self._embed_size = int(compiled.input(0).get_partial_shape()[2].get_length())

    def _embed_fallback(self, crops: list[np.ndarray]) -> np.ndarray:
        """Compute 128-D embeddings locally when not attached by ``gvaclassify``."""
        self._ensure_fallback_embedder()
        out = []
        b = self.embed_batch
        for i in range(0, len(crops), b):
            chunk = crops[i : i + b]
            self._fallback_embed_req.infer({0: letterbox_batch(chunk, self._embed_size, b)})
            out.append(self._fallback_embed_req.get_output_tensor(0).data[: len(chunk)].copy())
        return np.concatenate(out) if out else np.zeros((0, 128), dtype=np.float32)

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
    def _frame_dimensions(frame: Any) -> tuple[int, int]:
        """Resolve ``(height, width)`` from ``gstgva.VideoFrame.video_info()`` without mapping pixels."""
        if hasattr(frame, "video_info"):
            info = frame.video_info()
            return int(info.height), int(info.width)
        arr = frame.data()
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

        # IMPORTANT for Zero-Copy (VASurface): never call frame.data() on unsampled frames
        # or when no vehicles are present.
        if sampled and tracks:
            need_pixels = self.hsv_flash
            embs: list[np.ndarray | None] = []
            for tid, _, _ in tracks:
                emb = self._extract_tensor_embedding(roi_by_tid[tid])
                if emb is None:
                    need_pixels = True
                embs.append(emb)

            pixels = frame.data() if need_pixels else None
            crops: list[np.ndarray] = []
            if pixels is not None:
                # Handle BGRA/BGRX 4-channel VA-API surfaces transparently.
                bgr = pixels[..., :3] if pixels.ndim == 3 and pixels.shape[2] >= 3 else pixels
                for _, box, _ in tracks:
                    r = expand_box(box, size)
                    crops.append(bgr[r[1] : r[3], r[0] : r[2]])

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
        active_by_tid = {d.track_id: d for d in detections if d.track_id is not None}

        for tid, roi in roi_by_tid.items():
            det = active_by_tid.get(tid)
            if det is not None and hasattr(roi, "set_label"):
                roi.set_label(f"EMERGENCY:{det.vehicle_type} {det.confidence:.2f}")

        result = FrameResult(
            frame_index=idx,
            timestamp_ms=idx * 1000.0 / self.fps,
            vehicles=detections,
            pipeline_fps=self.meter.current,
        )
        self.emergency_frames += int(result.emergency_active)
        payload = result.to_dict()
        payload["stream_id"] = self.stream_id
        if hasattr(frame, "add_message"):
            frame.add_message(json.dumps(payload, separators=(",", ":")))
        if self.writer is not None:
            self.writer.write(result)
        return True

    def close(self) -> None:
        """Flush and close the optional JSON metadata writer."""
        if self.writer is not None:
            self.writer.close(
                {
                    "frames": self.frame_index,
                    "average_pipeline_fps": round(self.meter.average, 2),
                    "emergency_frames": self.emergency_frames,
                    "interrupted": False,
                }
            )
            self.writer = None
