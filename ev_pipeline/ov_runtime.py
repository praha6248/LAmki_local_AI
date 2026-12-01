"""OpenVINO runtime helpers: device fallback, compile cache and YOLO11n detector."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

from .edge import COCO_VEHICLE_CLASSES

log = logging.getLogger(__name__)

DEFAULT_CACHE = Path(os.environ.get("EV_OV_CACHE", Path.home() / ".cache" / "ev_pipeline" / "ov_cache"))
_CORE: ov.Core | None = None


def core() -> ov.Core:
    """Return the shared OpenVINO core with model caching enabled.

    ``CACHE_DIR`` matters on NPU: without it every start recompiles the
    model, which takes several seconds.
    """
    global _CORE
    if _CORE is None:
        _CORE = ov.Core()
        DEFAULT_CACHE.mkdir(parents=True, exist_ok=True)
        _CORE.set_property({"CACHE_DIR": str(DEFAULT_CACHE)})
    return _CORE


def compile_with_fallback(model_path: str | Path, devices: str, config: dict | None = None) -> tuple[ov.CompiledModel, str]:
    """Compile on the first device of a ``"NPU,GPU,CPU"`` list that accepts the model."""
    c = core()
    available = set(c.available_devices)
    model = c.read_model(str(model_path))
    errors = []
    for device in [d.strip() for d in devices.split(",") if d.strip()]:
        if device not in available and not any(a.startswith(device) for a in available):
            errors.append(f"{device}: not available")
            continue
        try:
            compiled = c.compile_model(model, device, config or {"PERFORMANCE_HINT": "LATENCY"})
            log.info("Compiled %s on %s", Path(model_path).name, device)
            return compiled, device
        except RuntimeError as exc:  # unsupported operation on this device
            errors.append(f"{device}: {exc}")
    raise RuntimeError(f"Cannot compile {model_path}: " + "; ".join(errors))


class YoloDetector:
    """YOLO11n (OpenVINO IR, INT8) vehicle detector with built-in NMS post-processing."""

    def __init__(
        self,
        model_path: str | Path,
        devices: str = "NPU,GPU,CPU",
        imgsz: int = 640,
        conf: float = 0.2,
        iou: float = 0.5,
        classes: tuple[int, ...] = COCO_VEHICLE_CLASSES,
    ) -> None:
        """Compile the detector model; ``classes`` selects the output classes kept."""
        self.compiled, self.device = compile_with_fallback(model_path, devices)
        self.request = self.compiled.create_infer_request()
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        n_classes = int(self.compiled.output(0).get_partial_shape()[1].get_length()) - 4
        # A fine-tuned single-class ("vehicle") detector has one score row: keep it.
        self.classes = np.array((0,) if n_classes == 1 else classes)

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Letterbox the frame to ``imgsz`` and return the NCHW tensor and the transform."""
        h, w = frame.shape[:2]
        s = self.imgsz / max(h, w)
        nw, nh = round(w * s), round(h * s)
        img = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        px, py = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        img[py : py + nh, px : px + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = img[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob), s, px, py

    def start(self, frame: np.ndarray) -> tuple[float, int, int, tuple[int, int]]:
        """Start asynchronous inference; call :meth:`wait` to collect the result."""
        blob, s, px, py = self._preprocess(frame)
        self.request.start_async({0: blob})
        return s, px, py, frame.shape[:2]

    def wait(self, transform: tuple[float, int, int, tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """Wait for the running inference and return ``(boxes_xyxy, scores)`` in pixels."""
        self.request.wait()
        out = self.request.get_output_tensor(0).data[0]  # (4 + 80, N)
        s, px, py, (h, w) = transform
        scores_all = out[4:][self.classes]
        scores = scores_all.max(0)
        keep = scores >= self.conf
        if not keep.any():
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        cx, cy, bw, bh = out[0, keep], out[1, keep], out[2, keep], out[3, keep]
        scores = scores[keep]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / s).clip(0, w - 1)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / s).clip(0, h - 1)
        xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
        idx = cv2.dnn.NMSBoxes(xywh, scores.tolist(), self.conf, self.iou)
        idx = np.array(idx, dtype=int).reshape(-1)
        return boxes[idx].astype(np.float32), scores[idx].astype(np.float32)

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Synchronous detection."""
        return self.wait(self.start(frame))
