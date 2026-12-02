"""OpenVINO runtime helpers: device fallback, PrePostProcessor, dynamic batching and YOLO11n."""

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
_IMAGENET_MEAN_255 = [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0]
_IMAGENET_STD_255 = [0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0]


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


def _candidate_devices(devices: str) -> list[str]:
    """Return requested device names filtered against available OpenVINO devices."""
    available = set(core().available_devices)
    out = []
    for dev in [d.strip() for d in devices.split(",") if d.strip()]:
        if dev in available or any(a.startswith(dev) for a in available):
            out.append(dev)
    return out


def compile_with_fallback(
    model_path: str | Path,
    devices: str,
    config: dict | None = None,
) -> tuple[ov.CompiledModel, str]:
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
    """YOLO11n (OpenVINO IR, INT8) vehicle detector with embedded PrePostProcessor and NMS."""

    def __init__(
        self,
        model_path: str | Path,
        devices: str = "NPU,GPU,CPU",
        imgsz: int = 640,
        conf: float = 0.2,
        iou: float = 0.5,
        classes: tuple[int, ...] = COCO_VEHICLE_CLASSES,
    ) -> None:
        """Compile the detector model; embed BGR u8 -> RGB f32 preprocessing when supported."""
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self._use_ppp = False
        self.compiled, self.device = self._compile(model_path, devices)
        self.request = self.compiled.create_infer_request()
        self.async_queue = ov.AsyncInferQueue(self.compiled, jobs=2)
        n_classes = int(self.compiled.output(0).get_partial_shape()[1].get_length()) - 4
        # A fine-tuned single-class ("vehicle") detector has one score row: keep it.
        self.classes = np.array((0,) if n_classes == 1 else classes)
        self._canvas = np.full((1, imgsz, imgsz, 3), 114, dtype=np.uint8)
        self._last_geom: tuple[int, int, int, int] | None = None

    def _compile(self, model_path: str | Path, devices: str) -> tuple[ov.CompiledModel, str]:
        """Try compiling with fused BGR uint8 PrePostProcessor first, falling back to float32."""
        c = core()
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        for device in _candidate_devices(devices):
            try:
                model = c.read_model(str(model_path))
                if model.input(0).get_element_type() == ov.Type.f32:
                    ppp = ov.preprocess.PrePostProcessor(model)
                    ppp.input(0).tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(
                        ov.preprocess.ColorFormat.BGR
                    )
                    ppp.input(0).preprocess().convert_color(ov.preprocess.ColorFormat.RGB).convert_element_type(
                        ov.Type.f32
                    ).scale(255.0)
                    ppp.input(0).model().set_layout(ov.Layout("NCHW"))
                    model = ppp.build()
                    compiled = c.compile_model(model, device, cfg)
                    self._use_ppp = True
                    log.info("Compiled %s on %s (fused u8 PrePostProcessor)", Path(model_path).name, device)
                    return compiled, device
            except RuntimeError:
                pass
        return compile_with_fallback(model_path, devices, cfg)

    def _letterbox_u8(self, frame: np.ndarray, out_buf: np.ndarray | None = None) -> tuple[np.ndarray, float, int, int]:
        """Resize ``frame`` directly into a ``(1, imgsz, imgsz, 3)`` uint8 buffer."""
        h, w = frame.shape[:2]
        s = self.imgsz / max(h, w)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        px, py = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        if out_buf is None:
            geom = (nw, nh, px, py)
            if geom != self._last_geom:
                self._canvas.fill(114)
                self._last_geom = geom
            buf = self._canvas
        else:
            out_buf.fill(114)
            buf = out_buf
        cv2.resize(frame, (nw, nh), dst=buf[0, py : py + nh, px : px + nw], interpolation=cv2.INTER_LINEAR)
        return buf, s, px, py

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Letterbox the frame and return either ``NHWC uint8`` (PPP) or ``NCHW float32``."""
        buf, s, px, py = self._letterbox_u8(frame)
        if self._use_ppp:
            return buf, s, px, py
        blob = buf[0, ..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob), s, px, py

    def _decode_output(
        self,
        out: np.ndarray,
        transform: tuple[float, int, int, tuple[int, int]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode raw ``(4 + C, N)`` YOLO predictions and run NMS."""
        s, px, py, (h, w) = transform
        scores_all = out[4:][self.classes]
        scores = scores_all[0] if scores_all.shape[0] == 1 else scores_all.max(0)
        keep = scores >= self.conf
        if not keep.any():
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        sub = out[:4, keep]
        scores = scores[keep]
        cx, cy, bw, bh = sub[0], sub[1], sub[2], sub[3]
        x1 = np.clip((cx - bw * 0.5 - px) / s, 0.0, w - 1.0)
        y1 = np.clip((cy - bh * 0.5 - py) / s, 0.0, h - 1.0)
        x2 = np.clip((cx + bw * 0.5 - px) / s, 0.0, w - 1.0)
        y2 = np.clip((cy + bh * 0.5 - py) / s, 0.0, h - 1.0)
        xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.iou)
        if len(idx) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        idx_arr = np.asarray(idx, dtype=int).reshape(-1)
        boxes = np.stack([x1[idx_arr], y1[idx_arr], x2[idx_arr], y2[idx_arr]], axis=1)
        return boxes.astype(np.float32), scores[idx_arr].astype(np.float32)

    def start(self, frame: np.ndarray) -> tuple[float, int, int, tuple[int, int]]:
        """Start asynchronous inference; call :meth:`wait` to collect the result."""
        blob, s, px, py = self._preprocess(frame)
        self.request.start_async({0: blob})
        return s, px, py, frame.shape[:2]

    def wait(self, transform: tuple[float, int, int, tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """Wait for the running inference and return ``(boxes_xyxy, scores)`` in pixels."""
        self.request.wait()
        out = self.request.get_output_tensor(0).data[0]
        return self._decode_output(out, transform)

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Synchronous detection."""
        blob, s, px, py = self._preprocess(frame)
        out = self.request.infer({0: blob})[0][0]
        return self._decode_output(out, (s, px, py, frame.shape[:2]))


class StudentEmbedder:
    """OpenVINO crop embedder with dynamic batching (CPU) and static batch chunks (GPU, NPU).

    On CPU the IR graph is reshaped to ``[1..max_batch, 3, H, W]`` with an
    embedded ``uint8 BGR -> float32 RGB`` ImageNet PrePostProcessor, avoiding
    both zero-padding to ``static_batch`` when few vehicles are visible and
    Python float32 array allocations. GPU and NPU use static batch chunks: on
    the iGPU the first inference of every new batch size took 2.5-3.4 s (the
    live view froze whenever the number of vehicles changed), static batch 8
    costs ~20 ms.
    """

    def __init__(
        self,
        model_path: str | Path,
        devices: str = "NPU,GPU,CPU",
        static_batch: int = 8,
        max_batch: int = 16,
    ) -> None:
        """Compile the student embedding model with the fastest supported layout."""
        self.static_batch = static_batch
        self.max_batch = max_batch
        self.dynamic = False
        self.use_ppp = False
        self.compiled, self.device, self.size, self.embed_dim = self._compile(model_path, devices)
        self.request = self.compiled.create_infer_request()
        self._u8_buf = np.full((max(static_batch, max_batch), self.size, self.size, 3), 114, dtype=np.uint8)

    def _add_ppp(self, model: ov.Model) -> ov.Model:
        """Attach BGR uint8 NHWC -> RGB ImageNet-normalised float32 NCHW preprocessing."""
        ppp = ov.preprocess.PrePostProcessor(model)
        ppp.input(0).tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(
            ov.preprocess.ColorFormat.BGR
        )
        ppp.input(0).preprocess().convert_color(ov.preprocess.ColorFormat.RGB).convert_element_type(
            ov.Type.f32
        ).mean(_IMAGENET_MEAN_255).scale(_IMAGENET_STD_255)
        ppp.input(0).model().set_layout(ov.Layout("NCHW"))
        return ppp.build()

    def _compile(self, model_path: str | Path, devices: str) -> tuple[ov.CompiledModel, str, int, int]:
        """Compile with dynamic batch + PPP where accepted, otherwise static batch."""
        c = core()
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        raw_shape = c.read_model(str(model_path)).input(0).get_partial_shape()
        size = int(raw_shape[2].get_length())
        for device in _candidate_devices(devices):
            # Only the CPU handles dynamic batching without recompiling per batch size.
            try_dynamic = device.startswith("CPU")
            if try_dynamic:
                try:
                    m = c.read_model(str(model_path))
                    m.reshape({0: ov.PartialShape([ov.Dimension(1, self.max_batch), 3, size, size])})
                    m = self._add_ppp(m)
                    compiled = c.compile_model(m, device, cfg)
                    self.dynamic = True
                    self.use_ppp = True
                    dim = int(compiled.output(0).get_partial_shape()[1].get_length())
                    log.info("Compiled %s on %s (dynamic 1..%d + u8 PPP)", Path(model_path).name, device, self.max_batch)
                    return compiled, device, size, dim
                except RuntimeError:
                    pass
            try:
                m = c.read_model(str(model_path))
                m = self._add_ppp(m)
                compiled = c.compile_model(m, device, cfg)
                self.dynamic = False
                self.use_ppp = True
                dim = int(compiled.output(0).get_partial_shape()[1].get_length())
                log.info("Compiled %s on %s (static batch + u8 PPP)", Path(model_path).name, device)
                return compiled, device, size, dim
            except RuntimeError:
                pass
        compiled, device = compile_with_fallback(model_path, devices, cfg)
        dim = int(compiled.output(0).get_partial_shape()[1].get_length())
        return compiled, device, size, dim

    def _letterbox_into(self, crops: list[np.ndarray], batch_n: int) -> np.ndarray:
        """Letterbox ``crops`` into ``self._u8_buf[:batch_n]`` (BGR uint8 NHWC)."""
        buf = self._u8_buf[:batch_n]
        buf.fill(114)
        size = self.size
        for i, crop in enumerate(crops):
            h, w = crop.shape[:2]
            s = size / max(h, w)
            nw, nh = max(1, round(w * s)), max(1, round(h * s))
            px, py = (size - nw) // 2, (size - nh) // 2
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
            cv2.resize(crop, (nw, nh), dst=buf[i, py : py + nh, px : px + nw], interpolation=interp)
        return buf

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return ``(len(crops), embed_dim)`` L2-normalised embeddings."""
        if not crops:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        out = []
        chunk_max = self.max_batch if self.dynamic else self.static_batch
        mean = np.array(_IMAGENET_MEAN_255, dtype=np.float32)
        std = np.array(_IMAGENET_STD_255, dtype=np.float32)
        for i in range(0, len(crops), chunk_max):
            chunk = crops[i : i + chunk_max]
            run_n = len(chunk) if self.dynamic else self.static_batch
            u8 = self._letterbox_into(chunk, run_n)
            if self.use_ppp:
                res = self.request.infer({0: u8})[0]
            else:
                f32 = ((u8[..., ::-1].astype(np.float32) - mean) / std).transpose(0, 3, 1, 2)
                res = self.request.infer({0: np.ascontiguousarray(f32)})[0]
            out.append(res[: len(chunk)].copy())
        return out[0] if len(out) == 1 else np.concatenate(out, axis=0)
