"""Run any detector (A-TCN, A-GRU, B, K) behind the ``src.evd`` desktop GUI.

The GUI of branch ``test`` (``src/evd/app.py``) drives a pipeline object with
``process(video, ..., hook=...)`` and reads a per-frame ``state`` dict. This
module provides :class:`GuiPipeline`, which offers the same interface on top
of the common ``start_video`` / ``detect`` detector API, so the GUI can switch
between all methods.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from .annotate import annotate_frame
from .detection import FrameResult
from .fps import FpsMeter
from .metadata import JsonMetadataWriter
from .video_io import VideoSink, VideoSource

METHODS = ("K: rules (evd)", "A: CNN + TCN", "A: CNN + GRU", "B: photometric cascade", "B: cascade + fusion")


def build_method(method: str, models_dir: Path, det_device: str, app_device: str, detect_every: int):
    """Create the detector behind a GUI method name."""
    from .variants import build_detector, tuned_config

    if method.startswith("K"):
        from .evd_adapter import EvdDetector

        return EvdDetector(det_device, app_device, detect_every)
    variant = "A" if method.startswith("A") else ("B-fusion" if "fusion" in method else "B")
    cfg = tuned_config(
        variant,
        "gru" if "GRU" in method else "tcn",
        models_dir=models_dir,
        detector_device=f"{det_device},CPU",
        embed_device=f"{app_device},CPU",
        detect_every=detect_every if variant == "A" else max(detect_every, 3),
    )
    return build_detector(variant, cfg)


class GuiPipeline:
    """``src.evd.main.Pipeline``-compatible wrapper around a common detector."""

    def __init__(self, method: str, models_dir: Path, det_device: str = "CPU", app_device: str = "CPU", detect_every: int = 1) -> None:
        """Load the models of the selected method."""
        self.method = method
        self.detector = build_method(method, models_dir, det_device, app_device, detect_every)
        # Attributes read by the GUI session log.
        self.cfg = SimpleNamespace(detector_model=method, detect_every_n=detect_every, appearance_device=app_device, debug=False)
        self.classifier = SimpleNamespace(backend=method.split(":")[0])
        self.info = f"YOLO:{det_device}  method:{method}"

    def process(self, video, out_dir=None, write_video: bool = True, realtime: bool = False, json_path: str | None = "",
                video_path=None, max_frames: int | None = None, prefetch: int = 8, verbose: bool = True, hook=None) -> dict:
        """Run the detector on one video, write outputs and call ``hook(frame, state)`` per frame."""
        video = Path(video)
        out_dir = Path(out_dir or "output")
        if json_path == "":
            json_path = str(out_dir / f"{video.stem}.jsonl")
        if write_video and video_path is None:
            video_path = out_dir / f"{video.stem}_annotated.mp4"
        meter, alerts, interrupted = FpsMeter(), [], False
        sink = metadata = None
        with VideoSource(video, prefetch=prefetch) as source:
            info = source.info
            self.detector.start_video(info.fps)
            if write_video:
                sink = VideoSink(video_path, info.fps, (info.width, info.height))
            if json_path:
                metadata = JsonMetadataWriter(json_path, video=info.to_dict())
            try:
                started = time.perf_counter()
                for index, frame in enumerate(source):
                    if max_frames is not None and index >= max_frames:
                        break
                    vehicles = self.detector.detect(frame)
                    ts = index * 1000.0 / info.fps
                    emergency, lights = getattr(self.detector, "independent_alerts", (None, None))
                    result = FrameResult(index, ts, vehicles, meter.current,
                                         emergency_vehicle_detected=emergency, warning_lights_detected=lights)
                    alerts.append(result.emergency_active)
                    if metadata is not None:
                        metadata.write(result)
                    t_draw = time.perf_counter()
                    annotate_frame(frame, result, meter.current, meter.average)
                    draw = time.perf_counter() - t_draw
                    if sink is not None:
                        sink.write(frame)
                    elapsed = time.perf_counter() - started
                    meter.update(elapsed)
                    if hook is not None:
                        state = self._state(index, ts, info, result, meter, alerts, draw, elapsed)
                        if not hook(frame, state):
                            interrupted = True
                            break
                    if realtime and elapsed < 1.0 / info.fps:
                        time.sleep(1.0 / info.fps - elapsed)
                    started = time.perf_counter()
            finally:
                summary = {"frames": meter.frames, "average_pipeline_fps": round(meter.average, 2), "emergency_frames": int(sum(alerts)), "interrupted": interrupted}
                if sink is not None:
                    sink.close()
                if metadata is not None:
                    metadata.close(summary)
        n = len(alerts)
        first = next((i for i, a in enumerate(alerts) if a), None)
        return {
            "frames": n, "fps": meter.average, "src_fps": info.fps, "alert_frames": int(sum(alerts)),
            "alert_frac": sum(alerts) / n if n else 0.0, "first_alert_s": first / info.fps if first is not None else None,
            "video": str(video_path) if write_video else None, "json": json_path, "interrupted": interrupted,
        }

    def _state(self, index, ts, info, result, meter, alerts, draw, elapsed) -> dict:
        """Per-frame state in the format expected by ``src/evd/app.py``."""
        dbg = getattr(self.detector, "track_debug", {})
        tracks = []
        for tid, d in dbg.items():
            tracks.append({
                "id": tid, "box": [int(v) for v in d["box"]], "det_conf": round(float(d["det_conf"]), 2),
                "type": d["type"], "type_conf": round(float(d["type_conf"]), 2), "color": d["color"],
                "transitions": d["transitions"], "score": round(float(d["score"]), 2), "level": round(float(d["level"]), 3),
                "flashing": bool(d["flashing"]), "alternating": bool(d["alternating"]), "active": bool(d["active"]),
                "assessed": bool(d.get("assessed", d["type"] is not None)),
                "emergency_type": d.get("emergency_type", d["type"]),
                "emergency_prob": round(float(d.get("emergency_prob", d["type_conf"] if d["type"] else 0.0)), 3),
                "light_prob": round(float(d.get("light_prob", d["score"])), 3),
                "emergency_vehicle_detected": d.get("emergency_vehicle_detected"),
                "warning_lights_detected": d.get("warning_lights_detected"),
            })
        cand = sorted(tracks, key=lambda x: (x["active"], x["score"]), reverse=True)
        top = cand[0] if cand else None
        first = next((i for i, a in enumerate(alerts) if a), None)
        timings = dict(getattr(self.detector, "timings", {}))
        timings.update({"draw": draw, "total": elapsed})
        for key in ("detect", "flash", "type", "decision"):
            timings.setdefault(key, 0.0)
        record = result.to_dict()
        return {
            "frame_index": index, "t_s": round(ts / 1000, 3), "total_frames": info.frame_count, "src_fps": round(info.fps, 2),
            "size": [info.width, info.height], "fps": round(meter.current, 1), "fps_avg": round(meter.average, 1),
            "emergency_active": result.emergency_active, "active": record["vehicles"], "tracks": tracks,
            "emergency_vehicle_detected": result.emergency_vehicle_detected,
            "warning_lights_detected": result.warning_lights_detected,
            "wave": {"level": min(1.0, top["level"] * 20) if top else 0.0, "score": top["score"] if top else 0.0,
                     "track": top["id"] if top else None, "color": top["color"] if top else None},
            "timings_ms": {k: round(v * 1000, 2) for k, v in timings.items()},
            "first_alert_s": round(first / info.fps, 2) if first is not None else None,
            "record": record,
        }
