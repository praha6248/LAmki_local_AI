"""Run variant A in the desktop app and stream annotated frames and alarm states."""

from __future__ import annotations

import time
from pathlib import Path

from .annotate import annotate_frame
from .detection import FrameResult
from .fps import FpsMeter
from .metadata import JsonMetadataWriter
from .variants import EdgeConfig, EmbeddingTemporalDetector
from .video_io import VideoSink, VideoSource

class GuiPipeline:
    """Process video with the same tcn_lab configuration as the CLI."""

    def __init__(self, models_dir: Path, det_device: str = "CPU", app_device: str = "CPU", detect_every: int = 1) -> None:
        self.detector = EmbeddingTemporalDetector(EdgeConfig(
            models_dir=models_dir, detector_device=f"{det_device},CPU",
            embed_device=f"{app_device},CPU", detect_every=detect_every,
        ))
        self.info = f"YOLO:{self.detector.yolo.device}  model:tcn_lab"

    def process(self, video, out_dir=None, write_video: bool = True, realtime: bool = False, json_path: str | None = "",
                video_path=None, max_frames: int | None = None, prefetch: int = 8, hook=None) -> dict:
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
                    emergency, lights = self.detector.independent_alerts
                    result = FrameResult(index, ts, vehicles, meter.current,
                                         emergency_vehicle_detected=emergency, warning_lights_detected=lights)
                    alerts.append(result.emergency_active)
                    if metadata is not None:
                        metadata.write(result)
                    t_draw = time.perf_counter()
                    visible_tracks = visible_track_ids(self.detector.track_debug, self.detector.cfg.emergency_threshold)
                    boxes = [d for d in vehicles if d.track_id in visible_tracks]
                    raw = frame.copy() if hook is not None else None  # the app draws its own overlay
                    annotate_frame(frame, result, meter.current, meter.average, boxes=boxes)
                    draw = time.perf_counter() - t_draw
                    if sink is not None:
                        sink.write(frame)
                    elapsed = time.perf_counter() - started
                    meter.update(elapsed)
                    if hook is not None:
                        state = self._state(index, ts, info, result, meter, alerts, draw, elapsed, visible_tracks)
                        if not hook(raw, state):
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

    def _state(self, index, ts, info, result, meter, alerts, draw, elapsed, visible_tracks) -> dict:
        """Per-frame state in the format expected by ``src/evd/app.py``."""
        tracks = track_states(getattr(self.detector, "track_debug", {}), visible_tracks)
        first = next((i for i, a in enumerate(alerts) if a), None)
        timings = dict(getattr(self.detector, "timings", {}))
        timings.update({"draw": draw, "total": elapsed})
        return gui_state(index, ts, info.frame_count, info.fps, (info.width, info.height), meter.current, meter.average,
                         result.to_dict(), tracks, timings, first)


def track_states(debug: dict, visible_tracks: set) -> list[dict]:
    """Per-track state of the app (shared by the Python and DL Streamer backends)."""
    tracks = []
    for tid, d in debug.items():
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
            "show_vehicle_box": tid in visible_tracks,
            **({"flicker": round(float(d["flicker"]), 5)} if "flicker" in d else {}),
        })
    return tracks


def visible_track_ids(debug: dict, emergency_threshold: float) -> set:
    """Tracks whose vehicle box the app draws: vehicle alarm on and type score above the threshold."""
    return {tid for tid, t in debug.items() if t["emergency_vehicle_detected"] and t["emergency_prob"] >= emergency_threshold}


def gui_state(index: int, ts_ms: float, total_frames: int, src_fps: float, size: tuple[int, int], fps: float,
              fps_avg: float, record: dict, tracks: list[dict], timings: dict, first_alert_frame: int | None) -> dict:
    """Per-frame state in the format expected by ``src/evd/app.py``."""
    cand = sorted(tracks, key=lambda x: (x["active"], x["score"]), reverse=True)
    top = cand[0] if cand else None
    timings = dict(timings)
    for key in ("detect", "flash", "type", "decision"):
        timings.setdefault(key, 0.0)
    return {
        "frame_index": index, "t_s": round(ts_ms / 1000, 3), "total_frames": total_frames, "src_fps": round(src_fps, 2),
        "size": list(size), "fps": round(fps, 1), "fps_avg": round(fps_avg, 1),
        "emergency_active": record["emergency_active"], "active": record["vehicles"], "tracks": tracks,
        "emergency_vehicle_detected": record.get("emergency_vehicle_detected"),
        "warning_lights_detected": record.get("warning_lights_detected"),
        "wave": {"level": min(1.0, top["level"] * 20) if top else 0.0, "score": top["score"] if top else 0.0,
                 "track": top["id"] if top else None, "color": top["color"] if top else None},
        "timings_ms": {k: round(v * 1000, 2) for k, v in timings.items()},
        "first_alert_s": round(first_alert_frame / src_fps, 2) if first_alert_frame is not None and src_fps else None,
        "record": record,
    }
