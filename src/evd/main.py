"""Command-line pipeline: MP4 -> annotated MP4 + per-frame JSON (no window; the GUI is src.evd.app).

    python -m src.evd.main path/to/video.mp4 [--json out.jsonl] [--realtime]
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from . import devices
from .annotate import annotate_frame
from .appearance import TypeClassifier
from .config import Config, load_config
from .decision import DecisionEngine
from .detector import VehicleDetector
from .flash import FlashAnalyzer
from .fps import FpsMeter
from .output_json import STDOUT, JsonMetadataWriter, frame_record
from .video_io import VideoSink, VideoSource

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("evd")


class Pipeline:
    """Models are loaded once; process() can be called for many files."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.detector = VehicleDetector(cfg, ROOT)
        self.classifier = TypeClassifier(cfg, ROOT)
        det_dev = devices.pick(cfg.detector_device) if self.detector.device != "cpu" else "CPU"
        self.info = f"YOLO:{det_dev}  type:{self.classifier.backend}"

    def process(self, video, out_dir=None, write_video: bool = True, realtime: bool = False,
                json_path: str | None = "", video_path=None, max_frames: int | None = None,
                prefetch: int = 8, verbose: bool = True, hook=None) -> dict:
        """Run the pipeline on one video.

        hook(annotated_frame_bgr, state) -> bool is called after every frame (GUI); returning False stops.
        """
        cfg = self.cfg
        video = Path(video)
        out_dir = Path(out_dir or ROOT / "output")
        if json_path == "":
            json_path = str(out_dir / f"{video.stem}.jsonl")
        if write_video and video_path is None:
            video_path = out_dir / f"{video.stem}_annotated.mp4"

        meter = FpsMeter()
        sink = metadata = None
        alerts: list[bool] = []
        interrupted = False

        with VideoSource(video, prefetch=prefetch) as source:
            info = source.info
            if verbose:
                log.info("Input %s: %dx%d @ %.2f FPS, %d frames | %s",
                         info.path, info.width, info.height, info.fps, info.frame_count, self.info)
            frame_period = 1.0 / info.fps

            self.detector.reset()  # per-video state: fresh tracker, flashing buffers, decisions
            self.classifier.reset()
            flash = FlashAnalyzer(cfg, info.fps)
            decision = DecisionEngine(cfg, info.fps, has_classifier=self.classifier.backend != "none",
                                      probs_fn=self.classifier.probs)
            try:
                if write_video:
                    sink = VideoSink(video_path, info.fps, (info.width, info.height))
                if json_path:
                    metadata = JsonMetadataWriter(json_path, video=info.to_dict())

                started = time.perf_counter()
                for index, frame in enumerate(source):
                    if max_frames is not None and index >= max_frames:
                        break
                    t0 = time.perf_counter()
                    tracks = self.detector.update(frame)
                    t1 = time.perf_counter()
                    alive = {t.track_id for t in tracks}
                    flashes = {t.track_id: flash.update(frame, t) for t in tracks}
                    t2 = time.perf_counter()
                    for t in tracks:
                        self.classifier.maybe_update(frame, t, index, flash.is_candidate(t.track_id))
                    types = {t.track_id: self.classifier.get(t.track_id) for t in tracks}
                    t3 = time.perf_counter()
                    active = decision.update(index, tracks, types, flashes)
                    flash.forget(alive)
                    self.classifier.forget(alive)
                    alerts.append(bool(active))
                    ts = index * frame_period * 1000.0
                    t4 = time.perf_counter()

                    record = frame_record(index, ts, meter.current, active)
                    if metadata is not None:
                        metadata.write(record)
                    if sink is not None or hook is not None:
                        annotate_frame(frame, index, ts, tracks, active, meter.current, meter.average,
                                       types, flashes, self.info, cfg.draw_all_vehicles, cfg.debug)
                    t5 = time.perf_counter()
                    if sink is not None:
                        sink.write(frame)
                    elapsed = time.perf_counter() - started
                    meter.update(elapsed)
                    if hook is not None:  # after timing, so a GUI pause does not lower the FPS
                        timings = {"detect": t1 - t0, "flash": t2 - t1, "type": t3 - t2,
                                   "decision": t4 - t3, "draw": t5 - t4, "total": elapsed}
                        state = self._state(index, ts, info, tracks, types, flashes, active, meter,
                                            timings, record, alerts, decision.reason)
                        if not hook(frame, state):
                            interrupted = True
                            break
                    if realtime and elapsed < frame_period:
                        time.sleep(frame_period - elapsed)
                    started = time.perf_counter()
            finally:
                summary = {"frames": meter.frames, "average_pipeline_fps": round(meter.average, 2),
                           "emergency_frames": int(sum(alerts)), "interrupted": interrupted, "devices": self.info}
                if sink is not None:
                    sink.close()
                if metadata is not None:
                    metadata.close(summary)

        n = len(alerts)
        first = next((i for i, a in enumerate(alerts) if a), None)
        stats = {
            "frames": n, "fps": meter.average, "src_fps": info.fps, "alert_frames": int(sum(alerts)),
            "alert_frac": (sum(alerts) / n) if n else 0.0,
            "first_alert_s": (first / info.fps) if first is not None else None,
            "video": str(video_path) if write_video else None, "json": json_path, "interrupted": interrupted,
        }
        if verbose:
            log.info("Frames: %d, average pipeline FPS: %.1f, alert frames: %d", n, meter.average,
                     stats["alert_frames"])
            if write_video:
                log.info("Video: %s", video_path)
            if json_path and json_path != STDOUT:
                log.info("JSON:  %s", json_path)
        return stats

    def _state(self, index, ts, info, tracks, types, flashes, active, meter, timings, record, alerts,
               reasons=None) -> dict:
        """Per-frame state for the GUI."""
        act = {a.track_id for a in active}
        tr = []
        for t in tracks:
            fl = flashes.get(t.track_id)
            vt, vc = types.get(t.track_id, (None, 0.0))
            tr.append({
                "id": t.track_id, "box": [int(v) for v in t.box], "det_conf": round(t.det_conf, 2),
                "type": vt, "type_conf": round(vc, 2), "color": fl.color if fl else None,
                "transitions": fl.transitions if fl else 0, "score": round(fl.score, 2) if fl else 0.0,
                "level": round(fl.level, 3) if fl else 0.0, "flashing": bool(fl and fl.flashing),
                "alternating": bool(fl and fl.alternating), "active": t.track_id in act,
                "freq_hz": fl.freq_hz if fl else 0.0,
                "stage": ("T3" if fl.t3 else "T2" if fl.t2 else "T1" if fl.t1 else "-") if fl else "-",
                "reason": (reasons or {}).get(t.track_id, ""),
                "lightbar": list(fl.lightbar_box) if fl and fl.lightbar_box else None,
            })
        # waveform: signal of the best candidate (active > flashing blue/red > the rest)
        cand = sorted((x for x in tr if x["color"] in ("blue", "red", "blue+red")),
                      key=lambda x: (x["active"], x["score"]), reverse=True)
        first = next((i for i, a in enumerate(alerts) if a), None)
        return {
            "frame_index": index, "t_s": round(ts / 1000, 3), "total_frames": info.frame_count,
            "src_fps": round(info.fps, 2), "size": [info.width, info.height],
            "fps": round(meter.current, 1), "fps_avg": round(meter.average, 1),
            "emergency_active": bool(active), "active": record["vehicles"], "tracks": tr,
            "wave": {"level": cand[0]["level"] if cand else 0.0, "score": cand[0]["score"] if cand else 0.0,
                     "track": cand[0]["id"] if cand else None, "color": cand[0]["color"] if cand else None},
            "timings_ms": {k: round(v * 1000, 2) for k, v in timings.items()},
            "first_alert_s": round(first / info.fps, 2) if first is not None else None,
            "record": record,
        }


def build_config(args) -> Config:
    cfg = load_config(getattr(args, "config", None))
    cfg.debug = getattr(args, "debug", False)
    if getattr(args, "det_device", None):
        cfg.detector_device = args.det_device
    if getattr(args, "app_device", None):
        cfg.appearance_device = args.app_device
    if getattr(args, "type_backend", None):
        cfg.type_backend = args.type_backend
    if getattr(args, "detect_every", None):
        cfg.detect_every_n = args.detect_every
    return cfg


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--det-device", help="CPU / GPU / NPU for YOLO")
    ap.add_argument("--app-device", help="CPU / GPU / NPU for CLIP / DINOv2")
    ap.add_argument("--type-backend", help="auto / dinov2 / clip / none")
    ap.add_argument("--detect-every", type=int, help="run YOLO every N frames")
    ap.add_argument("--debug", action="store_true", help="draw flashing values above vehicles")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evd", description="Detect active emergency vehicles in an MP4 file")
    ap.add_argument("input", type=Path, help="input MP4")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "output")
    ap.add_argument("--json", dest="output_json", help=".jsonl lines (default) or .json document; '-' = stdout")
    ap.add_argument("--no-video", action="store_true", help="do not write the annotated video")
    ap.add_argument("--realtime", action="store_true", help="throttle to the source frame rate")
    ap.add_argument("--max-frames", type=int)
    add_common_args(ap)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        Pipeline(build_config(args)).process(args.input, args.output_dir, write_video=not args.no_video,
                                             realtime=args.realtime, json_path=args.output_json or "",
                                             max_frames=args.max_frames)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
