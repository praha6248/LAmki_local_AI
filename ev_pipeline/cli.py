"""Command line interface supporting both Python/OpenCV and Intel DL Streamer backends."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .display import display_available
from .metadata import STDOUT
from .pipeline import PipelineConfig, run_pipeline

log = logging.getLogger("ev_pipeline")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="ev_pipeline",
        description="Detect and locate active emergency vehicles in a video file or RTSP stream.",
    )
    parser.add_argument("input", type=str, help="path to the input MP4 video (or rtsp:// URI with --backend dlstreamer)")
    parser.add_argument("--backend", default="python", choices=["python", "dlstreamer"], help="execution engine: native Python/OpenCV or Intel DL Streamer (GStreamer)")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="directory for default outputs")
    parser.add_argument("--output-video", type=Path, help="annotated video path (default: <output-dir>/<name>_annotated.mp4)")
    parser.add_argument("--json", dest="output_json", help="metadata path, .json or .jsonl; '-' streams JSON Lines to stdout (default: <output-dir>/<name>.json)")
    parser.add_argument("--no-video", action="store_true", help="do not write the annotated video")
    parser.add_argument("--no-json", action="store_true", help="do not write JSON metadata")
    parser.add_argument("--no-display", action="store_true", help="run without the preview window")
    parser.add_argument("--realtime", action="store_true", help="throttle processing to the source frame rate")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--prefetch", type=int, default=8, help="number of frames decoded ahead")
    parser.add_argument("--variant", default="A", choices=["A"], help=argparse.SUPPRESS)
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="directory with the OpenVINO models")
    parser.add_argument("--temporal", default="tcn", choices=["tcn", "tcn_lab", "tcn2", "tcn2d"], help=argparse.SUPPRESS)
    parser.add_argument("--detector-device", default="GPU,CPU", help="OpenVINO device priority of YOLO11n")
    parser.add_argument("--embed-device", default="NPU,GPU,CPU", help="OpenVINO device priority of the embedding network")
    parser.add_argument("--detect-every", type=int, default=1, help="run the detector every N frames (default: 1)")
    parser.add_argument("--threshold", type=float, help="threshold for the combined alarm (default: 0.45; DL Streamer: 0.40)")
    parser.add_argument("--flicker-heatmap", action="store_true", help="overlay a flicker heatmap (cells and frequency) on each alarm")
    parser.add_argument("--hw-decode", action="store_true", help="request VA-API hardware decoding (Python backend)")
    parser.add_argument("--encoder", default="cv2", choices=["cv2", "qsv"], help="video encoder (qsv = FFmpeg h264_qsv)")
    parser.add_argument("--zero-copy", action="store_true", help="DL Streamer: keep frames in Intel iGPU VA memory (VAMemory) with vaapi-surface-sharing")
    parser.add_argument("--det-conf", type=float, help="DL Streamer: gvadetect confidence threshold (default: 0.30)")
    parser.add_argument("--dls-tracker", default="short-term-imageless", choices=["short-term-imageless", "zero-term-imageless", "zero-term"], help="DL Streamer: gvatrack tracking type")
    parser.add_argument("--flicker-gate", type=float, help="DL Streamer: roof flicker energy (1-5 Hz) the alarms need (default: 0.03; 0 disables)")
    parser.add_argument("--min-box", type=int, help="DL Streamer: smallest vehicle box side in pixels (default: 16)")
    parser.add_argument("--tracks-jsonl", help=argparse.SUPPRESS)  # DL Streamer: per-frame track states for the app
    parser.add_argument("--gva-classify", action="store_true", help="DL Streamer: embed vehicle crops with gvaclassify (faster; default embeds them in gvapython like the Python backend)")
    parser.add_argument("--mqtt-address", help="DL Streamer: publish per-frame metadata to an MQTT broker (host:port)")
    parser.add_argument("--mqtt-topic", default="lamki/emergency", help="DL Streamer: MQTT topic for published alerts")
    parser.add_argument("--print-gst-pipeline", action="store_true", help="DL Streamer: print the resolved gst-launch-1.0 pipeline and exit")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def _resolve_outputs(args: argparse.Namespace) -> tuple[Path | None, str | None, bool]:
    """Resolve output video, JSON path and display flag."""
    stem = Path(args.input.split("://")[-1]).stem or "stream"
    output_video = None if args.no_video else args.output_video or args.output_dir / f"{stem}_annotated.mp4"
    output_json = None if args.no_json else args.output_json or str(args.output_dir / f"{stem}.json")
    display = not args.no_display
    if display and not display_available():
        log.warning("No graphical display detected, running without preview window")
        display = False
    return output_video, output_json, display


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Resolve parsed arguments into a Python pipeline configuration."""
    output_video, output_json, display = _resolve_outputs(args)
    return PipelineConfig(
        input_path=Path(args.input),
        output_video=output_video,
        output_json=output_json,
        display=display,
        realtime=args.realtime,
        max_frames=args.max_frames,
        prefetch=args.prefetch,
        hw_decode=args.hw_decode,
        encoder=args.encoder,
        flicker_heatmap=args.flicker_heatmap,
    )


def detector_from_args(args: argparse.Namespace):
    """Build the detector selected on the command line."""
    from .variants import EdgeConfig, EmbeddingTemporalDetector

    extra = {} if args.threshold is None else {"threshold": args.threshold}
    cfg = EdgeConfig(
        models_dir=args.models_dir,
        detector_device=args.detector_device,
        embed_device=args.embed_device,
        detect_every=args.detect_every,
        **extra,
    )
    return EmbeddingTemporalDetector(cfg)


def _run_dlstreamer(args: argparse.Namespace) -> int:
    """Configure and launch (or print) the Intel DL Streamer backend."""
    from .dlstreamer import DlStreamerConfig, build_gst_pipeline, run_dlstreamer_pipeline
    from .dlstreamer.pipeline import probe_video

    output_video, output_json, display = _resolve_outputs(args)
    dl_cfg = DlStreamerConfig(
        input_source=args.input,
        models_dir=args.models_dir,
        detector_device=args.detector_device,
        embed_device=args.embed_device,
        detect_every=args.detect_every or 1,
        fps=(probe_video(args.input) or {}).get("fps", 30.0),
        threshold=args.threshold,
        zero_copy=args.zero_copy,
        gva_classify=args.gva_classify,
        tracks_out=args.tracks_jsonl,
        min_box=args.min_box,
        flicker_gate=args.flicker_gate,
        det_conf=args.det_conf,
        tracker=args.dls_tracker,
        output_video=output_video,
        output_json=output_json,
        display=display,
        realtime=args.realtime,
        mqtt_address=args.mqtt_address,
        mqtt_topic=args.mqtt_topic,
    )
    if args.print_gst_pipeline:
        print(build_gst_pipeline(dl_cfg))
        return 0
    return run_dlstreamer_pipeline(dl_cfg)


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline from command line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        if args.backend == "dlstreamer":
            return _run_dlstreamer(args)
        config = config_from_args(args)
        run_pipeline(config, detector_from_args(args))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        log.warning("Interrupted")
        return 130
    if config.output_video is not None:
        log.info("Annotated video: %s", config.output_video)
    if config.output_json is not None and config.output_json != STDOUT:
        log.info("Metadata: %s", config.output_json)
    return 0
