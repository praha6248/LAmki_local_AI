"""Command line interface."""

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
        description="Detect and locate active emergency vehicles in a video file.",
    )
    parser.add_argument("input", type=Path, help="path to the input MP4 video")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="directory for default outputs")
    parser.add_argument("--output-video", type=Path, help="annotated video path (default: <output-dir>/<name>_annotated.mp4)")
    parser.add_argument("--json", dest="output_json", help="metadata path, .json or .jsonl; '-' streams JSON Lines to stdout (default: <output-dir>/<name>.json)")
    parser.add_argument("--no-video", action="store_true", help="do not write the annotated video")
    parser.add_argument("--no-json", action="store_true", help="do not write JSON metadata")
    parser.add_argument("--no-display", action="store_true", help="run without the preview window")
    parser.add_argument("--realtime", action="store_true", help="throttle processing to the source frame rate")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--prefetch", type=int, default=8, help="number of frames decoded ahead")
    parser.add_argument("--variant", default="A", choices=["none", "A", "B", "B-fusion", "B-noprior"], help="A: embedding + temporal NN, B: photometric cascade, none: empty detector")
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="directory with the OpenVINO models")
    parser.add_argument("--temporal", default="tcn", choices=["tcn", "gru"], help="temporal model of variant A")
    parser.add_argument("--detector-device", default="GPU,CPU", help="OpenVINO device priority of YOLO11n")
    parser.add_argument("--embed-device", default="NPU,GPU,CPU", help="OpenVINO device priority of the embedding network")
    parser.add_argument("--detect-every", type=int, help="run the detector every N frames (default A: 1, B: 3)")
    parser.add_argument("--threshold", type=float, help="decision threshold of the emergency-with-lights score (default: tuned preset of A-tcn, else 0.5)")
    parser.add_argument("--hw-decode", action="store_true", help="request VA-API hardware decoding")
    parser.add_argument("--encoder", default="cv2", choices=["cv2", "qsv"], help="video encoder (qsv = FFmpeg h264_qsv)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Resolve parsed arguments into a pipeline configuration."""
    stem = args.input.stem
    output_video = None if args.no_video else args.output_video or args.output_dir / f"{stem}_annotated.mp4"
    output_json = None if args.no_json else args.output_json or str(args.output_dir / f"{stem}.json")
    display = not args.no_display
    if display and not display_available():
        log.warning("No graphical display detected, running without preview window")
        display = False
    return PipelineConfig(
        input_path=args.input,
        output_video=output_video,
        output_json=output_json,
        display=display,
        realtime=args.realtime,
        max_frames=args.max_frames,
        prefetch=args.prefetch,
        hw_decode=args.hw_decode,
        encoder=args.encoder,
    )


def detector_from_args(args: argparse.Namespace):
    """Build the detector selected on the command line."""
    if args.variant == "none":
        return None
    from .variants import build_detector, tuned_config

    every = args.detect_every or (1 if args.variant == "A" else 3)
    extra = {} if args.threshold is None else {"threshold": args.threshold}
    cfg = tuned_config(
        args.variant,
        args.temporal,
        models_dir=args.models_dir,
        detector_device=args.detector_device,
        embed_device=args.embed_device,
        detect_every=every,
        **extra,
    )
    return build_detector(args.variant, cfg)


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline from command line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = config_from_args(args)
    try:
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
