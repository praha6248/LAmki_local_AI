"""Headless entry point: MP4 -> annotated MP4 + per-frame JSONL (the desktop app is src.evd.app).

    uv run python run.py --input video.mp4 --output out.mp4 --json out.jsonl [--config configs/default.yaml] [--device GPU]
"""
import argparse
import logging
import sys
from pathlib import Path

from src.evd.config import load_config
from src.evd.main import Pipeline


def main() -> int:
    ap = argparse.ArgumentParser(description="Detect active emergency vehicles in an MP4 file")
    ap.add_argument("--input", required=True, type=Path, help="input MP4")
    ap.add_argument("--output", type=Path, help="annotated MP4 (default: output/<name>_annotated.mp4; 'none' = skip)")
    ap.add_argument("--json", help="per-frame JSONL (default: output/<name>.jsonl; '-' = stdout)")
    ap.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--device", help="CPU / GPU / NPU for all models (overrides the config)")
    ap.add_argument("--realtime", action="store_true", help="throttle to the source frame rate")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)
    cfg = load_config(a.config)
    if a.device:
        cfg.detector_device = cfg.appearance_device = a.device.upper()
    write_video = not (a.output and str(a.output).lower() == "none")
    out_dir = (a.output.parent if write_video and a.output else Path(__file__).parent / "output")
    try:
        Pipeline(cfg).process(a.input, out_dir, write_video=write_video, realtime=a.realtime,
                              json_path=a.json or "", video_path=a.output if write_video else None)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
