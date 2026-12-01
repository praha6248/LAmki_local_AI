"""Throughput benchmark of all methods on the same clips (run on an otherwise idle machine).

Measures the wall-clock time per frame of the full pipeline (decode + detect +
track + both paths + decision; drawing and writing excluded) and the per-stage
times reported by each detector.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ev_pipeline.variants import EdgeConfig, build_detector
from ev_pipeline.video_io import VideoSource

CLIPS = (
    "wideo/dlugie/test/straz_pozarna/US/ev_003.mp4",
    "wideo/dlugie/test/straz_pozarna/US/ev_004.mp4",
    "wideo/skrzyzowania/test/sygnalizacja_swietlna/GB/tl_017.mp4",
)


def make(variant: str, models: Path, device: str):
    """Instantiate a method by name."""
    if variant == "K":
        from ev_pipeline.evd_adapter import EvdDetector

        return EvdDetector(device, device)
    base = variant.split("-")[0]
    cfg = EdgeConfig(models_dir=models, detector_device=device, embed_device=device, detect_every=1 if base == "A" else 3,
                     temporal=variant.split("-")[1] if base == "A" else "tcn")
    return build_detector("A" if base == "A" else variant, cfg)


def main() -> None:
    """Parse arguments and benchmark every method."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--clips", nargs="+", default=list(CLIPS))
    parser.add_argument("--variants", nargs="+", default=["A-tcn", "A-gru", "B", "B-fusion", "K"])
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for variant in args.variants:
        det = make(variant, args.models, args.device)
        per_clip = {}
        for clip in args.clips:
            times, stages = [], {}
            with VideoSource(args.data / clip) as src:
                det.start_video(src.info.fps)
                prev = time.perf_counter()
                for i, frame in enumerate(src):
                    if i >= args.frames:
                        break
                    det.detect(frame)
                    now = time.perf_counter()
                    if i >= 10:
                        times.append(now - prev)
                        for k, v in getattr(det, "timings", {}).items():
                            stages.setdefault(k, []).append(v)
                    prev = now
                res = f"{src.info.width}x{src.info.height}"
            per_clip[clip] = {
                "resolution": res,
                "fps_median": float(1.0 / np.median(times)),
                "ms_mean": float(np.mean(times) * 1000),
                "ms_p95": float(np.percentile(times, 95) * 1000),
                "stage_ms_mean": {k: float(np.mean(v) * 1000) for k, v in stages.items()},
            }
            print(variant, clip.split("/")[-1], res, f"{per_clip[clip]['fps_median']:.1f} FPS", flush=True)
        report[variant] = per_clip
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
