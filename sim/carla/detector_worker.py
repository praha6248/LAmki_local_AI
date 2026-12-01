"""Detector process for the CARLA closed-loop simulation.

Runs in the project environment (OpenVINO, models) while the simulation runs in the
CARLA client environment; frames come in on stdin and results go out on stdout, so
the two never share a Python interpreter.

Protocol (binary, little endian):
  stdin : one header line ``{"width": W, "height": H, "fps": F}\\n``, then per frame
          ``W*H*3`` bytes of BGR pixels.
  stdout: one JSON line per frame: ``{"vehicles": [...], "emergency": bool | null,
          "lights": bool | null, "tracks": {...}, "ms": float}``.

Any detector can be plugged in with ``--factory module:callable``. The callable gets
the parsed ``--models-dir`` and returns an object with ``detect(frame) -> list[Detection]``
(see ``ev_pipeline.detection.Detector``), optionally ``start_video(fps)``,
``independent_alerts`` and ``track_debug``. The default builds variant A.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def variant_a(models_dir: Path):
    """Default detector: variant A (YOLO + ByteTrack + embedding/flash TCN) as used by the app."""
    from ev_pipeline.variants import EdgeConfig, EmbeddingTemporalDetector

    return EmbeddingTemporalDetector(EdgeConfig(models_dir=models_dir))


def load_factory(spec: str):
    """Resolve ``module:callable``."""
    mod, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod), name)


def _jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (tuple, list)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factory", default=f"{__name__}:variant_a")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="worker %(levelname)s %(name)s: %(message)s")
    factory = variant_a if a.factory.endswith(":variant_a") else load_factory(a.factory)
    det = factory(a.models_dir)
    out = sys.stdout
    header = json.loads(sys.stdin.buffer.readline())
    w, h, fps = int(header["width"]), int(header["height"]), float(header["fps"])
    if hasattr(det, "start_video"):
        det.start_video(fps)
    out.write(json.dumps({"ready": True, "detector": type(det).__name__}) + "\n")
    out.flush()
    n = w * h * 3
    while True:
        buf = sys.stdin.buffer.read(n)
        if len(buf) < n:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
        t0 = time.perf_counter()
        dets = det.detect(frame)
        ms = (time.perf_counter() - t0) * 1000
        em, li = getattr(det, "independent_alerts", (None, None))
        tracks = {
            tid: {k: d.get(k) for k in ("box", "emergency_prob", "light_prob", "updates", "emergency_type",
                                       "emergency_vehicle_detected", "warning_lights_detected")}
            for tid, d in getattr(det, "track_debug", {}).items()
        }
        res = {
            "vehicles": [
                dict(d.to_dict(), vehicle_type=d.vehicle_type, track_id=d.track_id) for d in dets
            ],
            "emergency": em,
            "lights": li,
            "tracks": tracks,
            "ms": round(ms, 2),
        }
        out.write(json.dumps(_jsonable(res)) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
