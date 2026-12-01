"""Pipeline FPS on every available device (CPU / GPU / NPU) for one video.

    uv run python tools/benchmark.py --video test_videos/clip.mp4 [--frames 300]

Runs the full pipeline (decode + YOLO + flashing + type + decision, no video writing) once per device
combination and prints a table. The first run of a device includes model compilation (cached in models/cache).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evd import devices
from src.evd.config import load_config
from src.evd.main import Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--config")
    ap.add_argument("--type-backend", help="auto / dinov2 / clip / none")
    a = ap.parse_args()

    avail = [d for d in ("CPU", "GPU", "NPU") if any(x.startswith(d) for x in devices.available())]
    print("OpenVINO devices:", devices.available())
    combos = [(d, e) for d in avail for e in avail]
    rows = []
    for det, emb in combos:
        cfg = load_config(a.config)
        cfg.detector_device, cfg.appearance_device = det, emb
        if a.type_backend:
            cfg.type_backend = a.type_backend
        try:
            pipe = Pipeline(cfg)
            pipe.process(a.video, write_video=False, json_path=None, max_frames=30, verbose=False)  # warm-up
            st = pipe.process(a.video, write_video=False, json_path=None, max_frames=a.frames, verbose=False)
            rows.append((det, emb, pipe.classifier.backend, f"{st['fps']:.1f}", st["frames"]))
        except Exception as e:  # noqa: BLE001 - one device failing must not stop the table
            rows.append((det, emb, "-", f"error: {e}"[:60], 0))
    print(f"\n{'YOLO':6} {'type':6} {'backend':8} {'FPS':>8} frames")
    for r in rows:
        print(f"{r[0]:6} {r[1]:6} {r[2]:8} {r[3]:>8} {r[4]}")


if __name__ == "__main__":
    main()
