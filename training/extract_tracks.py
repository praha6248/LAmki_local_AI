"""Run YOLO11n + ByteTrack over the dataset videos and store vehicle tracks.

For every video a JSON file is written with one entry per frame containing
the tracked vehicles (track id, normalised ``xyxy`` box, confidence). The
tracks are later labelled with the manual annotations and turned into
16-frame training windows by :mod:`training.build_sequences`.

``--carla`` reads the synthetic CARLA ``manifest.csv`` (columns ``mp4``,
``split``, ``frame_annotations``) instead of the dataset manifests; ``--data``
is then the CARLA dataset root. Such track files carry ``"carla": true`` and
the path of the per-frame ground-truth JSONL.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ultralytics import YOLO

from ev_pipeline.edge import COCO_VEHICLE_CLASSES


def main() -> None:
    """Parse arguments and extract tracks for all listed videos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--manifests", nargs="+", default=["wideo/dlugie/manifest.csv", "wideo/skrzyzowania/manifest.csv"])
    parser.add_argument("--carla", action="store_true", help="--data is a CARLA dataset root with manifest.csv")
    parser.add_argument("--carla-splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.carla:
        with open(args.data / "manifest.csv", newline="") as fh:
            rows = [{"id": r["id"], "plik": r["mp4"], "fps": "30", "podzial": r["split"], "klasa": "carla",
                     "frame_annotations": r["frame_annotations"], "ev_lights": r["ev_lights"]}
                    for r in csv.DictReader(fh) if r["split"] in args.carla_splits]
    else:
        for manifest in args.manifests:
            with open(args.data / manifest, newline="") as fh:
                rows += list(csv.DictReader(fh))
    model = YOLO(args.weights)
    for i, row in enumerate(rows):
        target = args.out / f"{row['id']}.json"
        if target.exists():
            continue
        frames = []
        model.predictor = None  # reset tracker state between videos
        results = model.track(
            source=str(args.data / row["plik"]),
            stream=True,
            persist=False,
            tracker="bytetrack.yaml",
            classes=list(COCO_VEHICLE_CLASSES),
            conf=args.conf,
            imgsz=args.imgsz,
            device=0,
            half=True,
            verbose=False,
        )
        for idx, res in enumerate(results):
            boxes = res.boxes
            objs = []
            if boxes is not None and boxes.id is not None:
                for tid, xyxyn, conf in zip(boxes.id.int().tolist(), boxes.xyxyn.tolist(), boxes.conf.tolist()):
                    objs.append({"id": tid, "box": [round(v, 5) for v in xyxyn], "conf": round(conf, 3)})
            frames.append({"f": idx, "objs": objs})
        meta = {"id": row["id"], "mp4": row["plik"], "fps": float(row["fps"]), "split": row["podzial"], "klasa": row["klasa"], "frames": frames}
        if args.carla:
            meta.update(carla=True, frame_annotations=row["frame_annotations"], ev_lights=row["ev_lights"])
        target.write_text(json.dumps(meta, separators=(",", ":")))
        print(f"[{i + 1}/{len(rows)}] {row['id']} frames={len(frames)}", flush=True)


if __name__ == "__main__":
    main()
