"""Recall of a vehicle detector on the annotated frames of the long / short videos.

The video annotations cover selected (emergency) vehicles only, so precision
cannot be measured here; recall (IoU >= 0.3 / 0.5) is reported overall and per
box size (box height in pixels: small < 48, medium < 128, large).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from training.build_sequences import iou

COCO_VEHICLES = (2, 3, 5, 7)


def annotated_frames(data: Path, split: str) -> list[dict]:
    """Annotated frames of one split (long and short videos)."""
    out = []
    for rel in ("pojazd/wideo/klatki_pojazdow.jsonl", "pojazd/wideo/krotkie/klatki_pojazdow.jsonl"):
        for line in (data / rel).read_text().splitlines():
            e = json.loads(line)
            if e["podzial"] == split:
                out.append(e)
    return out


def read_frame(path: Path, t: float):
    """Frame of a video at time ``t`` seconds."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main() -> None:
    """Evaluate one or more detector configurations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="valid")
    parser.add_argument("--configs", nargs="+", required=True, help="weights:imgsz[:classes] e.g. models/yolo11n_vehicle_ft.pt:640")
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    frames = annotated_frames(args.data, args.split)
    images = []
    for e in frames:
        img = read_frame(args.data / e["mp4"], e["timestamp_s"])
        if img is not None:
            images.append((e, img))
    print(f"{args.split}: {len(images)} frames, {sum(len(e['objects']) for e, _ in images)} boxes", flush=True)
    report = {}
    for spec in args.configs:
        parts = spec.split(":")
        weights, imgsz = parts[0], int(parts[1])
        classes = list(COCO_VEHICLES) if len(parts) < 3 or parts[2] == "coco" else None
        model = YOLO(weights)
        hits = defaultdict(lambda: [0, 0, 0])   # size -> [n, hit30, hit50]
        for e, img in images:
            h, w = img.shape[:2]
            res = model.predict(img, imgsz=imgsz, conf=args.conf, classes=classes, verbose=False)[0]
            det = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
            for obj in e["objects"]:
                gt = [obj["xyxy_norm"][0] * w, obj["xyxy_norm"][1] * h, obj["xyxy_norm"][2] * w, obj["xyxy_norm"][3] * h]
                bh = gt[3] - gt[1]
                size = "small" if bh < 48 else ("medium" if bh < 128 else "large")
                best = max((iou(d, gt) for d in det), default=0.0)
                for key in (size, "all"):
                    hits[key][0] += 1
                    hits[key][1] += best >= 0.3
                    hits[key][2] += best >= 0.5
        report[spec] = {k: {"n": n, "recall30": h30 / n, "recall50": h50 / n} for k, (n, h30, h50) in hits.items()}
        print(spec, json.dumps({k: f"{v['recall30']:.3f}/{v['recall50']:.3f} (n={v['n']})" for k, v in report[spec].items()}), flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
