"""Build the vehicle crop dataset used to train the embedding student.

Sources (paths relative to the dataset root):

* ``pojazd/evdet``    - YOLO boxes, 9 classes (police, EMS, fire, civilian ...)
* ``pojazd/bdd100k``  - YOLO boxes of ordinary vehicles (civilian)
* ``pojazd/wideo``    - boxes on frames of the long and short MP4 clips

Crops are enlarged by a context margin, stored as JPEG files and listed in
``crops.csv`` with the split, the unified vehicle type and the source group.
Civilian crops are subsampled because they outnumber emergency vehicles.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from ev_pipeline.labels import BDD_CLASS_MAP, CIVILIAN, EVDET_CLASS_MAP, VIDEO_CLASS_MAP

SPLITS = ("train", "valid", "test")


def expand_crop(image: np.ndarray, box: tuple[float, float, float, float], margin: float = 0.1) -> np.ndarray | None:
    """Return the crop of a pixel ``xyxy`` box enlarged by ``margin`` on each side."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = max(0, int(x1 - bw * margin)), min(w, int(x2 + bw * margin))
    y1, y2 = max(0, int(y1 - bh * margin)), min(h, int(y2 + bh * margin))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return image[y1:y2, x1:x2]


def save_crop(crop: np.ndarray, path: Path, max_side: int = 256) -> None:
    """Downscale the crop if needed and write it as JPEG."""
    side = max(crop.shape[:2])
    if side > max_side:
        s = max_side / side
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])


def yolo_rows(root: Path, name: str, class_map: dict[int, int], min_side_em: int, min_side_civ: int, civ_keep: float, rng: random.Random):
    """Yield crop descriptors from a YOLO-format image dataset."""
    with open(root / name / "manifest.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            label_path = root / row["adnotacje"]
            if not label_path.is_file():
                continue
            boxes = []
            for line in label_path.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5 or int(parts[0]) not in class_map:
                    continue
                boxes.append((class_map[int(parts[0])], *map(float, parts[1:5])))
            if not boxes:
                continue
            image = None
            for idx, (label, cx, cy, bw, bh) in enumerate(boxes):
                civ = label == CIVILIAN
                if civ and rng.random() > civ_keep:
                    continue
                if image is None:
                    image = cv2.imread(str(root / row["plik"]))
                    if image is None:
                        break
                ih, iw = image.shape[:2]
                pw, ph = bw * iw, bh * ih
                if min(pw, ph) < (min_side_civ if civ else min_side_em):
                    continue
                box = ((cx - bw / 2) * iw, (cy - bh / 2) * ih, (cx + bw / 2) * iw, (cy + bh / 2) * ih)
                crop = expand_crop(image, box)
                if crop is not None:
                    yield crop, row["podzial"], label, name.split("/")[-1], row["grupa"], f"{Path(row['plik']).stem}_{idx}"


def video_rows(root: Path, jsonl_files: list[Path]):
    """Yield crop descriptors from boxes annotated on MP4 frames."""
    by_video: dict[str, list[dict]] = defaultdict(list)
    for path in jsonl_files:
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            by_video[entry["mp4"]].append(entry)
    for mp4, entries in by_video.items():
        cap = cv2.VideoCapture(str(root / mp4))
        for entry in sorted(entries, key=lambda e: e["timestamp_s"]):
            cap.set(cv2.CAP_PROP_POS_MSEC, entry["timestamp_s"] * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            for idx, obj in enumerate(entry["objects"]):
                label = VIDEO_CLASS_MAP.get(obj["class"])
                if label is None:
                    continue
                x1, y1, x2, y2 = obj["xyxy_norm"]
                if min((x2 - x1) * w, (y2 - y1) * h) < 16:
                    continue
                crop = expand_crop(frame, (x1 * w, y1 * h, x2 * w, y2 * h))
                if crop is not None:
                    tag = f"{Path(mp4).stem}_{int(entry['timestamp_s'] * 1000)}_{idx}"
                    yield crop, entry["podzial"], label, "video", entry.get("group", mp4), tag
        cap.release()


def main() -> None:
    """Parse arguments and write the crop dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="dataset root (dataset_ujednolicony)")
    parser.add_argument("--out", type=Path, required=True, help="output directory for crops")
    parser.add_argument("--evdet-civilian-keep", type=float, default=0.18)
    parser.add_argument("--bdd-civilian-keep", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    sources = [
        yolo_rows(args.data, "pojazd/evdet", EVDET_CLASS_MAP, 16, 24, args.evdet_civilian_keep, rng),
        yolo_rows(args.data, "pojazd/bdd100k", BDD_CLASS_MAP, 999, 32, args.bdd_civilian_keep, rng),
        video_rows(
            args.data,
            [args.data / "pojazd/wideo/klatki_pojazdow.jsonl", args.data / "pojazd/wideo/krotkie/klatki_pojazdow.jsonl"],
        ),
    ]
    counts: Counter = Counter()
    with open(args.out / "crops.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "split", "label", "source", "group"])
        for source in sources:
            for crop, split, label, name, group, tag in source:
                if split not in SPLITS:
                    continue
                rel = Path(split) / name / f"{tag}.jpg"
                save_crop(crop, args.out / rel)
                writer.writerow([rel.as_posix(), split, label, name, group])
                counts[(split, label)] += 1
    for key in sorted(counts):
        print(key, counts[key])


if __name__ == "__main__":
    main()
