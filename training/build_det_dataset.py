"""Build a single-class ("vehicle") YOLO dataset for fine-tuning the detector.

Sources (each split stays in its own split):

* EVdet and BDD100K images: all vehicle classes mapped to class 0
  (BDD ``bike`` and ``train`` are dropped);
* annotated frames of the long and short videos: the annotated (emergency)
  vehicles plus pseudo-labels from a stronger COCO detector for the other
  vehicles in the frame, because the video annotations cover selected
  vehicles only (without them the detector would learn to ignore ordinary
  traffic).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from training.build_sequences import iou
from training.eval_detector import COCO_VEHICLES, annotated_frames, read_frame

DROP = {"bdd100k": {4, 5}}   # bike, train


def link_image_set(src: Path, name: str, split: str, out: Path) -> int:
    """Symlink images of an image dataset and write remapped single-class labels."""
    img_dir = src / split / "images"
    lab_dir = src / split / "labels"
    n = 0
    for img in sorted(img_dir.iterdir()):
        lab = lab_dir / f"{img.stem}.txt"
        lines = []
        if lab.exists():
            for row in lab.read_text().split("\n"):
                parts = row.split()
                if len(parts) == 5 and int(parts[0]) not in DROP.get(name, set()):
                    lines.append("0 " + " ".join(parts[1:]))
        dst = out / split / "images" / f"{name}_{img.name}"
        if not dst.exists():
            os.symlink(img.resolve(), dst)
        (out / split / "labels" / f"{name}_{img.stem}.txt").write_text("\n".join(lines))
        n += 1
    return n


def video_frames(data: Path, split: str, out: Path, teacher: YOLO, conf: float) -> int:
    """Extract annotated video frames with GT + pseudo-labelled other vehicles."""
    n = 0
    for k, e in enumerate(annotated_frames(data, split)):
        img = read_frame(data / e["mp4"], e["timestamp_s"])
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = [[o["xyxy_norm"][0] * w, o["xyxy_norm"][1] * h, o["xyxy_norm"][2] * w, o["xyxy_norm"][3] * h]
               for o in e["objects"]]
        res = teacher.predict(img, imgsz=960, conf=conf, classes=list(COCO_VEHICLES), verbose=False)[0]
        pseudo = [b for b in (res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4)))
                  if max((iou(b, g) for g in gts), default=0.0) < 0.3]
        lines = []
        for x1, y1, x2, y2 in [*gts, *pseudo]:
            lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        stem = f"video_{e['id']}_{k:05d}"
        cv2.imwrite(str(out / split / "images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / split / "labels" / f"{stem}.txt").write_text("\n".join(lines))
        n += 1
    return n


def main() -> None:
    """Write the dataset and its ``data.yaml``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher", default="yolo11m.pt")
    parser.add_argument("--pseudo-conf", type=float, default=0.35)
    parser.add_argument("--video-repeat", type=int, default=4, help="copies of the video frames in train (domain weight)")
    args = parser.parse_args()
    teacher = YOLO(args.teacher)
    for split in ("train", "valid"):
        (args.out / split / "images").mkdir(parents=True, exist_ok=True)
        (args.out / split / "labels").mkdir(parents=True, exist_ok=True)
        counts = {name: link_image_set(args.data / "pojazd" / name, name, split, args.out) for name in ("evdet", "bdd100k")}
        counts["video"] = video_frames(args.data, split, args.out, teacher, args.pseudo_conf)
        print(split, counts, flush=True)
    train_list = sorted(str(p.absolute()) for p in (args.out / "train" / "images").iterdir())
    video = [p for p in train_list if Path(p).name.startswith("video_")]
    (args.out / "train.txt").write_text("\n".join(train_list + video * (args.video_repeat - 1)))
    (args.out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(args.out.resolve()), "train": "train.txt", "val": "valid/images", "nc": 1, "names": ["vehicle"]}))


if __name__ == "__main__":
    main()
