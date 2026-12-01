"""Build roof-ROI lamp datasets that match the run-time input of the beacon detector.

At run time (``EmbeddingTemporalDetector._lamp_box``) the lamp detector sees the
upper 70 % of an emergency-vehicle box enlarged by 15 %, not a full frame. This
script cuts the same ROI from

* the CARLA YOLO export (classes 0-2 = emergency vehicles, 9 = vehicle lamp):
  every lamp whose centre lies inside the ROI becomes a class-0 box;
* the real long/short clips: manual lamp boxes (``lampa/wideo/*/lampy_na_klatkach.jsonl``)
  paired with the box of a vehicle annotated within 0.3 s
  (``pojazd/wideo/klatki_pojazdow.jsonl``) whose roof ROI contains the lamp
  (any vehicle class: tow trucks, snow ploughs and unmarked police carry lamps too).

Output (YOLO layout, one class ``lamp``)::

    <out>/images/{carla_train,carla_valid,real_train,real_eval}/*.jpg
    <out>/labels/...
    <out>/lamp_roi.yaml   # train = Roboflow train + CARLA train,
                          # val   = all real ROIs (too few to split; never used for training),
                          # test  = CARLA valid ROIs

Usage::

    python -m training.build_lamp_carla --data ../dataset_ujednolicony \
        --carla ../dataset_syntetyczny/carla_500/yolo --out ../cache/lamp_roi
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

EV_CLASSES = {0, 1, 2}
LAMP_CLASS = 9
MIN_VEHICLE_PX = 64          # smaller vehicles give no usable lamp crop
MAX_DT_S = 0.3               # largest gap between a lamp frame and the vehicle-box frame


def roof_roi(box: tuple[int, int, int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Run-time lamp ROI: upper 70 % of the vehicle box, enlarged by 15 % and clipped to ``size`` (h, w)."""
    x1, y1, x2, y2 = box
    y2 = int(y1 + 0.7 * (y2 - y1))
    bw, bh = x2 - x1, y2 - y1
    h, w = size
    return (max(0, int(x1 - 0.15 * bw)), max(0, int(y1 - 0.15 * bh)),
            min(w, int(x2 + 0.15 * bw)), min(h, int(y2 + 0.15 * bh)))


def write_sample(out: Path, split: str, name: str, frame, roi, lamps) -> bool:
    """Save the ROI crop and the lamp boxes (pixel xyxy in frame coordinates) clipped to it."""
    rx1, ry1, rx2, ry2 = roi
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < MIN_VEHICLE_PX or rh < MIN_VEHICLE_PX // 2:
        return False
    rows = []
    for lx1, ly1, lx2, ly2 in lamps:
        cx, cy = (lx1 + lx2) / 2, (ly1 + ly2) / 2
        if not (rx1 <= cx < rx2 and ry1 <= cy < ry2):
            continue
        a1, b1 = max(lx1, rx1) - rx1, max(ly1, ry1) - ry1
        a2, b2 = min(lx2, rx2) - rx1, min(ly2, ry2) - ry1
        if a2 - a1 < 1 or b2 - b1 < 1:
            continue
        rows.append(f"0 {(a1 + a2) / 2 / rw:.6f} {(b1 + b2) / 2 / rh:.6f} {(a2 - a1) / rw:.6f} {(b2 - b1) / rh:.6f}")
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), frame[ry1:ry2, rx1:rx2], [cv2.IMWRITE_JPEG_QUALITY, 95])
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
    return True


def build_carla(carla: Path, out: Path) -> dict[str, int]:
    """Cut roof ROIs of all emergency vehicles of the CARLA train / valid images."""
    counts = {}
    for split in ("train", "valid"):
        n = 0
        for lbl in sorted((carla / "labels" / split).glob("*.txt")):
            img_path = carla / "images" / split / f"{lbl.stem}.jpg"
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            evs, lamps = [], []
            for line in lbl.read_text().split("\n"):
                if not line.strip():
                    continue
                c, cx, cy, bw, bh = line.split()
                c = int(c)
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                box = (int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2))
                if c in EV_CLASSES:
                    evs.append(box)
                elif c == LAMP_CLASS:
                    lamps.append(box)
            for k, box in enumerate(evs):
                n += write_sample(out, f"carla_{split}", f"{lbl.stem}_{k}", frame, roof_roi(box, (h, w)), lamps)
        counts[f"carla_{split}"] = n
    return counts


def build_real(data: Path, out: Path) -> dict[str, int]:
    """Cut roof ROIs of the real frames with manual lamp boxes (train -> real_train, valid/test -> real_eval)."""
    vehicles = defaultdict(list)
    for line in open(data / "pojazd/wideo/klatki_pojazdow.jsonl"):
        e = json.loads(line)
        vehicles[e["mp4"]].append((float(e["timestamp_s"]), e["objects"]))
    lamps = defaultdict(list)
    seen = set()
    for sub in ("dlugie", "krotkie"):
        for line in open(data / f"lampa/wideo/{sub}/lampy_na_klatkach.jsonl"):
            e = json.loads(line)
            if "xyxy_norm" not in e:
                continue
            src = (e.get("source_clip_id", e["clip_id"]), round(float(e.get("source_timestamp_s", e["timestamp_s"])), 2),
                   tuple(e["xyxy_norm"]))
            if src in seen:          # short clips repeat boxes of the long clips
                continue
            seen.add(src)
            mp4 = e["mp4"]
            if "source_clip_id" in e:        # a short clip without its own vehicle boxes: use the long source clip
                mp4 = next((m for m in vehicles if Path(m).stem == e["source_clip_id"]), mp4)
                ts = float(e["source_timestamp_s"])
            else:
                ts = float(e["timestamp_s"])
            lamps[(mp4, round(ts, 3), e["podzial"])].append(e["xyxy_norm"])
    counts = defaultdict(int)
    for (mp4, ts, split), boxes in sorted(lamps.items()):
        near = min(vehicles.get(mp4, []), key=lambda v: abs(v[0] - ts), default=None)
        if near is None or abs(near[0] - ts) > MAX_DT_S:
            continue
        objs = near[1]
        cap = cv2.VideoCapture(str(data / mp4))
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            continue
        h, w = frame.shape[:2]
        px = [(int(a * w), int(b * h), int(c * w), int(d * h)) for a, b, c, d in boxes]
        target = "real_train" if split == "train" else "real_eval"
        for k, o in enumerate(objs):
            a, b, c, d = o["xyxy_norm"]
            box = (int(a * w), int(b * h), int(c * w), int(d * h))
            roi = roof_roi(box, (h, w))
            if not any(roi[0] <= (l[0] + l[2]) / 2 < roi[2] and roi[1] <= (l[1] + l[3]) / 2 < roi[3] for l in px):
                continue
            name = f"{Path(mp4).stem}_{int(ts * 1000):06d}_{k}"
            counts[target] += write_sample(out, target, name, frame, roi, px)
    return dict(counts)


def main() -> None:
    """Build both ROI sets and the dataset YAML."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--carla", type=Path, required=True, help="CARLA YOLO export (data.yaml directory)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    counts = build_carla(args.carla, out) | build_real(args.data, out)
    rob = (args.data / "lampa/roboflow").resolve()
    cfg = {"path": str(out), "names": {0: "lamp"},
           "train": [str(rob / "train/images"), str(out / "images/carla_train")],
           "val": [str(out / "images/real_train"), str(out / "images/real_eval")],
           "test": str(out / "images/carla_valid")}
    (out / "lamp_roi.yaml").write_text(yaml.safe_dump(cfg))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
