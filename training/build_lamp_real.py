"""Build a combined YOLO lamp-ROI dataset from Roboflow stills and real video lamp boxes.

Real video boxes come from ``lampa/wideo/dlugie/lampy_na_klatkach.jsonl`` (entries
with ``xyxy_norm``), covering both ``on`` and ``off`` beacon/lightbar states on
actual dashcam footage. Real video crops/frames are oversampled in ``train`` to
close the still-to-video domain gap of the light-bar detector.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import yaml


def _xyxy_to_yolo(xyxy: list[float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = xyxy
    x0, x1 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))
    y0, y1 = max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1), max(1e-4, x1 - x0), max(1e-4, y1 - y0))


def _symlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def build_lamp_dataset(data: Path, out: Path, real_repeat: int = 8) -> dict:
    """Assemble ``train``, ``valid`` and ``test`` YOLO splits under ``out``."""
    rf_root = (data / "lampa/roboflow").resolve()
    counts = {s: {"roboflow": 0, "real_frames": 0, "real_boxes": 0} for s in ("train", "valid", "test")}

    for split in ("train", "valid", "test"):
        img_out = out / split / "images"
        lbl_out = out / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        rf_imgs = rf_root / split / "images"
        rf_lbls = rf_root / split / "labels"
        if rf_imgs.exists():
            for img_p in sorted(rf_imgs.iterdir()):
                lbl_p = rf_lbls / f"{img_p.stem}.txt"
                if not lbl_p.exists():
                    continue
                _symlink_or_copy(img_p, img_out / f"rf_{img_p.name}")
                lines = []
                for raw in lbl_p.read_text().splitlines():
                    parts = raw.split()
                    if len(parts) == 5:
                        lines.append(f"0 {' '.join(parts[1:])}")
                (lbl_out / f"rf_{img_p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                counts[split]["roboflow"] += 1

    # Group real video lamp boxes by (clip_id, mp4, podzial, timestamp_s)
    grouped: dict[tuple[str, str, str, float], list[list[float]]] = defaultdict(list)
    jsonl_path = data / "lampa/wideo/dlugie/lampy_na_klatkach.jsonl"
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "xyxy_norm" not in r:
            continue
        grouped[(r["clip_id"], r["mp4"], r["podzial"], float(r["timestamp_s"]))].append(r["xyxy_norm"])

    # Load manual/tracked vehicle boxes so we also save runtime-matched upper-70% vehicle ROIs
    veh_by_clip: dict[str, list[dict]] = defaultdict(list)
    veh_path = data / "pojazd/wideo/klatki_pojazdow.jsonl"
    if veh_path.exists():
        for line in veh_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                v = json.loads(line)
                veh_by_clip[v["id"]].append(v)

    by_clip: dict[tuple[str, str, str], list[tuple[float, list[list[float]]]]] = defaultdict(list)
    for (cid, mp4, split, ts), boxes in sorted(grouped.items()):
        by_clip[(cid, mp4, split)].append((ts, boxes))

    for (cid, mp4, split), items in sorted(by_clip.items()):
        if split not in counts:
            continue
        cap = cv2.VideoCapture(str(data / mp4))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        for ts, boxes in items:
            idx = int(round(ts * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            stem = f"real_{cid}_{idx:05d}"
            img_file = out / split / "images" / f"{stem}.jpg"
            cv2.imwrite(str(img_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            yolo_lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh in map(_xyxy_to_yolo, boxes)]
            lbl_text = "\n".join(yolo_lines) + "\n"
            (out / split / "labels" / f"{stem}.txt").write_text(lbl_text)

            # Save runtime-matched upper-70% vehicle crop when a vehicle box is nearby
            vlist = veh_by_clip.get(cid, [])
            crop_saved = False
            if vlist:
                va = min(vlist, key=lambda x: abs(float(x["timestamp_s"]) - ts))
                vb = max(va["objects"], key=lambda o: (o["xyxy_norm"][2] - o["xyxy_norm"][0]) * (o["xyxy_norm"][3] - o["xyxy_norm"][1]))["xyxy_norm"]
                vx1, vy1, vx2, vy2 = int(vb[0] * w), int(vb[1] * h), int(vb[2] * w), int(vb[3] * h)
                bh = max(8, vy2 - vy1)
                bw_px = max(8, vx2 - vx1)
                px, py = int(0.15 * bw_px), int(0.15 * 0.7 * bh)
                rx1, ry1 = max(0, vx1 - px), max(0, vy1 - py)
                rx2, ry2 = min(w, vx2 + px), min(h, int(vy1 + 0.7 * bh) + py)
                cw_px, ch_px = rx2 - rx1, ry2 - ry1
                crop_boxes = []
                for bx0, by0, bx1, by1 in boxes:
                    gx0, gy0, gx1, gy1 = bx0 * w, by0 * h, bx1 * w, by1 * h
                    cx0 = (gx0 - rx1) / max(1, cw_px)
                    cy0 = (gy0 - ry1) / max(1, ch_px)
                    cx1 = (gx1 - rx1) / max(1, cw_px)
                    cy1 = (gy1 - ry1) / max(1, ch_px)
                    if 0.0 <= cx0 < cx1 <= 1.0 and 0.0 <= cy0 < cy1 <= 1.0:
                        crop_boxes.append([cx0, cy0, cx1, cy1])
                if crop_boxes and cw_px >= 24 and ch_px >= 24:
                    cstem = f"crop_{cid}_{idx:05d}"
                    cfile = out / split / "images" / f"{cstem}.jpg"
                    cv2.imwrite(str(cfile), frame[ry1:ry2, rx1:rx2], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    clines = [f"0 {cx:.6f} {cy:.6f} {bw_y:.6f} {bh_y:.6f}" for cx, cy, bw_y, bh_y in map(_xyxy_to_yolo, crop_boxes)]
                    ctext = "\n".join(clines) + "\n"
                    (out / split / "labels" / f"{cstem}.txt").write_text(ctext)
                    crop_saved = True
                    if split == "train" and real_repeat > 1:
                        for rep in range(1, real_repeat):
                            _symlink_or_copy(cfile, out / split / "images" / f"{cstem}_r{rep}.jpg")
                            (out / split / "labels" / f"{cstem}_r{rep}.txt").write_text(ctext)

            if split == "train" and real_repeat > 1:
                for rep in range(1, real_repeat):
                    rep_stem = f"{stem}_r{rep}"
                    _symlink_or_copy(img_file, out / split / "images" / f"{rep_stem}.jpg")
                    (out / split / "labels" / f"{rep_stem}.txt").write_text(lbl_text)
            counts[split]["real_frames"] += 1 + (1 if crop_saved else 0)
            counts[split]["real_boxes"] += len(boxes) * (2 if crop_saved else 1)
        cap.release()

    yaml_cfg = {
        "path": str(out.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {0: "lamp"},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(yaml_cfg, sort_keys=False))
    (out / "summary.json").write_text(json.dumps(counts, indent=2))
    return counts


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True, help="dataset_ujednolicony root")
    ap.add_argument("--out", type=Path, required=True, help="output YOLO dataset directory")
    ap.add_argument("--real-repeat", type=int, default=8, help="oversampling factor for real train frames")
    args = ap.parse_args()
    counts = build_lamp_dataset(args.data, args.out, args.real_repeat)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
