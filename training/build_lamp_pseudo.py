"""Pseudo-labelled light-bar crops from the videos (domain adaptation of the lamp detector).

For every annotated emergency track (see :func:`training.build_sequences.label_video`)
inside a *flashing* interval, windows of 16 samples (~15 FPS) are analysed
with the flash analyser. The current lamp detector proposes boxes at a low
confidence on the region the runtime lamp detector sees (upper 70 % of the
vehicle box, enlarged by 15 %); a proposal is kept only when it contains
flickering pixels of the window (two independent signals must agree). The
flicker hull alone is too noisy (moving background also "flickers").

Output: a YOLO dataset per split (train / valid) under ``--out``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from ev_pipeline.flash import FlashAnalyzer
from ev_pipeline.variants import GRID, expand_box, flicker_mask
from training.build_sequences import iou, label_video, load_annotations, load_light_intervals, window_light

WIN, STEP_FPS = 16, 15.0


def track_samples(meta: dict, tid: int) -> list[tuple[int, list[float]]]:
    """``(frame, normalised box)`` of one track."""
    return [(e["f"], o["box"]) for e in meta["frames"] for o in e["objs"] if o["id"] == tid]


def main() -> None:
    """Build the pseudo-labelled dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-agree", type=float, default=0.4)
    parser.add_argument("--stride", type=int, default=6, help="samples between two pseudo-labelled windows")
    parser.add_argument("--lamp", default="models/lamp_best.pt")
    parser.add_argument("--conf", type=float, default=0.05)
    args = parser.parse_args()
    intervals, active = load_light_intervals(args.data)
    annotations = load_annotations(args.data)
    flash = FlashAnalyzer()
    lamp = YOLO(args.lamp)
    counts = {}
    for split in ("train", "valid"):
        (args.out / split / "images").mkdir(parents=True, exist_ok=True)
        (args.out / split / "labels").mkdir(parents=True, exist_ok=True)
        n_img = 0
        for tf in sorted(args.tracks.glob("*.json")):
            meta = json.loads(tf.read_text())
            if meta["split"] != split or meta.get("klasa") == "sygnalizacja_swietlna":
                continue
            labelled = label_video(meta, annotations)
            if not labelled:
                continue
            fps = meta["fps"]
            step = max(1, round(fps / STEP_FPS))
            cap = cv2.VideoCapture(str(args.data / meta["mp4"]))
            frames = {}
            wanted = {f for tid in labelled for f, _ in track_samples(meta, tid) if f % step == 0}
            f = 0
            while wanted and f <= max(wanted):
                ok, img = cap.read()
                if not ok:
                    break
                if f in wanted:
                    frames[f] = img
                f += 1
            cap.release()
            for tid in labelled:
                samples = [(f, b) for f, b in track_samples(meta, tid) if f in frames]
                grids = []
                for k, (f, box) in enumerate(samples):
                    img = frames[f]
                    h, w = img.shape[:2]
                    pb = (int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))
                    rect = expand_box(pb, (h, w))
                    crop = img[rect[1]:rect[3], rect[0]:rect[2]]
                    if crop.size == 0 or min(pb[2] - pb[0], pb[3] - pb[1]) < 40:
                        grids = []
                        continue
                    _, mask = flash.analyze(crop)
                    grids.append((cv2.resize(mask.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8))
                    if len(grids) < WIN or (len(grids) - WIN) % args.stride:
                        continue
                    t0 = samples[k - WIN + 1][0] / fps
                    if window_light(meta["id"], t0, (f + 1) / fps, intervals, active) != 1:
                        continue
                    grid = flicker_mask(grids[-WIN:])
                    stack = np.stack(grids[-WIN:]).sum(0)
                    flick = (stack >= 1) & (stack <= int(0.85 * WIN))   # strictly alternating cells only
                    if not flick.any():
                        continue
                    bh = pb[3] - pb[1]
                    roi = expand_box((pb[0], pb[1], pb[2], int(pb[1] + 0.7 * bh)), (h, w), 0.15)
                    rw, rh = roi[2] - roi[0], roi[3] - roi[1]
                    res = lamp.predict(img[roi[1]:roi[3], roi[0]:roi[2]], conf=args.conf, verbose=False)[0]
                    if not len(res.boxes):
                        continue
                    # flicker cells -> frame coordinates (cell centres)
                    ys, xs = np.nonzero(flick)
                    sx, sy = (rect[2] - rect[0]) / GRID, (rect[3] - rect[1]) / GRID
                    cx, cy = rect[0] + (xs + 0.5) * sx - roi[0], rect[1] + (ys + 0.5) * sy - roi[1]
                    keep = []
                    for bx in res.boxes.xyxy.cpu().numpy():
                        mx, my = max(sx, 4), max(sy, 4)   # tolerance of one grid cell
                        inside = (cx >= bx[0] - mx) & (cx <= bx[2] + mx) & (cy >= bx[1] - my) & (cy <= bx[3] + my)
                        if inside.any():
                            keep.append(bx)
                    if not keep:
                        continue
                    stem = f"{meta['id']}_{tid}_{f:06d}"
                    cv2.imwrite(str(args.out / split / "images" / f"{stem}.jpg"), img[roi[1]:roi[3], roi[0]:roi[2]])
                    (args.out / split / "labels" / f"{stem}.txt").write_text("".join(
                        f"0 {(b[0] + b[2]) / 2 / rw:.6f} {(b[1] + b[3]) / 2 / rh:.6f} {(b[2] - b[0]) / rw:.6f} {(b[3] - b[1]) / rh:.6f}\n" for b in keep))
                    n_img += 1
        counts[split] = n_img
        print(split, n_img, flush=True)
    (args.out / "counts.json").write_text(json.dumps(counts))


if __name__ == "__main__":
    main()
