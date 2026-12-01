"""Paired real-video augmentation: the same real emergency track with lights on and off.

Synthetic CARLA vehicles look different from real ones, so pairs made in CARLA
taught the models appearance, not flicker. Here the pairs come from the real
training tracks themselves:

* ``remove`` (lights on -> off): on a matched emergency track with flashing
  lights, the upper part of the box (``REMOVE_TOP`` of its height: light bar
  and grille lamps) is replaced, in every sampled frame and in the previous
  video frame, by a per-pixel low percentile of that region over a chunk of
  up to 16 samples (aligned in box coordinates). The vehicle stays the same
  real vehicle, but nothing flashes.
* ``readd``: the ``remove`` frames with a painted beacon (as ``add``). The
  pair ``remove`` / ``readd`` differs only by the beacon, so blur or ghosting
  left by the percentile replacement cannot serve as a light cue.
* ``add`` (lights off -> on): on a matched emergency track whose windows are
  labelled "no flash", a beacon glow is painted on a roof band of the box with
  :func:`generator_syntetyczny.beacon_boost.paint` (``soften`` + noise), with a
  random pattern (alternating, double flash, synchronous), frequency
  (1.5-4 Hz), colours and size, in the sampled frame and the previous frame.

The modified frames go through the same feature extraction as
``build_sequences extract --extended-flash --flicker-grid`` (student
embedding, 12-D flash with a rolling roof baseline, flicker grid), so the
windows go straight into training (``build_sequences assemble
--paired-features``, source ``paired_aug``). Only ``train`` clips are used.

Output per clip: ``<clip>.npz`` with ``ids`` (``orig_tid * 10 + 1`` add,
``+ 2`` remove, ``+ 3`` readd), ``frames``, ``boxes``, ``feats``, per-sample ``light`` and
``type``, ``step``; plus a contact sheet of original vs modified crops.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from ev_pipeline.flicker import flicker_grid
from ev_pipeline.labels import CIVILIAN
from training.build_sequences import (
    FeatureExtractor,
    load_annotations,
    load_light_intervals,
    load_student,
    label_video,
    window_light,
)
from training.prepare_crops import expand_crop

REMOVE_TOP = 0.8
REF_PERCENTILE = 25
REF_SIZE = (64, 48)  # (w, h) of the box-aligned reference patch
MIN_RUN = 6


def _beacon():
    """Import ``beacon_boost`` from the generator directory next to the repository."""
    gen = Path(__file__).resolve().parents[1].parent / "generator_syntetyczny"
    if not gen.is_dir():
        gen = Path("/home/natalia/Desktop/lamki/generator_syntetyczny")
    sys.path.insert(0, str(gen))
    import beacon_boost  # noqa: PLC0415

    return beacon_boost


def runs(labels: list[int], min_len: int = MIN_RUN) -> list[tuple[int, int, int]]:
    """Maximal runs ``(start, end_exclusive, label)`` of equal labels in {0, 1} with at least ``min_len`` samples."""
    out, s = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[s]:
            if labels[s] in (0, 1) and i - s >= min_len:
                out.append((s, i, labels[s]))
            s = i
    return out


def flash_on(t: float, p: dict, side: str) -> bool:
    """On/off state of one side of a painted beacon at time ``t`` seconds."""
    phase = t * p["freq"] + p["phase"] + (0.5 if side == "R" and p["pattern"] != "sync" else 0.0)
    frac = phase % 1.0
    if p["pattern"] == "double":
        return frac < 0.12 or 0.24 <= frac < 0.36
    return frac < 0.5


def roof_units(box: tuple[float, float, float, float], p: dict) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Two lamp units (L/R) on a roof band at the top of a pixel box."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    half = 0.5 * bw * p["width"]
    cx = x1 + bw * (0.5 + p["offset"])
    ya, yb = y1 + bh * p["top"], y1 + bh * (p["top"] + p["height"])
    return [("L", (cx - half, ya, cx, yb)), ("R", (cx, ya, cx + half, yb))]


def paint_beacon(bb, img: np.ndarray, box, t: float, p: dict, rng: np.random.Generator) -> np.ndarray:
    """Paint the beacon state at time ``t`` on a copy of ``img`` (only a patch around the box is processed)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px1, py1 = max(0, int(x1 - 0.4 * bw)), max(0, int(y1 - 0.4 * bh))
    px2, py2 = min(w, int(x2 + 0.4 * bw)), min(h, int(y2 + 0.4 * bh))
    lit = [(s, (a - px1, b - py1, c - px1, d - py1)) for s, (a, b, c, d) in roof_units(box, p) if flash_on(t, p, s)]
    out = img.copy()
    if lit and px2 > px1 and py2 > py1:
        patch = np.ascontiguousarray(img[py1:py2, px1:px2])
        out[py1:py2, px1:px2] = bb.paint(patch, lit, p["colour"], p["night"], p["gain"], None, p["soften"], rng)
    return out


def _roi(box, size):
    """Integer upper ``REMOVE_TOP`` region of a pixel box, clipped to the frame size ``(h, w)``."""
    h, w = size
    x1, y1, x2, y2 = box
    a, b = int(max(0, x1)), int(max(0, y1))
    c, d = int(min(w, x2)), int(min(h, y1 + (y2 - y1) * REMOVE_TOP))
    return a, b, c, d


def paste_reference(img: np.ndarray, box, ref: np.ndarray) -> np.ndarray:
    """Copy of ``img`` with the upper box region replaced by the resized reference patch (feathered edges)."""
    a, b, c, d = _roi(box, img.shape[:2])
    out = img.copy()
    if c - a < 2 or d - b < 2:
        return out
    patch = cv2.resize(ref, (c - a, d - b), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ww = np.minimum(np.arange(c - a), np.arange(c - a)[::-1])[None, :]
    hh = np.minimum(np.arange(d - b), np.arange(d - b)[::-1])[:, None]
    feather = max(2, min(c - a, d - b) // 10)
    alpha = np.clip(np.minimum(ww, hh) / feather, 0, 1)[..., None]
    out[b:d, a:c] = (patch * alpha + out[b:d, a:c].astype(np.float32) * (1 - alpha)).astype(np.uint8)
    return out


def plan_clip(meta: dict, z, annotations, intervals, active, rng: random.Random, max_runs: int) -> list[dict]:
    """Select the runs of matched emergency tracks to modify in one clip."""
    fps, clip = meta["fps"], meta["id"]
    step = int(z["step"])
    labelled = label_video(meta, annotations)
    jobs = []
    for tid, (vt, amber) in labelled.items():
        if vt == CIVILIAN or amber:
            continue
        sel = np.where(z["ids"] == tid)[0]
        if len(sel) < MIN_RUN:
            continue
        order = sel[np.argsort(z["frames"][sel])]
        frames = z["frames"][order]
        boxes = z["boxes"][order]
        half = 8 * step
        lab = [window_light(clip, (f - half) / fps, (f + half) / fps, intervals, active) for f in frames]
        for s, e, l in runs(lab):
            jobs.append({"tid": int(tid), "type": int(vt), "mode": "add" if l == 0 else "remove",
                         "frames": frames[s:e].tolist(), "boxes": boxes[s:e].tolist()})
    rng.shuffle(jobs)
    return jobs[:max_runs]


def process_clip(args, meta, jobs, fx, bb, rng_np, sheet: list) -> dict | None:
    """Decode a clip, apply the planned modifications and extract features."""
    cap = cv2.VideoCapture(str(args.data / meta["mp4"]))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = meta["fps"]
    need: dict[int, list[tuple[int, int]]] = defaultdict(list)  # frame -> [(job, sample)]
    for j, job in enumerate(jobs):
        for k, f in enumerate(job["frames"]):
            need[f].append((j, k))
        if job["mode"] in ("add", "remove"):
            v = rng_np
            job["p"] = {"freq": float(v.uniform(1.5, 4.0)), "phase": float(v.uniform(0, 1)),
                        "pattern": str(v.choice(["alternate", "double", "sync"])),
                        "colour": [{"L": "blue", "R": "blue"}, {"L": "red", "R": "blue"}, {"L": "red", "R": "red"}][int(v.integers(3))],
                        "width": float(v.uniform(0.35, 0.8)), "height": float(v.uniform(0.05, 0.12)),
                        "top": float(v.uniform(0.0, 0.08)), "offset": float(v.uniform(-0.1, 0.1)),
                        "gain": float(v.uniform(0.55, 1.0)), "soften": float(v.uniform(0.5, 1.5)), "night": False}
    # Pass 1 (remove jobs): box-aligned low-percentile references per chunk of 16 samples.
    patches: dict[tuple[int, int], np.ndarray] = {}
    if any(j["mode"] == "remove" for j in jobs):
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for j, k in need.get(f_idx, []):
                if jobs[j]["mode"] == "remove":
                    bx = np.array(jobs[j]["boxes"][k]) * [W, H, W, H]
                    a, b, c, d = _roi(bx, (H, W))
                    if c - a >= 2 and d - b >= 2:
                        patches[(j, k)] = cv2.resize(frame[b:d, a:c], REF_SIZE, interpolation=cv2.INTER_AREA)
            f_idx += 1
        cap.release()
        for j, job in enumerate(jobs):
            if job["mode"] != "remove":
                continue
            refs = {}
            n = len(job["frames"])
            for c0 in range(0, n, 16):
                ks = [k for k in range(c0, min(n, c0 + 16)) if (j, k) in patches]
                if ks:
                    ref = np.percentile(np.stack([patches[(j, k)] for k in ks]), REF_PERCENTILE, axis=0).astype(np.uint8)
                    for k in range(c0, min(n, c0 + 16)):
                        refs[k] = ref
            job["refs"] = refs
        cap = cv2.VideoCapture(str(args.data / meta["mp4"]))
    # Pass 2: modify the sampled frame and the previous frame, crop, extract.
    ids, frames, boxes, crops, grids, light, vtype, keys = [], [], [], [], [], [], [], []
    prev, f_idx = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for j, k in need.get(f_idx, []):
            job = jobs[j]
            bx = tuple(np.array(job["boxes"][k]) * [W, H, W, H])
            job["p"]["night"] = bool(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2].mean() < 70)
            variants = []
            if job["mode"] == "add":
                cur = paint_beacon(bb, frame, bx, f_idx / fps, job["p"], rng_np)
                prv = paint_beacon(bb, prev, bx, (f_idx - 1) / fps, job["p"], rng_np) if prev is not None else None
                variants.append(("add", 1, 1, cur, prv))
            else:
                ref = job.get("refs", {}).get(k)
                if ref is None:
                    continue
                cur = paste_reference(frame, bx, ref)
                prv = paste_reference(prev, bx, ref) if prev is not None else None
                variants.append(("remove", 2, 0, cur, prv))
                cur2 = paint_beacon(bb, cur, bx, f_idx / fps, job["p"], rng_np)
                prv2 = paint_beacon(bb, prv, bx, (f_idx - 1) / fps, job["p"], rng_np) if prv is not None else None
                variants.append(("readd", 3, 1, cur2, prv2))
            for name, code, lab, cur, prv in variants:
                crop = expand_crop(cur, bx)
                if crop is None:
                    continue
                ids.append(job["tid"] * 10 + code)
                frames.append(f_idx)
                boxes.append(job["boxes"][k])
                crops.append(crop)
                grids.append(flicker_grid(cur, prv, bx))
                light.append(lab)
                vtype.append(job["type"])
                if len(sheet) < 600 and k % 5 == 0:
                    orig = expand_crop(frame, bx)
                    sheet.append((meta["id"], name, orig.copy(), crop.copy()))
        prev = frame
        f_idx += 1
    cap.release()
    if not ids:
        return None
    feats = fx(crops, track_ids=ids)
    feats = np.concatenate([feats, np.stack(grids)], axis=1)
    return {"ids": np.array(ids, np.int32), "frames": np.array(frames, np.int32), "boxes": np.array(boxes, np.float32),
            "feats": feats.astype(np.float16), "light": np.array(light, np.int8), "type": np.array(vtype, np.int8),
            "step": int(max(1, round(fps / 15.0)))}


def contact_sheet(sheet: list, path: Path, n: int = 24, seed: int = 0) -> None:
    """Grid of original | modified crop pairs (half add, half remove)."""
    rng = random.Random(seed)
    pick = []
    for mode, share in (("add", n // 4), ("readd", n // 4), ("remove", n - 2 * (n // 4))):
        pool = [s for s in sheet if s[1] == mode]
        pick += rng.sample(pool, min(len(pool), share))
    tiles = []
    for clip, mode, a, b in pick:
        pair = np.concatenate([cv2.resize(a, (160, 120)), cv2.resize(b, (160, 120))], 1)
        cv2.putText(pair, f"{clip} {mode}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(pair)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i : i + 4], 1) for i in range(0, len(tiles), 4)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    """Plan, modify and featurise the paired windows of all training clips."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="grid features of the original tracks (frames / boxes)")
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sheet", type=Path, help="contact sheet JPEG of original vs modified crops")
    parser.add_argument("--max-runs-per-clip", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng, rng_np = random.Random(args.seed), np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fx = FeatureExtractor(load_student(args.student, device), device, extended_flash=True)
    bb = _beacon()
    intervals, active = load_light_intervals(args.data)
    annotations = load_annotations(args.data)
    sheet: list = []
    stats = defaultdict(int)
    for feat_file in sorted(args.features.glob("*.npz")):
        meta = json.loads((args.tracks / f"{feat_file.stem}.json").read_text())
        if meta["split"] != "train" or meta["klasa"] == "sygnalizacja_swietlna":
            continue
        target = args.out / f"{feat_file.stem}.npz"
        if target.exists():
            continue
        z = np.load(feat_file)
        jobs = plan_clip(meta, z, annotations, intervals, active, rng, args.max_runs_per_clip)
        if not jobs:
            continue
        res = process_clip(args, meta, jobs, fx, bb, rng_np, sheet)
        if res is None:
            continue
        np.savez_compressed(target, **res)
        counts = {m: int(((res["ids"] % 10) == c).sum()) for m, c in (("add", 1), ("remove", 2), ("readd", 3))}
        for m, c in counts.items():
            stats[m] += c
        print(meta["id"], counts, flush=True)
    print("total samples", dict(stats), flush=True)
    if args.sheet and sheet:
        contact_sheet(sheet, args.sheet, seed=args.seed)


if __name__ == "__main__":
    main()
