"""Probe for rolling-shutter LED banding inside lamp regions of real clips (item c1).

PWM-driven LED beacons read out by a rolling-shutter sensor produce horizontal
bands within a single frame. This probe measures whether such row-wise
structure is visible in our long clips at their native resolution and
compression.

For every labelled lamp phase (``lampa/wideo/dlugie/lampy_na_klatkach.jsonl``,
``on`` / ``off``) the target vehicle track is located (closest track to the
manual vehicle boxes), the lamp region is estimated from the on-frames of the
clip (box-relative position of the strongest blob of the labelled colour) and
the following metrics are measured on the luminance and colour-chroma patch:

* ``aniso``: ``log(E_v / E_h)``, high-pass energy across rows versus across
  columns (horizontal bands raise the vertical energy only);
* ``rowper``: peak-to-mean ratio of the spectrum of the detrended row profile
  for periods of 2..12 rows;
* ``zc``: sign changes of the detrended row profile per row.

The same metrics are taken from the brightest red / white blob of the other
tracks in the frame (tail, brake and head lights) as a "steady light"
reference. Results go to a JSON file plus an upscaled montage of the patches
for visual inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

COLOR_CHROMA = {
    "blue": lambda b, g, r: b - 0.5 * (r + g),
    "red": lambda b, g, r: r - 0.5 * (g + b),
    "amber": lambda b, g, r: 0.5 * (r + g) - b,
}


def _iou(a, b) -> float:
    """IoU of two xyxy boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def banding_metrics(patch: np.ndarray) -> dict[str, float]:
    """Row-structure metrics of a single-channel float patch (rows x cols)."""
    h, w = patch.shape
    out = {"h": float(h), "w": float(w), "aniso": 0.0, "rowper": 0.0, "zc": 0.0, "period": 0.0}
    if h < 6 or w < 3:
        return out
    p = patch.astype(np.float32)
    k = 5
    ev = float(((p - cv2.blur(p, (1, k), borderType=cv2.BORDER_REFLECT)) ** 2).mean())
    eh = float(((p - cv2.blur(p, (k, 1), borderType=cv2.BORDER_REFLECT)) ** 2).mean())
    out["aniso"] = float(np.log((ev + 1e-3) / (eh + 1e-3)))
    prof = p.mean(1)
    trend = np.convolve(np.pad(prof, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    d = prof - trend
    if h >= 8:
        spec = np.abs(np.fft.rfft(d * np.hanning(h))) ** 2
        freqs = np.fft.rfftfreq(h)
        sel = (freqs >= 1 / 12) & (freqs <= 0.5)
        if sel.sum() >= 2 and spec[1:].mean() > 0:
            i = int(np.argmax(np.where(sel, spec, -1)))
            out["rowper"] = float(spec[i] / (spec[1:].mean() + 1e-9))
            out["period"] = float(1.0 / freqs[i]) if freqs[i] > 0 else 0.0
    out["zc"] = float((np.diff(np.sign(d)) != 0).sum()) / h
    return out


def _blob_box(chroma: np.ndarray, value: np.ndarray, pad: int = 2):
    """Box of the strongest compact chroma blob in a patch (or ``None``)."""
    score = np.clip(chroma, 0, None) * (value / 255.0)
    if score.max() <= 8:
        return None
    thr = 0.5 * score.max()
    m = (score >= thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    best = 1 + int(np.argmax([score[lab == i].sum() for i in range(1, n)]))
    x, y, w, h = st[best, :4]
    H, W = chroma.shape
    return max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)


def _patch_channels(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: str):
    """Return ``(luma, chroma)`` float patches of a frame region."""
    sub = frame[y0:y1, x0:x1].astype(np.float32)
    b, g, r = sub[..., 0], sub[..., 1], sub[..., 2]
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    return luma, COLOR_CHROMA[color](b, g, r)


def main() -> None:
    """Run the probe over all labelled lamp phases of the long clips."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="../dataset_ujednolicony")
    ap.add_argument("--tracks", default="../cache/tracks")
    ap.add_argument("--out", default="../cache/c1_banding")
    ap.add_argument("--min-rows", type=int, default=8, help="minimum lamp patch height (rows)")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    phases = [json.loads(l) for l in open(data / "lampa/wideo/dlugie/lampy_na_klatkach.jsonl")]
    veh = defaultdict(list)
    for l in open(data / "pojazd/wideo/klatki_pojazdow.jsonl"):
        r = json.loads(l)
        for o in r["objects"]:
            veh[r["id"]].append((r["timestamp_s"], o["xyxy_norm"]))
    manifest = {r["id"]: r for r in csv.DictReader(open(data / "wideo/dlugie/manifest.csv"))}
    by_clip = defaultdict(list)
    for p in phases:
        by_clip[p["clip_id"]].append(p)

    rows, tiles = [], []
    for clip, items in sorted(by_clip.items()):
        tp = Path(args.tracks) / f"{clip}.json"
        if not tp.exists() or not veh.get(clip):
            continue
        tr = json.load(open(tp))
        fps = float(tr["fps"])
        frames = {fr["f"]: fr["objs"] for fr in tr["frames"]}
        # Target track id: the one with the best IoU with the manual vehicle boxes.
        votes = defaultdict(float)
        for t, box in veh[clip]:
            for o in frames.get(int(round(t * fps)), []):
                votes[o["id"]] += _iou(o["box"], box)
        if not votes:
            continue
        tid = max(votes, key=votes.get)
        color = items[0]["color"]
        cap = cv2.VideoCapture(str(data / items[0]["mp4"]))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        want = {int(round(p["timestamp_s"] * fps)): p for p in items}
        grabbed = {}
        idx = 0
        last = max(want)
        while idx <= last:
            ok, fr = cap.read()
            if not ok:
                break
            if idx in want:
                grabbed[idx] = fr
            idx += 1
        cap.release()
        # Box-relative lamp position from on-frames.
        rel = []
        for f, p in want.items():
            if p["state"] != "on" or f not in grabbed:
                continue
            obj = next((o for o in frames.get(f, []) if o["id"] == tid), None)
            if obj is None:
                continue
            bx = np.array(obj["box"]) * [W, H, W, H]
            x0, y0, x1, y1 = (int(round(v)) for v in bx)
            luma, chroma = _patch_channels(grabbed[f], x0, y0, x1, y1, color)
            v = grabbed[f][y0:y1, x0:x1].max(2).astype(np.float32)
            bb = _blob_box(chroma, v)
            if bb is None:
                continue
            bw, bh = max(1, x1 - x0), max(1, y1 - y0)
            rel.append([bb[0] / bw, bb[1] / bh, bb[2] / bw, bb[3] / bh])
        if not rel:
            continue
        rel = np.median(np.array(rel), 0)
        for f, p in sorted(want.items()):
            if f not in grabbed:
                continue
            fr = grabbed[f]
            objs = frames.get(f, [])
            obj = next((o for o in objs if o["id"] == tid), None)
            if obj is None:
                continue
            bx = np.array(obj["box"]) * [W, H, W, H]
            bw, bh = bx[2] - bx[0], bx[3] - bx[1]
            x0, y0 = int(bx[0] + rel[0] * bw), int(bx[1] + rel[1] * bh)
            x1, y1 = int(np.ceil(bx[0] + rel[2] * bw)), int(np.ceil(bx[1] + rel[3] * bh))
            if y1 - y0 < args.min_rows:
                c = (y0 + y1) // 2
                y0, y1 = max(0, c - args.min_rows // 2), min(H, c + args.min_rows // 2)
            x0, x1 = max(0, x0), min(W, max(x1, x0 + 3))
            luma, chroma = _patch_channels(fr, x0, y0, x1, y1, color)
            row = {"clip": clip, "frame": f, "state": p["state"], "kind": "beacon", "color": color,
                   "res": f"{W}x{H}", "split": p["podzial"]}
            for name, ch in (("y", luma), ("c", chroma)):
                for k, v in banding_metrics(ch).items():
                    row[f"{name}_{k}"] = v
            rows.append(row)
            if len(tiles) < 400:
                tiles.append((row, fr[y0:y1, x0:x1].copy()))
            # Steady reference: brightest red (tail/brake) or white blob of other tracks.
            for o in objs:
                if o["id"] == tid:
                    continue
                ob = np.array(o["box"]) * [W, H, W, H]
                ox0, oy0, ox1, oy1 = (int(round(v)) for v in ob)
                ox0, oy0, ox1, oy1 = max(0, ox0), max(0, oy0), min(W, ox1), min(H, oy1)
                if ox1 - ox0 < 6 or oy1 - oy0 < 6:
                    continue
                sub = fr[oy0:oy1, ox0:ox1]
                for kind, ccol in (("taillight", "red"), ("headlight", None)):
                    s = sub.astype(np.float32)
                    vmax = s.max(2)
                    ch = COLOR_CHROMA["red"](s[..., 0], s[..., 1], s[..., 2]) if ccol else vmax - 200
                    bb = _blob_box(ch, vmax)
                    if bb is None:
                        continue
                    a0, b0, a1, b1 = bb
                    if b1 - b0 < args.min_rows:
                        c = (b0 + b1) // 2
                        b0, b1 = max(0, c - args.min_rows // 2), min(sub.shape[0], c + args.min_rows // 2)
                    luma, chroma = _patch_channels(sub, a0, b0, a1, b1, "red")
                    r2 = {"clip": clip, "frame": f, "state": "steady", "kind": kind, "color": "red",
                          "res": f"{W}x{H}", "split": p["podzial"]}
                    for name, chn in (("y", luma), ("c", chroma)):
                        for k, v in banding_metrics(chn).items():
                            r2[f"{name}_{k}"] = v
                    rows.append(r2)
                break  # one reference vehicle per frame
        print(clip, color, f"{W}x{H}", "track", tid, "rel", np.round(rel, 2), flush=True)

    json.dump(rows, open(out / "probe_rows.json", "w"))
    # Montage: on / off beacon patches upscaled 8x (nearest) for visual inspection.
    for state in ("on", "off"):
        sel = [t for r, t in tiles if r["state"] == state][:60]
        cells = []
        for t in sel:
            big = cv2.resize(t, (min(t.shape[1] * 8, 240), t.shape[0] * 8), interpolation=cv2.INTER_NEAREST)
            canvas = np.zeros((160, 240, 3), np.uint8)
            canvas[: min(160, big.shape[0]), : big.shape[1]] = big[:160]
            cells.append(canvas)
        while len(cells) % 6:
            cells.append(np.zeros((160, 240, 3), np.uint8))
        if cells:
            grid = np.vstack([np.hstack(cells[i : i + 6]) for i in range(0, len(cells), 6)])
            cv2.imwrite(str(out / f"montage_{state}.png"), grid)
    print("rows", len(rows), "->", out)


if __name__ == "__main__":
    main()
