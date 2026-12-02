"""Turn a small set of real clips into a CARLA-format set for ``build_sequences --synthetic-extra``.

Used for the downloaded, visually verified emergency vehicles with their lights off: the clips get
a ``manifest.csv`` (split per clip), are tracked with ``training/extract_tracks.py --carla`` and then
receive pseudo ground truth: every track whose mean box area is at least ``--min-area-frac`` of the
largest track's becomes the emergency vehicle of the clip (class from the clip list, lights off),
the other tracks stay ordinary vehicles. The clips are emergency-vehicle footage, so the dominant
tracks are the emergency vehicles; check the contact sheet before training.

Stage ``manifest``: write ``manifest.csv`` and symlinks. Stage ``labels``: write the per-frame JSONL
from the tracks (timestamps at the 30 fps the CARLA track extractor assumes).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def manifest(args: argparse.Namespace) -> None:
    """Write ``manifest.csv`` and symlink the clips into ``--out``."""
    spec = json.loads(args.spec.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in spec["clips"]:
        src = (args.root / c["file"]).resolve()
        cid = Path(c["file"]).stem
        link = args.out / c["split"] / src.name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(src)
        rows.append({"id": cid, "split": c["split"], "cls": c["cls"], "ev_lights": c.get("ev_lights", "off"),
                     "mp4": str(link.relative_to(args.out)), "frame_annotations": f"{c['split']}/{cid}.jsonl"})
    with open(args.out / "manifest.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} clips -> {args.out / 'manifest.csv'}")


def labels(args: argparse.Namespace) -> None:
    """Pseudo ground truth from the dominant tracks of each clip."""
    with open(args.out / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        meta = json.loads((args.tracks / f"{r['id']}.json").read_text())
        areas = defaultdict(list)
        for fr in meta["frames"]:
            for o in fr["objs"]:
                b = o["box"]
                areas[o["id"]].append((b[2] - b[0]) * (b[3] - b[1]))
        if not areas:
            print(r["id"], "no tracks")
            continue
        score = {t: float(np.mean(a)) * min(1.0, len(a) / 30) for t, a in areas.items()}
        top = max(score.values())
        ev = {t for t, s in score.items() if s >= args.min_area_frac * top}
        lights = r["ev_lights"] == "on"
        lines = []
        for fr in meta["frames"]:
            objs = []
            for o in fr["objs"]:
                if o["id"] in ev:
                    objs.append({"cls": r["cls"], "track_id": o["id"], "xyxy_norm": o["box"], "emergency": True,
                                 "lights_active": lights, "lamps": [], "lamp_state": "on" if lights else "off"})
                else:
                    objs.append({"cls": "vehicle", "track_id": o["id"], "xyxy_norm": o["box"], "emergency": False})
            lines.append(json.dumps({"id": r["id"], "timestamp_s": round(fr["f"] / meta["fps"], 4), "objects": objs}))
        (args.out / r["frame_annotations"]).write_text("\n".join(lines) + "\n")
        print(r["id"], r["split"], r["cls"], f"{len(ev)} emergency of {len(areas)} tracks")


def main() -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["manifest", "labels"])
    ap.add_argument("--spec", type=Path, help="JSON {'clips': [{'file', 'split', 'cls', 'ev_lights'}]}")
    ap.add_argument("--root", type=Path, help="directory of the source clips")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tracks", type=Path, help="tracks of extract_tracks.py --carla (stage labels)")
    ap.add_argument("--min-area-frac", type=float, default=0.3)
    args = ap.parse_args()
    manifest(args) if args.stage == "manifest" else labels(args)


if __name__ == "__main__":
    main()
