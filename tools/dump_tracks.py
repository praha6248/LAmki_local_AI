"""Dump per-track, per-frame features to CSV - the raw material for calibrating thresholds.

    uv run python tools/dump_tracks.py --split valid                  # all valid clips of wideo/dlugie
    uv run python tools/dump_tracks.py --video clip.mp4               # one file

Every row: clip, label (emergency / warning / ''), frame, track_id, box, vehicle type + confidence,
flashing colour, score, cascade stage (T1/T2/T3), frequency, alternating, light-bar size vs vehicle,
the decision's rejection reason and whether the track is active. Open it in pandas and look at
where positives and negatives separate (e.g. score / freq_hz / lb_rel_width histograms per label).
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evd.config import DEFAULT_DATASET
from src.evd.main import Pipeline, add_common_args, build_config

FIELDS = ["clip", "label", "klasa", "frame", "track_id", "x1", "y1", "x2", "y2", "det_conf", "type", "type_conf",
          "color", "score", "stage", "freq_hz", "transitions", "alternating", "lb_rel_width", "lb_aspect",
          "reason", "active"]


def clips(a):
    if a.video:
        return [(Path(a.video), "", "")]
    ds = Path(a.dataset)
    rows = list(csv.DictReader(open(ds / "wideo" / a.set / "manifest.csv", encoding="utf-8")))
    if a.split != "all":
        rows = [r for r in rows if r["podzial"] == a.split]
    if a.limit:
        rows = rows[:a.limit]
    return [(ds / "wideo" / a.set / r["plik"], r["rodzaj_lampy_docelowej"], r["klasa"]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="single MP4 instead of the dataset")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--set", default="dlugie")
    ap.add_argument("--split", default="valid", help="train / valid / test / all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "output" / "tracks.csv"))
    add_common_args(ap)
    a = ap.parse_args()

    pipe = Pipeline(build_config(a))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        items = clips(a)
        for i, (path, label, klasa) in enumerate(items, 1):
            def hook(_frame, st, path=path, label=label, klasa=klasa):
                for t in st["tracks"]:
                    x1, y1, x2, y2 = t["box"]
                    lb = t.get("lightbar")
                    rel = asp = ""
                    if lb:
                        rel = round((lb[2] - lb[0]) / max(1, x2 - x1), 3)
                        asp = round((lb[2] - lb[0]) / max(1, lb[3] - lb[1]), 2)
                    w.writerow({"clip": path.name, "label": label, "klasa": klasa, "frame": st["frame_index"],
                                "track_id": t["id"], "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                "det_conf": t["det_conf"], "type": t["type"], "type_conf": t["type_conf"],
                                "color": t["color"], "score": t["score"], "stage": t["stage"],
                                "freq_hz": t["freq_hz"], "transitions": t["transitions"],
                                "alternating": int(t["alternating"]), "lb_rel_width": rel, "lb_aspect": asp,
                                "reason": t["reason"], "active": int(t["active"])})
                return True
            pipe.process(path, write_video=False, json_path=None, verbose=False, hook=hook)
            print(f"[{i}/{len(items)}] {path.name}", flush=True)
    print(f"CSV: {a.out}")


if __name__ == "__main__":
    main()
