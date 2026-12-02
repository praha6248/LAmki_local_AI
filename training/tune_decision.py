"""Tune the per-track decision (threshold, hysteresis, minimum track age) on the valid videos.

Stage ``record`` runs a variant-A detector once over the valid clips and
stores, for every temporal update, ``(frame, track, score)`` plus the track
boxes of every frame. Stage ``search`` replays these scores through the same
asymmetric hysteresis with many parameter sets and reports clip-level
metrics (same definitions as :mod:`training.evaluate_e2e`), so the grid
search costs seconds instead of hours. Only the valid split is used here.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from ev_pipeline.variants import EdgeConfig, EmbeddingTemporalDetector
from ev_pipeline.video_io import VideoSource
from training.build_sequences import iou


LIGHT_LABELS = Path("labels/light_state_long.csv")


def load_light_labels(path: Path = LIGHT_LABELS) -> dict[str, str]:
    """Manual light-state labels of long clips (``training/label_lights.py``), if present."""
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {r["id"]: r["label"] for r in csv.DictReader(fh)}


def long_clip_kind(row: dict, labels: dict[str, str]) -> str:
    """``positive`` (lights on), ``inactive`` (emergency vehicle, lights off) or ``unknown``."""
    if row["sygnaly_pojazdu"] == "active" or labels.get(row["id"]) == "active":
        return "positive"
    return "inactive" if labels.get(row["id"]) == "inactive" else "unknown"


def clips_of(data: Path, split: str, labels: dict[str, str] | None = None) -> list[tuple[str, str, str]]:
    """``(id, path, kind)`` of the long clips and intersections of a split."""
    labels = load_light_labels() if labels is None else labels
    with open(data / "wideo/dlugie/manifest.csv", newline="") as fh:
        long_rows = [r for r in csv.DictReader(fh) if r["podzial"] == split]
    with open(data / "wideo/skrzyzowania/manifest.csv", newline="") as fh:
        int_rows = [r for r in csv.DictReader(fh) if r["podzial"] == split]
    out = [(r["id"], r["plik"], long_clip_kind(r, labels)) for r in long_rows]
    return out + [(r["id"], r["plik"], "negative") for r in int_rows]


def record(args: argparse.Namespace) -> None:
    """Run the detector and log every temporal update and the track boxes."""
    cfg = EdgeConfig(models_dir=args.models, detector_device="CPU", embed_device="CPU", temporal=args.temporal,
                     detector_model=args.detector_model, threshold=2.0)  # threshold > 1: never active, log only
    det = EmbeddingTemporalDetector(cfg)
    out = {}
    for cid, rel, kind in clips_of(args.data, args.split)[: args.max_clips or None]:
        boxes, updates, seen = [], [], {}
        with VideoSource(args.data / rel) as src:
            det.start_video(src.info.fps)
            for i, frame in enumerate(src):
                if i >= args.max_frames:
                    break
                det.detect(frame)
                boxes.append({tid: tuple(map(float, d["box"])) for tid, d in det.track_debug.items()})
                for tid, d in det.track_debug.items():
                    if d["updates"] > seen.get(tid, 0):   # a new temporal decision of this track
                        seen[tid] = d["updates"]
                        updates.append((i, tid, float(d["score"]), float(d["emergency_prob"]), float(d["light_prob"])))
            fps, size = src.info.fps, (src.info.width, src.info.height)
        out[cid] = {"kind": kind, "fps": fps, "size": size, "n": len(boxes), "updates": updates, "boxes": boxes}
        print(cid, kind, len(boxes), "frames", len(updates), "updates", flush=True)
    args.out.write_bytes(pickle.dumps(out))


def simulate(rec: dict, thr: float, attack: int, release: int, min_updates: int, min_type_prob: float = 0.0,
             min_light_prob: float = 0.0) -> list[set]:
    """Active track ids per frame for one parameter set."""
    per_frame: dict[int, list] = defaultdict(list)
    for item in rec["updates"]:
        f, tid, s = item[0], item[1], item[2]
        p_em = item[3] if len(item) >= 4 else 1.0
        p_l = item[4] if len(item) >= 5 else 1.0
        per_frame[f].append((tid, s if p_em >= min_type_prob and p_l >= min_light_prob else 0.0))
    state: dict = {}
    active_now: set = set()
    out = []
    for f in range(rec["n"]):
        for tid, s in per_frame.get(f, []):
            st = state.setdefault(tid, [0, 0, 0, False])   # above, below, updates, active
            st[2] += 1
            if s >= thr:
                st[0], st[1] = st[0] + 1, 0
            else:
                st[1], st[0] = st[1] + 1, 0
            if not st[3] and st[0] >= attack and st[2] >= min_updates:
                st[3] = True
            elif st[3] and st[1] >= release:
                st[3] = False
        alive = set(rec["boxes"][f])
        active_now = {t for t, st in state.items() if st[3] and t in alive}
        out.append(active_now)
    return out


def metrics(recs: dict, params: tuple, annotations: dict, min_alarm_frames: int = 3) -> dict:
    """Clip recall, false alarms, time to alarm and localisation recall of one parameter set."""
    pos, neg, inactive, ttal, fa_events, neg_s, hits, total = [], [], [], [], 0, 0.0, 0, 0
    for cid, rec in recs.items():
        act = simulate(rec, *params)
        alarm = np.array([len(a) > 0 for a in act])
        run, first = 0, None
        for i, a in enumerate(alarm):
            run = run + 1 if a else 0
            if run >= min_alarm_frames and first is None:
                first = (i - min_alarm_frames + 1) / rec["fps"]
        if rec["kind"] == "positive":
            pos.append(first is not None)
            if first is not None:
                ttal.append(first)
            w, h = rec["size"]
            for ann in annotations.get(cid, []):
                f = int(round(ann["timestamp_s"] * rec["fps"]))
                if f >= len(act):
                    continue
                for obj in ann["objects"]:
                    gt = [obj["xyxy_norm"][0] * w, obj["xyxy_norm"][1] * h, obj["xyxy_norm"][2] * w, obj["xyxy_norm"][3] * h]
                    total += 1
                    hits += any(iou(rec["boxes"][f][t], gt) >= 0.3 for t in act[f])
        elif rec["kind"] == "inactive":
            inactive.append(first is not None)
        elif rec["kind"] == "negative":
            neg.append(first is not None)
            fa_events += int(np.sum(np.diff(alarm.astype(int)) == 1) + (alarm[0] if len(alarm) else 0))
            neg_s += rec["n"] / rec["fps"]
    return {"clip_recall": float(np.mean(pos)), "neg_clip_fa": float(np.mean(neg)), "fa_events_per_min": fa_events / max(neg_s / 60, 1e-6),
            "median_ttal_s": float(np.median(ttal)) if ttal else None, "loc_recall": hits / max(total, 1), "n_pos": len(pos), "n_neg": len(neg),
            "inactive_fa": float(np.mean(inactive)) if inactive else 0.0, "n_inactive": len(inactive)}


def search(args: argparse.Namespace) -> None:
    """Grid search and print the best parameter sets."""
    recs = pickle.loads(args.out.read_bytes())
    annotations: dict = defaultdict(list)
    for line in (args.data / "pojazd/wideo/klatki_pojazdow.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["podzial"] == args.split:
            annotations[e["id"]].append(e)
    type_gates = tuple(args.type_gates) if args.type_gates else (0.0,)
    light_gates = tuple(args.light_gates) if args.light_gates else (0.0,)
    grid = itertools.product(
        np.round(np.arange(args.min_threshold, 0.96, 0.05), 2),
        (1, 2, 3, 4),
        (3, 5, 8, 12),
        (1, 2, 4, 6),
        type_gates,
        light_gates,
    )
    rows = []
    for params in grid:
        m = metrics(recs, tuple(params), annotations)
        # Objective: clip recall, penalised by false alarms on ordinary traffic and on
        # emergency vehicles with lights off (manual labels, if any).
        m["objective"] = (m["clip_recall"] - args.fa_weight * (m["neg_clip_fa"] + m["inactive_fa"])
                          - 0.05 * m["fa_events_per_min"] + 0.1 * m["loc_recall"])
        rows.append((dict(zip(("threshold", "attack", "release", "min_updates", "min_type_prob", "min_light_prob"), map(float, params))), m))
    rows.sort(key=lambda r: -r[1]["objective"])
    for p, m in rows[:10]:
        print(p, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})
    args.result.write_text(json.dumps([{"params": p, "valid": m} for p, m in rows[:50]], indent=1))


def main() -> None:
    """Parse arguments and run a stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["record", "search"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--temporal", default=EdgeConfig.temporal)
    parser.add_argument("--detector-model", default=EdgeConfig.detector_model)
    parser.add_argument("--split", default="valid")
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--fa-weight", type=float, default=0.5)
    parser.add_argument("--min-threshold", type=float, default=0.3,
                        help="lowest decision threshold of the grid (tcn2d scores are lower; keep it above its frozen-window score)")
    parser.add_argument("--type-gates", type=float, nargs="+", default=[0.0],
                        help="candidate min_type_prob gates on p_emergency (e.g. 0.0 0.75 0.80 0.85 0.90)")
    parser.add_argument("--light-gates", type=float, nargs="+", default=[0.0],
                        help="candidate min_light_prob gates on p_light (e.g. 0.0 0.3 0.5 0.7)")
    parser.add_argument("--out", type=Path, required=True, help="pickle with the recorded scores")
    parser.add_argument("--result", type=Path, default=Path("reports/decision_tuning.json"))
    args = parser.parse_args()
    record(args) if args.stage == "record" else search(args)


if __name__ == "__main__":
    main()
