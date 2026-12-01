"""End-to-end evaluation of complete OpenVINO pipelines on the test videos.

For each variant the full pipeline (decode -> detect -> track -> paths ->
decision) is run on:

* positive clips: long test clips with ``sygnaly_pojazdu=active`` or a manual
  ``active`` label (``labels/light_state_long.csv``, ``training/label_lights.py``);
* negative clips: test intersection videos (ordinary traffic);
* inactive clips: long clips manually labelled ``inactive`` (emergency vehicle,
  lights off) - every alarm there is a false alarm;
* remaining long test clips (light state unknown) - alarm rate only.

Reported: clip-level detection (alarm = at least ``--min-alarm-frames``
frames with an active emergency vehicle), time to first alarm, frame-level
localisation recall against annotated vehicle boxes in active clips, false
alarm rate on intersections and the wall-clock pipeline FPS.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ev_pipeline.variants import EdgeConfig, build_detector
from training.tune_decision import load_light_labels, long_clip_kind
from ev_pipeline.video_io import VideoSource
from training.build_sequences import iou


def run_clip(detector, path: Path, max_frames: int) -> dict:
    """Run a detector over one video and collect per-frame results and timing."""
    frames, times = [], []
    with VideoSource(path) as src:
        detector.start_video(src.info.fps)
        fps = src.info.fps
        w, h = src.info.width, src.info.height
        t_prev = time.perf_counter()
        for i, frame in enumerate(src):
            if i >= max_frames:
                break
            dets = detector.detect(frame)
            now = time.perf_counter()
            times.append(now - t_prev)
            t_prev = now
            frames.append([(d.box_2d, d.lightbar_box_2d, d.confidence) for d in dets])
    return {"frames": frames, "fps": fps, "size": (w, h), "times": times}


def clip_metrics(res: dict, min_frames: int) -> dict:
    """Alarm flag, first alarm time and alarm statistics of one clip."""
    active = np.array([len(f) > 0 for f in res["frames"]])
    run, first = 0, None
    for i, a in enumerate(active):
        run = run + 1 if a else 0
        if run >= min_frames and first is None:
            first = (i - min_frames + 1) / res["fps"]
    edges = int(np.sum(np.diff(active.astype(int)) == 1) + (active[0] if len(active) else 0))
    return {"alarm": first is not None, "first_alarm_s": first, "alarm_frame_frac": float(active.mean()) if len(active) else 0.0, "alarm_events": edges, "duration_s": len(active) / res["fps"]}


def main() -> None:
    """Parse arguments, run all variants and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--variants", nargs="+", default=["A-tcn", "A-gru", "B", "B-fusion", "B-noprior", "K"])
    parser.add_argument("--thresholds", type=Path, help="evaluate_compare output with tuned thresholds")
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--min-alarm-frames", type=int, default=3)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--custom", nargs="+", default=[],
                        help="variant-A configs NAME:temporal:detector_model:threshold:attack:release:min_updates")
    args = parser.parse_args()
    custom = {}
    for spec in args.custom:
        name, temporal, det, thr, attack, release, min_updates = spec.split(":")
        custom[name] = {"temporal": temporal, "detector_model": det, "threshold": float(thr),
                        "attack": int(attack), "release": int(release), "min_updates": int(min_updates)}
    args.variants = [v for v in args.variants if v != "none"] + list(custom)

    with open(args.data / "wideo/dlugie/manifest.csv", newline="") as fh:
        long_rows = [r for r in csv.DictReader(fh) if r["podzial"] == "test"]
    with open(args.data / "wideo/skrzyzowania/manifest.csv", newline="") as fh:
        int_rows = [r for r in csv.DictReader(fh) if r["podzial"] == "test"]
    labels = load_light_labels()
    clips = [(r["id"], r["plik"], long_clip_kind(r, labels)) for r in long_rows]
    clips += [(r["id"], r["plik"], "negative") for r in int_rows]
    boxes = defaultdict(list)
    for line in (args.data / "pojazd/wideo/klatki_pojazdow.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["podzial"] == "test":
            boxes[e["id"]].append(e)
    tuned = json.loads(args.thresholds.read_text()) if args.thresholds else {}
    name_map = {"A-tcn": "A-TCN", "A-gru": "A-GRU", "B": "B-prior", "B-fusion": "B-fusion", "B-noprior": "B-light", "K": "K"}

    report = {}
    for variant in args.variants:
        if variant in custom:
            c = custom[variant]
            cfg = EdgeConfig(models_dir=args.models, detector_device=args.device, embed_device=args.device, detect_every=1, **c)
            detector, thr = build_detector("A", cfg), c["threshold"]
        elif variant == "K":
            from ev_pipeline.evd_adapter import EvdDetector

            detector, thr = EvdDetector(args.device, args.device), None
        else:
            thr = tuned.get(name_map[variant], {}).get("test_tuned", {}).get("threshold", 0.5)
            base = variant.split("-")[0]
            cfg = EdgeConfig(
                models_dir=args.models,
                detector_device=args.device,
                embed_device=args.device,
                detect_every=1 if base == "A" else 3,
                threshold=thr,
                temporal=variant.split("-")[1] if base == "A" else "tcn",
            )
            detector = build_detector("A" if base == "A" else variant, cfg)
        per_clip, all_times, hits, total = {}, [], 0, 0
        for cid, rel, kind in clips:
            res = run_clip(detector, args.data / rel, args.max_frames)
            all_times += res["times"][5:]
            cm = clip_metrics(res, args.min_alarm_frames)
            cm["kind"] = kind
            if kind == "positive":
                w, h = res["size"]
                for ann in boxes.get(cid, []):
                    f = int(round(ann["timestamp_s"] * res["fps"]))
                    if f >= len(res["frames"]):
                        continue
                    for obj in ann["objects"]:
                        gt = [obj["xyxy_norm"][0] * w, obj["xyxy_norm"][1] * h, obj["xyxy_norm"][2] * w, obj["xyxy_norm"][3] * h]
                        total += 1
                        hits += any(iou(d[0], gt) >= 0.3 for d in res["frames"][f])
            per_clip[cid] = cm
        pos = [c for c in per_clip.values() if c["kind"] == "positive"]
        neg = [c for c in per_clip.values() if c["kind"] == "negative"]
        unk = [c for c in per_clip.values() if c["kind"] == "unknown"]
        inact = [c for c in per_clip.values() if c["kind"] == "inactive"]
        neg_minutes = sum(c["duration_s"] for c in neg) / 60.0
        ttal = [c["first_alarm_s"] for c in pos if c["first_alarm_s"] is not None]
        report[variant] = {
            "threshold": thr,
            "clip_recall": float(np.mean([c["alarm"] for c in pos])),
            "clip_false_alarm_rate": float(np.mean([c["alarm"] for c in neg])),
            "false_alarm_events_per_min": sum(c["alarm_events"] for c in neg) / max(neg_minutes, 1e-6),
            "false_alarm_frame_frac": float(np.mean([c["alarm_frame_frac"] for c in neg])),
            "alarm_rate_unknown_clips": float(np.mean([c["alarm"] for c in unk])) if unk else None,
            "alarm_rate_inactive_clips": float(np.mean([c["alarm"] for c in inact])) if inact else None,
            "n_inactive": len(inact),
            "median_time_to_alarm_s": float(np.median(ttal)) if ttal else None,
            "localisation_recall_iou30": hits / max(total, 1),
            "annotated_boxes": total,
            "pipeline_fps_median": float(1.0 / np.median(all_times)),
            "pipeline_ms_p95": float(np.percentile(all_times, 95) * 1000),
            "clips": per_clip,
            "n_pos": len(pos),
            "n_neg": len(neg),
        }
        print(variant, json.dumps({k: v for k, v in report[variant].items() if k != "clips"}), flush=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
