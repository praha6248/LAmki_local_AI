"""End-to-end evaluation of variant A on synthetic CARLA clips.

Complements ``training/evaluate_e2e.py``: the real test set has only two
clips with an emergency vehicle whose lights are off, while the CARLA set was
generated with controlled light states (``manifest.csv`` column ``ev_lights``,
``coverage_group`` = ``active`` / ``off_parked`` / ``off_driving``).

* ``ev_lights = on``  -> positive clip: an alarm is expected; localisation is
  scored against the ground-truth emergency-vehicle boxes of the per-frame JSONL.
  Clips whose lamp units are visible in under 20 % of the light-on frames
  (``build_sequences.carla_beacon_visibility``) form the separate group
  ``on_weak_beacon`` and are left out of the recall;
* ``ev_lights = off`` -> every alarm is a false alarm;
* ``ev_lights = switch_on / switch_off`` -> lights change during the clip: reported
  as their own groups only (localisation still uses the per-frame light state).

Results are reported per coverage group and per weather. They are kept apart
from the real test numbers (synthetic domain).

Usage::

    python -m training.evaluate_carla --carla ../dataset_syntetyczny/carla_500 --split test \
        --out reports/carla_test.json [--custom NAME:temporal:detector:thr:attack:release:min_updates]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ev_pipeline.variants import EdgeConfig, EmbeddingTemporalDetector
from training.build_sequences import CARLA_MIN_BEACON, carla_beacon_visibility, iou
from training.evaluate_e2e import clip_metrics, run_clip


def ev_boxes(jsonl: Path, w: int, h: int, fps: float) -> dict[int, list[list[float]]]:
    """Pixel boxes of emergency vehicles with active lights, keyed by frame index."""
    out = {}
    for line in jsonl.read_text().splitlines():
        e = json.loads(line)
        boxes = [[o["xyxy_norm"][0] * w, o["xyxy_norm"][1] * h, o["xyxy_norm"][2] * w, o["xyxy_norm"][3] * h]
                 for o in e["objects"] if o.get("emergency") and o.get("lights_active")]
        if boxes:
            out[int(round(e["timestamp_s"] * fps))] = boxes
    return out


def summarise(clips: list[dict]) -> dict:
    """Alarm rate, time to alarm and localisation of a group of clips."""
    ttal = [c["first_alarm_s"] for c in clips if c["first_alarm_s"] is not None]
    hits, total = sum(c.get("loc_hits", 0) for c in clips), sum(c.get("loc_total", 0) for c in clips)
    return {"n": len(clips), "alarm_rate": float(np.mean([c["alarm"] for c in clips])) if clips else None,
            "median_time_to_alarm_s": float(np.median(ttal)) if ttal else None,
            "localisation_recall_iou30": hits / total if total else None}


def main() -> None:
    """Run the configurations over the CARLA clips of one split and write the report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--carla", type=Path, required=True, help="CARLA dataset root (with manifest.csv)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--min-alarm-frames", type=int, default=3)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--custom", nargs="+", default=[],
                        help="variant-A configs NAME:temporal:detector_model:threshold:attack:release:min_updates")
    args = parser.parse_args()
    configurations = {EdgeConfig.temporal: {}}
    if args.custom:
        configurations = {}
        for spec in args.custom:
            parts = spec.split(":")
            name, temporal, det, thr, attack, release, min_updates = parts[:7]
            min_tp = float(parts[7]) if len(parts) >= 8 else 0.0
            configurations[name] = {"temporal": temporal, "detector_model": det, "threshold": float(thr),
                                    "attack": int(attack), "release": int(release), "min_updates": int(min_updates),
                                    "min_type_prob": min_tp, "min_light_prob": float(parts[8]) if len(parts) >= 9 else 0.0}
    with open(args.carla / "manifest.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == args.split]

    report = {}
    vehicle_cache = {}
    for variant, options in configurations.items():
        detector = EmbeddingTemporalDetector(EdgeConfig(models_dir=args.models, detector_device=args.device,
                                                        embed_device=args.device, **options))
        per_clip = {}
        for r in rows:
            res = run_clip(detector, args.carla / r["mp4"], args.max_frames,
                           vehicle_cache if len(configurations) > 1 else None)
            cm = clip_metrics(res, args.min_alarm_frames)
            cm.update(group=r["coverage_group"] if r["ev_lights"] in ("on", "off") else r["ev_lights"],
                      beacon_visibility=carla_beacon_visibility(args.carla / r["frame_annotations"]), weather=r["weather"], scenario=r["scenario"], lights=r["ev_lights"])
            if r["ev_lights"] != "off":
                w, h = res["size"]
                gt = ev_boxes(args.carla / r["frame_annotations"], w, h, res["fps"])
                cm["loc_total"] = sum(len(b) for f, b in gt.items() if f < len(res["frames"]))
                cm["loc_hits"] = sum(any(iou(d[0], g) >= 0.3 for d in res["frames"][f])
                                     for f, b in gt.items() if f < len(res["frames"]) for g in b)
            if r["ev_lights"] == "on" and (cm["beacon_visibility"] or 0.0) < CARLA_MIN_BEACON:
                cm["group"], cm["lights"] = "on_weak_beacon", "on_weak_beacon"
            per_clip[r["id"]] = cm
        groups, weather = defaultdict(list), defaultdict(list)
        for c in per_clip.values():
            groups[c["group"]].append(c)
            weather[f"{c['weather']}/{c['lights']}"].append(c)
        on = [c for c in per_clip.values() if c["lights"] == "on"]
        off = [c for c in per_clip.values() if c["lights"] == "off"]
        report[variant] = {"split": args.split, "options": options,
                           "recall_lights_on": summarise(on)["alarm_rate"],
                           "false_alarm_rate_lights_off": summarise(off)["alarm_rate"],
                           "by_group": {g: summarise(c) for g, c in sorted(groups.items())},
                           "by_weather": {g: summarise(c) for g, c in sorted(weather.items())},
                           "clips": per_clip}
        print(variant, json.dumps({k: v for k, v in report[variant].items() if k not in ("clips", "by_weather")}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
