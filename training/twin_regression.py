"""Twin regression test: does the alarm follow the beacon or the vehicle's appearance?

Digital twins render the same scene twice, with the beacon on and off, and differ
only in the lamp pixels (``sim/blender`` passes, Omniverse pilot). A model that
alarms on the "off" twin as often as on the "on" twin reacts to how the vehicle
looks, not to the flashing light. Run this after every model change, before the
real test.

Twin sources:

* ``--manifest ROOT[:SPLIT]``: a CARLA-format set with ``seq`` and ``ev_lights``
  columns (``blender_v2``, ``blender_photo_v1``); clips of one ``seq`` form a group.
* ``--pair OFF.mp4 ON.mp4 [ON2.mp4 ...]``: an explicit group (e.g. the Omniverse pilot).

Per configuration it reports the mean alarm-frame share on "off" and "on" twins,
the share of "off" twins with an alarm and the gap ``on - off``. The test fails
(exit code 1) when a configuration alarms on more than ``--max-off-clips`` of the
"off" twins or the gap is below ``--min-gap``.

Usage::

    python -m training.twin_regression --models models \
        --manifest ../dataset_syntetyczny/blender_v2:test \
        --pair ../dataset_syntetyczny/omniverse_foto/pilot_sprinter/bez_sygnalu.mp4 \
               ../dataset_syntetyczny/omniverse_foto/pilot_sprinter/sygnal.mp4 \
               ../dataset_syntetyczny/omniverse_foto/pilot_sprinter/sygnal_mocny.mp4 \
        --custom current:tcn_lab:DET:0.45:1:12:4 --out reports/twin_regression.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ev_pipeline.variants import EdgeConfig, EmbeddingTemporalDetector
from training.evaluate_e2e import clip_metrics, run_clip
from training.evaluate_lights_off_extra import parse_spec


def manifest_groups(spec: str) -> dict[str, dict[str, list[Path]]]:
    """``ROOT[:SPLIT]`` -> {group: {"off": [...], "on": [...]}} from a CARLA-format manifest."""
    root, _, split = spec.partition(":")
    root = Path(root)
    groups: dict[str, dict[str, list[Path]]] = defaultdict(lambda: {"off": [], "on": []})
    with open(root / "manifest.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            if split and row["split"] != split:
                continue
            state = "on" if row["ev_lights"] == "on" else "off"
            groups[f"{root.name}/{row.get('seq') or row['id']}"][state].append(root / row["mp4"])
    return {g: v for g, v in groups.items() if v["off"] and v["on"]}


def evaluate(detector, groups: dict, max_frames: int, min_alarm_frames: int, cache: dict | None) -> dict:
    """Alarm statistics of one configuration over all twin groups."""
    per_group, off_frac, on_frac, off_alarm = {}, [], [], []
    for name, clips in groups.items():
        res = {}
        for state in ("off", "on"):
            stats = [clip_metrics(run_clip(detector, p, max_frames, cache), min_alarm_frames) for p in clips[state]]
            res[state] = {"alarm_frame_frac": float(np.mean([s["alarm_frame_frac"] for s in stats])),
                          "alarm_clips": int(sum(s["alarm"] for s in stats)), "n": len(stats)}
            if state == "off":
                off_alarm += [s["alarm"] for s in stats]
        off_frac.append(res["off"]["alarm_frame_frac"])
        on_frac.append(res["on"]["alarm_frame_frac"])
        per_group[name] = res
    off_mean, on_mean = float(np.mean(off_frac)), float(np.mean(on_frac))
    return {"off_alarm_frame_frac": off_mean, "on_alarm_frame_frac": on_mean, "gap": on_mean - off_mean,
            "off_alarm_clip_rate": float(np.mean(off_alarm)), "n_groups": len(groups), "groups": per_group}


def main() -> None:
    """Run the configurations over the twin groups, write the report and exit 1 on failure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", nargs="*", default=[], help="CARLA-format twin sets ROOT[:SPLIT]")
    parser.add_argument("--pair", nargs="+", action="append", default=[], metavar="MP4",
                        help="explicit twin group: OFF.mp4 ON.mp4 [ON2.mp4 ...]")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--custom", nargs="+", default=[], help="variant-A configs, as in training.evaluate_e2e")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--min-alarm-frames", type=int, default=3)
    parser.add_argument("--max-off-clips", type=float, default=0.2, help="highest allowed share of 'off' twins with an alarm")
    parser.add_argument("--min-gap", type=float, default=0.2, help="lowest allowed on - off alarm-frame share")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    groups: dict = {}
    for spec in args.manifest:
        groups.update(manifest_groups(spec))
    for k, pair in enumerate(args.pair):
        if len(pair) < 2:
            parser.error("--pair needs OFF.mp4 and at least one ON.mp4")
        groups[f"pair{k}/{Path(pair[0]).parent.name}"] = {"off": [Path(pair[0])], "on": [Path(p) for p in pair[1:]]}
    if not groups:
        parser.error("no twin groups: pass --manifest and/or --pair")

    configurations = dict(parse_spec(s) for s in args.custom) or {EdgeConfig.temporal: {}}
    cache = {} if len(configurations) > 1 else None
    report, failed = {}, []
    for name, options in configurations.items():
        detector = EmbeddingTemporalDetector(EdgeConfig(models_dir=args.models, detector_device=args.device,
                                                        embed_device=args.device, **options))
        r = evaluate(detector, groups, args.max_frames, args.min_alarm_frames, cache)
        r["options"] = options
        r["pass"] = r["off_alarm_clip_rate"] <= args.max_off_clips and r["gap"] >= args.min_gap
        report[name] = r
        if not r["pass"]:
            failed.append(name)
        print(f"{name}: off {r['off_alarm_frame_frac']:.0%} on {r['on_alarm_frame_frac']:.0%} gap {r['gap']:+.0%} "
              f"off-twins with alarm {r['off_alarm_clip_rate']:.0%} -> {'PASS' if r['pass'] else 'FAIL'}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    if failed:
        print("twin regression failed (alarm follows appearance, not the beacon):", ", ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
