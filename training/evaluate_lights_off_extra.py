"""False alarms of variant A on an extra set of real emergency vehicles with lights off.

The real test split has only two clips of emergency vehicles whose beacons are
off, so a single clip decides the "lights off" false-alarm rate. This script
adds an independent, evaluation-only set: public clips downloaded and visually
checked as "lights off" (``dataset_pobrane/lights_off/verified_real_lights_off.json``,
written by ``training/verify_lights_off_downloads.py``). These clips must never
be used for training or tuning; every alarm on them is a false alarm.

Reported per configuration: share of clips with an alarm, alarm events per
minute, share of alarm frames and the per-clip details.

Any other evaluation-only clip set where every alarm is false can be passed with
``--list`` (e.g. ``warning_lights/manifest.json`` with ``--states active probable_active``).

Usage::

    python -m training.evaluate_lights_off_extra --root ../dataset_pobrane/lights_off \
        --models models --out reports/lights_off_extra.json \
        --custom current:tcn_lab:DET:0.45:1:12:6 [NAME:temporal:det:thr:attack:release:min_updates[:min_type_prob[:min_light_prob]] ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ev_pipeline.variants import EdgeConfig, EmbeddingTemporalDetector
from training.evaluate_e2e import clip_metrics, run_clip


def parse_spec(spec: str) -> tuple[str, dict]:
    """``NAME:temporal:det:thr:attack:release:min_updates[:min_type_prob[:min_light_prob[:min_flicker]]]`` -> name, EdgeConfig options."""
    parts = spec.split(":")
    name, temporal, det, thr, attack, release, min_updates = parts[:7]
    return name, {"temporal": temporal, "detector_model": det, "threshold": float(thr), "attack": int(attack),
                  "release": int(release), "min_updates": int(min_updates),
                  "min_type_prob": float(parts[7]) if len(parts) >= 8 else 0.0,
                  "min_light_prob": float(parts[8]) if len(parts) >= 9 else 0.0,
                  "min_flicker": float(parts[9]) if len(parts) >= 10 else 0.0}


def main() -> None:
    """Run the configurations over the verified lights-off clips and write the report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="directory with the clips and verified_real_lights_off.json")
    parser.add_argument("--list", type=Path, default=None,
                        help="other clip list: a JSON with 'accepted' entries or a manifest with 'clips' (e.g. warning_lights/manifest.json)")
    parser.add_argument("--states", nargs="+", default=["active"],
                        help="light_state values to keep from a manifest with 'clips'")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--min-alarm-frames", type=int, default=3)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--custom", nargs="+", default=[], help="variant-A configs, as in training.evaluate_e2e")
    args = parser.parse_args()
    listing = json.loads((args.list or args.root / "verified_real_lights_off.json").read_text())
    verified = listing["accepted"] if "accepted" in listing else [c for c in listing["clips"] if c["light_state"] in args.states]
    configurations = dict(parse_spec(s) for s in args.custom) or {EdgeConfig.temporal: {}}
    report, vehicle_cache = {}, {}
    for name, options in configurations.items():
        detector = EmbeddingTemporalDetector(EdgeConfig(models_dir=args.models, detector_device=args.device,
                                                        embed_device=args.device, **options))
        per_clip = {}
        for item in verified:
            res = run_clip(detector, args.root / item["file"], args.max_frames,
                           vehicle_cache if len(configurations) > 1 else None)
            cm = clip_metrics(res, args.min_alarm_frames)
            cm.update(source=item.get("source"), file=item["file"], cls=item.get("class"), light_state=item.get("light_state"))
            per_clip[Path(item["file"]).stem] = cm
        minutes = sum(c["duration_s"] for c in per_clip.values()) / 60.0
        report[name] = {"options": options, "n_clips": len(per_clip),
                        "clip_false_alarm_rate": float(np.mean([c["alarm"] for c in per_clip.values()])),
                        "false_alarm_events_per_min": sum(c["alarm_events"] for c in per_clip.values()) / max(minutes, 1e-6),
                        "false_alarm_frame_frac": float(np.mean([c["alarm_frame_frac"] for c in per_clip.values()])),
                        "clips": per_clip}
        print(name, json.dumps({k: v for k, v in report[name].items() if k != "clips"}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
