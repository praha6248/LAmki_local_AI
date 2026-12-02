"""Summarise closed-loop runs (``events.json`` in each run directory) into a Markdown table and JSON.

  python sim/carla/summarize_runs.py output/carla_sim/b1_* --out output/carla_sim/summary_b1
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def fmt(v, nd=1):
    return "—" if v is None else f"{v:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for r in sorted(a.runs):
        f = r / "events.json"
        if not f.is_file():
            continue
        d = json.loads(f.read_text())
        sc, e, lat = d["scene"], d["events_s"], d["latency_s"]
        wl = d.get("wall_latency_ms") or {}
        js = d.get("junctions", {})
        ee = d.get("eta_eval") or {}
        row = dict(run=r.name, camera=sc.get("camera", "ego"), weather=sc["weather"], ev=sc["ev"], seed=sc["seed"],
                   approach_m=sc["approach_m"], signal_to_visible=lat["signal_to_visible"],
                   visible_to_detection=lat["visible_to_detection"], detection_to_green=lat["detection_to_green"],
                   alarm=e["alarm"], request=js.get("J1", {}).get("request"), at_stop=e["ev_at_stop_line"],
                   detected=e["alarm"] is not None and (e["ev_at_stop_line"] is None or e["alarm"] < e["ev_at_stop_line"]),
                   green_before={k: v.get("green_before_arrival_s") for k, v in js.items()},
                   request_before={k: v.get("request_before_arrival_s") for k, v in js.items()},
                   reason={k: v.get("reason") for k, v in js.items()},
                   detector_ms=(wl.get("detector") or {}).get("median"),
                   mqtt_ms=(wl.get("mqtt_detection_to_controller") or {}).get("median"),
                   mqtt_p95_ms=(wl.get("mqtt_detection_to_controller") or {}).get("p95"),
                   ctrl_ms=(wl.get("controller_processing") or {}).get("median"),
                   back_ms=(wl.get("mqtt_signal_to_sim") or {}).get("median"),
                   eta_mae=ee.get("mae_s"), eta_med=ee.get("median_abs_s"),
                   eta_cv_med=(ee.get("vs_constant_velocity") or {}).get("median_abs_s"),
                   dist_med=(ee.get("distance_to_stop") or {}).get("median_abs_m"),
                   eta_at_request=ee.get("at_request"), removed=len(d.get("route_vehicles_removed", [])))
        rows.append(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(a.out) + ".json").write_text(json.dumps(rows, indent=1))
    names = sorted({k for r in rows for k in r["green_before"]})
    hdr = ["run", "weather", "EV", "signal→visible", "visible→alarm", "alarm→green", *[f"green before {n} [s]" for n in names],
           "ETA med err [s]", "ETA at request (est/true)", "det ms", "MQTT ms (p95)", "ctrl ms", "removed"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        lines.append("| " + " | ".join([
            r["run"], r["weather"], r["ev"], fmt(r["signal_to_visible"]), fmt(r["visible_to_detection"]) if r["detected"] else "missed",
            fmt(r["detection_to_green"]), *[fmt(r["green_before"].get(n)) + ("" if r["reason"].get(n) or r["green_before"].get(n) is None else " (cycle)")
              for n in names], fmt(r["eta_med"], 2),
            "—" if not r["eta_at_request"] else f"{r['eta_at_request'][0]:.1f} / {r['eta_at_request'][1]:.1f}",
            fmt(r["detector_ms"], 0), f"{fmt(r['mqtt_ms'], 2)} ({fmt(r['mqtt_p95_ms'], 2)})", fmt(r["ctrl_ms"], 2),
            str(r["removed"])]) + " |")
    det = [r for r in rows if r["detected"]]
    gb = [r["green_before"].get("J1") for r in det if r["green_before"].get("J1") is not None and r["reason"].get("J1")]
    agg = dict(runs=len(rows), detected_before_stop_line=len(det),
               green_before_J1_median=st.median(gb) if gb else None, green_before_J1_positive=sum(g > 0 for g in gb))
    lines.append("")
    lines.append("(cycle) = no priority request at that junction: the value comes from the normal signal cycle.")
    lines.append(f"Runs {agg['runs']}, detected before the stop line {agg['detected_before_stop_line']}, "
                 f"J1 green before arrival: median {fmt(agg['green_before_J1_median'])} s, positive in {agg['green_before_J1_positive']}/{len(gb)}.")
    Path(str(a.out) + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
