"""OR ensemble of two tuned alarm configurations (e.g. ``tcn_lab`` + a ``tcn2d`` light-change model).

``tcn_lab`` relies on appearance and misses some clips that a ``tcn2d`` model
(light decision from temporal changes only) catches, and vice versa. This
tool evaluates the rule "alarm when either configuration alarms" on recorded
scores (``tune_decision record`` pickles of the same split), with the metrics
of :func:`training.tune_decision.metrics`. Both parameter sets come from
their own valid tuning; ``--search-b`` optionally re-tunes the second
configuration on valid while the first stays fixed.

On test, the clip-level OR can be derived from one ``evaluate_e2e`` run
(``--e2e``): a clip alarms if either configuration alarmed, the time to alarm
is the earlier of the two. False alarm events per minute are not additive and
are not reported for that path.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from training.tune_decision import metrics, simulate


def merged_records(rec_a: dict, rec_b: dict, pa: tuple, pb: tuple) -> dict:
    """Records whose single pseudo track is active when either configuration has an active track."""
    out = {}
    for cid in sorted(set(rec_a) & set(rec_b)):
        a, b = rec_a[cid], rec_b[cid]
        act_a, act_b = simulate(a, *pa), simulate(b, *pb)
        n = min(len(act_a), len(act_b))
        boxes = []
        updates = []
        for f in range(n):
            ids = {("a", t): a["boxes"][f][t] for t in act_a[f] if t in a["boxes"][f]}
            ids.update({("b", t): b["boxes"][f][t] for t in act_b[f] if t in b["boxes"][f]})
            boxes.append(ids)
            updates += [(f, k, 1.0, 1.0) for k in ids]
        out[cid] = {**a, "n": n, "boxes": boxes, "updates": updates}
    return out


def merged_metrics(rec_a: dict, rec_b: dict, pa: tuple, pb: tuple, annotations: dict) -> dict:
    """Metrics of the OR rule (attack 1 / release 1 on the union of active tracks)."""
    return metrics(merged_records(rec_a, rec_b, pa, pb), (0.5, 1, 1, 1, 0.0), annotations)


def objective(m: dict, fa_weight: float = 0.5) -> float:
    """Same objective as ``tune_decision search``."""
    return m["clip_recall"] - fa_weight * (m["neg_clip_fa"] + m["inactive_fa"]) - 0.05 * m["fa_events_per_min"] + 0.1 * m["loc_recall"]


def params_of(s: str) -> tuple:
    """``thr:attack:release:min_updates[:min_type_prob]`` -> tuple."""
    v = [float(x) for x in s.split(":")]
    return (v[0], int(v[1]), int(v[2]), int(v[3]), v[4] if len(v) > 4 else 0.0)


def e2e_or(e2e: dict, a: str, b: str) -> dict:
    """Clip-level OR of two configurations of one ``evaluate_e2e`` result."""
    ca, cb = e2e[a]["clips"], e2e[b]["clips"]
    pos, neg, ina, ttal = [], [], [], []
    for cid in ca:
        alarm = ca[cid]["alarm"] or cb[cid]["alarm"]
        kind = ca[cid]["kind"]
        if kind == "positive":
            pos.append(alarm)
            firsts = [c[cid]["first_alarm_s"] for c in (ca, cb) if c[cid]["alarm"] and c[cid].get("first_alarm_s") is not None]
            if firsts:
                ttal.append(min(firsts))
        elif kind == "negative":
            neg.append(alarm)
        elif kind == "inactive":
            ina.append(alarm)
    return {"clip_recall": float(np.mean(pos)), "n_pos": len(pos), "neg_clip_fa": float(np.mean(neg)), "n_neg": len(neg),
            "inactive_fa": float(np.mean(ina)) if ina else None, "n_inactive": len(ina),
            "median_ttal_s": float(np.median(ttal)) if ttal else None}


def main() -> None:
    """Evaluate (and optionally tune) the OR rule on valid, or derive it from a test run."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("../dataset_ujednolicony"))
    parser.add_argument("--split", default="valid")
    parser.add_argument("--rec-a", type=Path, help="tune_decision record pickle of configuration A")
    parser.add_argument("--rec-b", type=Path, help="tune_decision record pickle of configuration B")
    parser.add_argument("--params-a", help="thr:attack:release:min_updates[:min_type_prob] of A")
    parser.add_argument("--params-b", help="same for B")
    parser.add_argument("--search-b", action="store_true", help="re-tune B on this split with A fixed")
    parser.add_argument("--min-threshold", type=float, default=0.2)
    parser.add_argument("--e2e", type=Path, help="evaluate_e2e result: derive the clip-level OR of --names")
    parser.add_argument("--names", nargs=2, help="configuration names in --e2e")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.e2e:
        res = e2e_or(json.loads(args.e2e.read_text()), *args.names)
        print(json.dumps(res))
        args.out.write_text(json.dumps({"or": args.names, "test": res}, indent=1))
        return
    annotations: dict = defaultdict(list)
    for line in (args.data / "pojazd/wideo/klatki_pojazdow.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["podzial"] == args.split:
            annotations[e["id"]].append(e)
    ra, rb = pickle.loads(args.rec_a.read_bytes()), pickle.loads(args.rec_b.read_bytes())
    pa, pb = params_of(args.params_a), params_of(args.params_b)
    result = {"clips": len(set(ra) & set(rb)), "a_alone": metrics({k: ra[k] for k in set(ra) & set(rb)}, pa, annotations),
              "b_alone": metrics({k: rb[k] for k in set(ra) & set(rb)}, pb, annotations)}
    m = merged_metrics(ra, rb, pa, pb, annotations)
    result["or"] = {"params_a": pa, "params_b": pb, **m, "objective": objective(m)}
    for k in ("a_alone", "b_alone"):
        result[k]["objective"] = objective(result[k])
    if args.search_b:
        rows = []
        for p in itertools.product(np.round(np.arange(args.min_threshold, 0.96, 0.05), 2), (1, 2, 3), (5, 8, 12), (2, 4, 6), (0.0,)):
            mm = merged_metrics(ra, rb, pa, tuple(p), annotations)
            rows.append({"params_b": [float(x) for x in p], **mm, "objective": objective(mm)})
        rows.sort(key=lambda r: -r["objective"])
        result["search_b_top"] = rows[:10]
    print(json.dumps({k: v for k, v in result.items() if k != "search_b_top"}, indent=1, default=float))
    if args.search_b:
        print("best re-tuned B:", json.dumps(result["search_b_top"][0], default=float))
    args.out.write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
