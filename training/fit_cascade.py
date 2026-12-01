"""Build decision points for variant B and fit its logistic models.

Decision points are shared with the comparison script: for every track, every
8th frame once the track is at least 16 frames old. Each point gets the
vehicle type of its track and the light state of the last second of the clip.

Fitted models (stored in one JSON file):

* ``light``  - logistic regression on the 15 cascade features -> lights active;
* ``prior``  - logistic regression on PCA-32 of DINOv2-S -> emergency vehicle;
* ``fusion`` - one logistic regression on cascade + PCA-32 -> final decision.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from ev_pipeline.cascade import T3, LogisticModel, cascade_features
from ev_pipeline.labels import CIVILIAN, IGNORE
from training.build_sequences import SOURCE_IDS, label_video, load_annotations, load_light_intervals, window_light

EVERY = 8
MIN_AGE = 16
LABEL_SPAN_S = 1.0


def decision_points(meta: dict, labelled: dict[int, int], track_frames: dict[int, np.ndarray], intervals: dict, active: set):
    """Yield ``(track_id, frame, type, light, src, weight)`` for one video."""
    fps, clip = meta["fps"], meta["id"]
    intersection = meta["klasa"] == "sygnalizacja_swietlna"
    for tid, frames in track_frames.items():
        if len(frames) < MIN_AGE:
            continue
        for i in range(MIN_AGE - 1, len(frames), EVERY):
            f = int(frames[i])
            if intersection:
                yield tid, f, CIVILIAN, 0, SOURCE_IDS["intersection"], 1.0
            elif tid in labelled:
                light = window_light(clip, f / fps - LABEL_SPAN_S, f / fps, intervals, active)
                yield tid, f, labelled[tid], light, SOURCE_IDS["matched"], 1.0
            else:
                yield tid, f, CIVILIAN, 0, SOURCE_IDS["unmatched"], 0.3


def build_points(args: argparse.Namespace) -> dict[str, dict[str, np.ndarray]]:
    """Compute cascade and appearance features at all decision points."""
    intervals, active = load_light_intervals(args.data)
    annotations = load_annotations(args.data)
    out: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for npz in sorted(args.features.glob("*.npz")):
        meta = json.loads((args.tracks / f"{npz.stem}.json").read_text())
        z = np.load(npz)
        intersection = meta["klasa"] == "sygnalizacja_swietlna"
        labelled = {} if intersection else label_video(meta, annotations)
        rows: dict[int, np.ndarray] = {}
        for tid in np.unique(z["ids"]):
            sel = np.where(z["ids"] == tid)[0]
            rows[int(tid)] = sel[np.argsort(z["frames"][sel])]
        track_frames = {tid: z["frames"][r] for tid, r in rows.items()}
        app_by_track: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for tid in np.unique(z["app_ids"]):
            sel = np.where(z["app_ids"] == tid)[0]
            app_by_track[int(tid)] = (z["app_frames"][sel], z["app"][sel].astype(np.float32))
        d = out[meta["split"]]
        for tid, f, vt, light, src, w in decision_points(meta, labelled, track_frames, intervals, active):
            r = rows[tid]
            upto = r[z["frames"][r] <= f][-T3:]
            x = cascade_features(z["photo"][upto], z["lr"][upto], meta["fps"])
            app = np.zeros(z["app"].shape[1] if len(z["app"]) else 384, np.float32)
            has = 0.0
            if tid in app_by_track:
                af, ae = app_by_track[tid]
                ok = np.where(af <= f)[0]
                if len(ok):
                    app, has = ae[ok[-1]], 1.0
            for k, v in (("cas", x), ("app", app), ("has_app", has), ("type", vt), ("light", light), ("src", src), ("w", w), ("clip", meta["id"]), ("track", tid), ("frame", f)):
                d[k].append(v)
    result = {}
    for split, d in out.items():
        result[split] = {k: np.stack(v) if k in ("cas", "app") else np.array(v) for k, v in d.items()}
        np.savez(args.points / f"{split}.npz", **result[split])
        print(split, len(d["type"]), "light+", int((result[split]["light"] == 1).sum()))
    return result


def fit_lr(x: np.ndarray, y: np.ndarray, w: np.ndarray, c: float) -> LogisticModel:
    """Fit a standardised, class-balanced logistic regression."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    lr = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    lr.fit((x - mean) / std, y, sample_weight=w)
    return LogisticModel(mean.astype(np.float32), std.astype(np.float32), lr.coef_[0].astype(np.float32), float(lr.intercept_[0]))


def decision_target(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the 'emergency with lights on' target and its validity mask."""
    valid = (d["type"] == CIVILIAN) | ((d["type"] >= 0) & (d["light"] != IGNORE))
    return (d["type"] != CIVILIAN) & (d["light"] == 1), valid


def main() -> None:
    """Parse arguments, build points (if needed) and fit the models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pca", type=int, default=32)
    args = parser.parse_args()
    args.points.mkdir(parents=True, exist_ok=True)
    if all((args.points / f"{s}.npz").exists() for s in ("train", "valid", "test")):
        data = {s: dict(np.load(args.points / f"{s}.npz")) for s in ("train", "valid", "test")}
    else:
        data = build_points(args)
    tr, va = data["train"], data["valid"]

    pca = PCA(args.pca, random_state=0).fit(tr["app"][tr["has_app"] > 0])
    proj = {s: pca.transform(d["app"]).astype(np.float32) * (d["has_app"][:, None] > 0) for s, d in data.items()}

    report, models = {}, {}
    # Light model on cascade features.
    best = None
    for c in (0.01, 0.1, 1.0, 10.0):
        m = tr["light"] != IGNORE
        model = fit_lr(tr["cas"][m], tr["light"][m], tr["w"][m], c)
        mv = va["light"] != IGNORE
        auc = roc_auc_score(va["light"][mv], model.proba(va["cas"][mv]))
        if best is None or auc > best[0]:
            best = (auc, c, model)
    report["light_valid_auc"], report["light_C"] = best[0], best[1]
    models["light"] = best[2]
    # Appearance prior: emergency vs civilian.
    best = None
    for c in (0.01, 0.1, 1.0):
        m = (tr["type"] >= 0) & (tr["has_app"] > 0)
        model = fit_lr(proj["train"][m], (tr["type"][m] != CIVILIAN).astype(int), tr["w"][m], c)
        mv = (va["type"] >= 0) & (va["has_app"] > 0)
        auc = roc_auc_score(va["type"][mv] != CIVILIAN, model.proba(proj["valid"][mv]))
        if best is None or auc > best[0]:
            best = (auc, c, model)
    report["prior_valid_auc"], report["prior_C"] = best[0], best[1]
    models["prior"] = best[2]
    # Single fused model on cascade (15) + appearance (32).
    best = None
    for c in (0.01, 0.1, 1.0):
        t, m = decision_target(tr)
        x = np.concatenate([tr["cas"], proj["train"]], 1)
        model = fit_lr(x[m], t[m].astype(int), tr["w"][m], c)
        tv, mv = decision_target(va)
        xv = np.concatenate([va["cas"], proj["valid"]], 1)
        auc = roc_auc_score(tv[mv], model.proba(xv[mv]))
        if best is None or auc > best[0]:
            best = (auc, c, model)
    report["fusion_valid_auc"], report["fusion_C"] = best[0], best[1]
    models["fusion"] = best[2]
    t, m = decision_target(va)
    report["light_only_decision_valid_f1"] = float(f1_score(t[m], models["light"].proba(va["cas"][m]) >= 0.5))
    payload = {k: v.to_dict() for k, v in models.items()}
    payload["pca"] = {"mean": pca.mean_.tolist(), "components": pca.components_.tolist()}
    (args.out / "cascade_model.json").write_text(json.dumps(payload))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
