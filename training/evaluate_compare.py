"""Offline comparison of all decision models on shared decision points.

Every model is scored at exactly the same (track, frame) points with the same
labels (see :mod:`training.fit_cascade`):

* A-TCN / A-GRU   - temporal networks over the last 16 samples (~1 s at 15 FPS);
* B-light         - cascade logistic regression only;
* B-prior         - cascade + DINOv2-S prior capped at +-0.15;
* B-fusion        - one logistic regression on cascade + PCA-32 appearance.

The decision threshold of each model is tuned on the validation split (best
F1) and then applied to the test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ev_pipeline.cascade import LogisticModel
from ev_pipeline.edge import WINDOW
from ev_pipeline.labels import CIVILIAN
from ev_pipeline.models.temporal import from_checkpoint
from training.build_sequences import SOURCE_IDS
from training.common import binary_metrics
from training.fit_cascade import decision_target
from training.train_temporal import auc


def a_windows(points: dict, seq_feats: Path) -> tuple[np.ndarray, np.ndarray]:
    """Build variant-A input windows ending at each decision point."""
    n = len(points["frame"])
    x = np.zeros((n, WINDOW, 134), np.float32)
    m = np.zeros((n, WINDOW), np.float32)
    cache: dict[str, dict] = {}
    for i in range(n):
        clip = str(points["clip"][i])
        if clip not in cache:
            z = np.load(seq_feats / f"{clip}.npz")
            per_track = {}
            for tid in np.unique(z["ids"]):
                sel = np.where(z["ids"] == tid)[0]
                order = sel[np.argsort(z["frames"][sel])]
                per_track[int(tid)] = (z["frames"][order], z["feats"][order].astype(np.float32))
            cache = {clip: {"step": int(z["step"]), "tracks": per_track}}
        entry = cache[clip]
        tr = entry["tracks"].get(int(points["track"][i]))
        if tr is None:
            continue
        frames, feats = tr
        f, step = int(points["frame"][i]), entry["step"]
        sel = (frames <= f) & (frames > f - WINDOW * step)
        slots = WINDOW - 1 - (f - frames[sel]) // step
        x[i, slots] = feats[sel]
        m[i, slots] = 1.0
    return x, m


@torch.no_grad()
def score_temporal(kind: str, models: Path, x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Decision score of a temporal model; windows without frames score 0."""
    ckpt = torch.load(models / f"temporal_{kind}.pt", map_location="cpu", weights_only=False)
    model = from_checkpoint(ckpt).cuda()
    out = []
    for i in range(0, len(x), 8192):
        tl, ll, _ = model(torch.from_numpy(x[i : i + 8192]).cuda(), torch.from_numpy(m[i : i + 8192]).cuda())
        pt = torch.softmax(tl, 1)
        out.append(((1 - pt[:, CIVILIAN]) * torch.sigmoid(ll)).cpu().numpy())
    s = np.concatenate(out)
    s[m.sum(1) == 0] = 0.0
    return s


def b_scores(points: dict, params: dict) -> dict[str, np.ndarray]:
    """Scores of the three variant-B decision rules."""
    pca_mean, pca_comp = np.asarray(params["pca"]["mean"]), np.asarray(params["pca"]["components"])
    proj = ((points["app"] - pca_mean) @ pca_comp.T) * (points["has_app"][:, None] > 0)
    light = LogisticModel.from_dict(params["light"]).proba(points["cas"])
    prior = LogisticModel.from_dict(params["prior"]).proba(proj)
    cap = 0.15
    adj = np.clip((prior - 0.5) * 2 * cap, -cap, cap) * (points["has_app"] > 0)
    fusion = LogisticModel.from_dict(params["fusion"]).proba(np.concatenate([points["cas"], proj], 1))
    return {"B-light": light, "B-prior": np.clip(light + adj, 0, 1), "B-fusion": fusion}


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold maximising F1."""
    best, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        f1 = binary_metrics(y, s >= t)["f1"]
        if f1 > best:
            best, best_t = f1, float(t)
    return best_t


def report(y: np.ndarray, s: np.ndarray, src: np.ndarray, t: float) -> dict:
    """Metrics at threshold ``t`` plus false-positive rates per negative source."""
    res = binary_metrics(y, s >= t)
    res["auc"] = auc(y, s)
    res["threshold"] = t
    for name in ("intersection", "unmatched"):
        sel = (src == SOURCE_IDS[name]) & ~y
        res[f"fpr_{name}"] = float((s[sel] >= t).mean()) if sel.any() else None
    em_neg = (src == SOURCE_IDS["matched"]) & ~y
    res["fpr_emergency_lights_off"] = float((s[em_neg] >= t).mean()) if em_neg.any() else None
    res["n_pos"], res["n_neg"] = int(y.sum()), int((~y).sum())
    return res


def main() -> None:
    """Parse arguments and write the comparison table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--seq-feats", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    params = json.loads((args.models / "cascade_model.json").read_text())
    scores, data = {}, {}
    for split in ("valid", "test"):
        p = dict(np.load(args.points / f"{split}.npz"))
        x, m = a_windows(p, args.seq_feats)
        s = {f"A-{k.upper()}": score_temporal(k, args.models, x, m) for k in ("tcn", "gru")}
        s.update(b_scores(p, params))
        scores[split], data[split] = s, p
    result = {}
    for name in scores["test"]:
        yv, mv = decision_target(data["valid"])
        t = best_threshold(yv[mv], scores["valid"][name][mv])
        yt, mt = decision_target(data["test"])
        result[name] = {
            "test_tuned": report(yt[mt], scores["test"][name][mt], data["test"]["src"][mt], t),
            "test_at_0.5": report(yt[mt], scores["test"][name][mt], data["test"]["src"][mt], 0.5),
        }
    args.out.write_text(json.dumps(result, indent=1))
    for name, r in result.items():
        tt = r["test_tuned"]
        print(f"{name:10s} F1={tt['f1']:.3f} P={tt['precision']:.3f} R={tt['recall']:.3f} AUC={tt['auc']:.3f} thr={tt['threshold']:.2f} FPR_int={tt['fpr_intersection']}")


if __name__ == "__main__":
    main()
