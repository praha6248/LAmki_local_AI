"""Evaluate ensemble calibration (ECE), epistemic uncertainty and safe-mode abstention (item c3).

Loads checkpoints (e.g. ``temporal_tcn_s1..s5.pt``), evaluates individual models and
the ensemble mean on ``valid`` and ``test`` video windows, computes 10-bin Expected
Calibration Error (ECE), and measures error concentration in the high-uncertainty
safe-mode bucket (predictive entropy + inter-model standard deviation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ev_pipeline.labels import CIVILIAN, IGNORE, OTHER_SERVICE
from training.train_temporal import SOURCE_IDS, build_temporal_from, evaluate, load_split, predict


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error of binary probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for b0, b1 in zip(bins[:-1], bins[1:]):
        sel = (probs >= b0) & (probs <= b1 if b1 == 1.0 else probs < b1)
        if not np.any(sel):
            continue
        ece += (sel.sum() / n) * abs(float(probs[sel].mean()) - float(targets[sel].mean()))
    return float(ece)


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy (in nats, normalised to ``[0, 1]``) of Bernoulli ``p``."""
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(1.0 / np.log(2.0)) * (-p * np.log(p) - (1.0 - p) * np.log(1.0 - p))


def eval_ensemble(ckpts: list[Path], seq_dir: Path, device: torch.device) -> dict:
    """Evaluate single models vs ensemble mean and safe-mode uncertainty buckets."""
    models = [build_temporal_from(p, device) for p in ckpts]
    report: dict = {"checkpoints": [p.name for p in ckpts], "splits": {}}

    for split_name in ("valid", "test"):
        data = load_split(seq_dir / f"{split_name}.npz")
        preds = [predict(m, data, device) for m in models]
        single_metrics = [evaluate(pr, data) for pr in preds]

        mean_pt = np.mean([pr["type_prob"] for pr in preds], axis=0)
        mean_pl = np.mean([pr["light_prob"] for pr in preds], axis=0)
        std_pl = np.std([pr["light_prob"] for pr in preds], axis=0)
        p_em = 1.0 - mean_pt[:, CIVILIAN]
        mean_score = p_em * mean_pl
        std_score = np.std([pr["score"] for pr in preds], axis=0)
        ens_pred = {"type_prob": mean_pt, "light_prob": mean_pl, "score": mean_score}
        ens_metrics = evaluate(ens_pred, data)

        # Video decision targets (emergency & active lights)
        vid = data["src"] != SOURCE_IDS["still"]
        yt, yl = data["type"][vid], data["light"][vid]
        em = (yt >= 0) & (yt != CIVILIAN) & (yt != OTHER_SERVICE)
        valid_mask = (~em & (yt == CIVILIAN)) | (em & (yl != IGNORE))
        y_true = (em & (yl == 1))[valid_mask].astype(np.float32)

        s0 = preds[0]["score"][vid][valid_mask]
        s_ens = mean_score[vid][valid_mask]
        unc = 0.5 * binary_entropy(s_ens) + 2.0 * std_score[vid][valid_mask]

        thr = float(ens_metrics["decision_video"]["thr_best"])
        err = ((s_ens >= thr).astype(np.float32) != y_true).astype(np.float32)
        q80 = float(np.quantile(unc, 0.80))
        hi = unc >= q80
        lo = ~hi

        report["splits"][split_name] = {
            "n_video_eval": int(valid_mask.sum()),
            "single_mean_f1_best": float(np.mean([m["decision_video"]["f1_best"] for m in single_metrics])),
            "single_mean_auc": float(np.mean([m["decision_video"]["auc"] for m in single_metrics])),
            "single_0_ece": round(compute_ece(s0, y_true), 5),
            "ensemble_f1_best": float(ens_metrics["decision_video"]["f1_best"]),
            "ensemble_auc": float(ens_metrics["decision_video"]["auc"]),
            "ensemble_light_f1": float(ens_metrics["light_video"]["f1"]),
            "ensemble_ece": round(compute_ece(s_ens, y_true), 5),
            "overall_error_rate": round(float(err.mean()), 5),
            "safe_mode_confident_80pct_error_rate": round(float(err[lo].mean()), 5),
            "safe_mode_uncertain_20pct_error_rate": round(float(err[hi].mean()), 5),
            "error_share_captured_in_top20_uncertain": round(float(err[hi].sum() / max(1.0, err.sum())), 4),
        }
    return report


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev = torch.device("cpu")
    res = eval_ensemble(args.ckpts, args.seq, dev)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
