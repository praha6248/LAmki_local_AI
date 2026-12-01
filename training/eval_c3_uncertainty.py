"""Evaluate ensemble calibration (ECE), uncertainty signals and safe-mode abstention (item c3).

Loads temporal checkpoints (e.g. ``temporal_tcn_s1..s5.pt``), predicts the
real ``valid`` / ``test`` windows of a ``build_sequences assemble`` directory
and, optionally, windows of the synthetic CARLA test clips (grouped by
weather), and reports:

* window-level decision AUC / F1 of every member, of the ensemble mean and of
  an optional reference model (``--ref``, e.g. the default ``tcn_lab``);
* 10-bin ECE of the decision score ``p_emergency x p_light``;
* how many decision errors fall into the 20 % most uncertain windows, for
  several uncertainty signals and two simple baselines.

Uncertainty signals (higher = less certain):

``ens_std``      standard deviation of the decision score over the members;
``ent_light``    binary entropy of the ensemble-mean P(light);
``margin``       closeness of the ensemble score to the decision threshold
                 (baseline: needs no ensemble);
``track_gap``    share of empty slots in the 16-sample window (short or
                 fragmented track);
``env``          per-clip frame statistics: darkness (night) and low
                 sharpness / contrast (rain, fog), from 8 decoded frames;
``combined``     mean of the per-split ranks of the signals above (no fitting);
``combined_lr``  logistic error predictor on the signals, fitted on valid only.

The decision threshold is the ensemble's F1-best threshold on **valid** and is
reused unchanged on test and CARLA (the earlier version re-tuned it on each
split, which leaks the test labels into the error buckets).

Note: the members were temperature-scaled on valid by ``train_temporal``,
so valid ECE is in-sample for the calibration; test ECE is the honest number.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from ev_pipeline.labels import CIVILIAN, IGNORE
from training.train_temporal import SOURCE_IDS, auc, build_temporal_from, decision_targets, load_split, predict

SIGNALS = ("ens_std", "ent_light", "margin", "track_gap", "env", "combined", "combined_lr")


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error of binary probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, max(1, len(probs))
    for b0, b1 in zip(bins[:-1], bins[1:]):
        sel = (probs >= b0) & ((probs <= b1) if b1 == 1.0 else (probs < b1))
        if sel.any():
            ece += (sel.sum() / n) * abs(float(probs[sel].mean()) - float(targets[sel].mean()))
    return float(ece)


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Binary entropy in bits (``[0, 1]``)."""
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return (-p * np.log(p) - (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)


def clip_env_stats(mp4: Path, samples: int = 8) -> tuple[float, float]:
    """Return ``(mean_luma, sharpness)`` of a clip from evenly spaced frames.

    ``sharpness`` is the median variance of the Laplacian of the grey frame
    downscaled to 320 px width (low in rain, fog and motion blur).
    """
    cap = cv2.VideoCapture(str(mp4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    luma, sharp = [], []
    for idx in np.linspace(0, max(0, n - 1), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(cv2.resize(fr, (320, int(320 * fr.shape[0] / fr.shape[1]))), cv2.COLOR_BGR2GRAY)
        luma.append(float(g.mean()))
        sharp.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
    cap.release()
    return (float(np.mean(luma)) if luma else 0.0, float(np.median(sharp)) if sharp else 0.0)


def env_score(luma: float, sharp: float) -> float:
    """Environment difficulty in ``[0, 1]``: dark frames and blurry / low-contrast frames."""
    dark = float(np.clip((90.0 - luma) / 60.0, 0.0, 1.0))
    blur = float(np.clip((150.0 - sharp) / 120.0, 0.0, 1.0))
    return max(dark, blur)


def carla_windows(root: Path, tracks: Path, features: Path, window: int = 16, min_valid: int = 4) -> dict[str, np.ndarray]:
    """Labelled windows of the CARLA test clips with clip id and weather group."""
    from training.build_sequences import carla_window_light, label_carla, windows_for_track

    weather = {r["id"]: r["weather"] for r in csv.DictReader(open(root / "manifest.csv"))}
    group = {r["id"]: r["coverage_group"] for r in csv.DictReader(open(root / "manifest.csv"))}
    out = defaultdict(list)
    for feat_file in sorted(features.glob("*.npz")):
        meta = json.loads((tracks / f"{feat_file.stem}.json").read_text())
        if meta["split"] != "test":
            continue
        z = np.load(feat_file)
        step = int(z["step"])
        labelled = label_carla(meta, root)
        for tid in np.unique(z["ids"]):
            if int(tid) not in labelled:
                continue
            sel = np.where(z["ids"] == tid)[0]
            order = sel[np.argsort(z["frames"][sel])]
            tr = {"frames": z["frames"][order].tolist(), "feats": z["feats"][order].astype(np.float32)}
            vt, lights = labelled[int(tid)]
            for x, m, f0, f1 in windows_for_track(tr, step, 2 if vt != CIVILIAN else 8, min_valid, window):
                yl = 0 if vt == CIVILIAN else carla_window_light(lights, f0, f1)
                out["x"].append(x.astype(np.float16))
                out["m"].append(m)
                out["type"].append(vt)
                out["light"].append(yl)
                out["src"].append(SOURCE_IDS["carla"])
                out["clip"].append(meta["id"])
                out["weather"].append(weather.get(meta["id"], "?"))
                out["group"].append(group.get(meta["id"], "?"))
                out["mp4"].append(str(root / meta["mp4"]))
    return {k: np.array(v) for k, v in out.items()}


def bucket_stats(err: np.ndarray, unc: np.ndarray, frac: float = 0.2) -> dict:
    """Error concentration in the ``frac`` most uncertain windows."""
    order = np.argsort(-unc, kind="mergesort")
    k = max(1, int(round(frac * len(unc))))
    hi = np.zeros(len(unc), bool)
    hi[order[:k]] = True
    n_err = float(err.sum())
    return {
        "errors_captured": round(float(err[hi].sum() / max(1.0, n_err)), 4),
        "err_rate_uncertain": round(float(err[hi].mean()), 4),
        "err_rate_confident": round(float(err[~hi].mean()), 4),
        "auroc_error": None if n_err in (0, len(err)) else round(float(auc(err.astype(bool), unc)), 4),
    }


def _rank(v: np.ndarray) -> np.ndarray:
    """Ranks scaled to ``[0, 1]``."""
    r = np.empty(len(v))
    r[np.argsort(v, kind="mergesort")] = np.arange(len(v))
    return r / max(1, len(v) - 1)


def score_split(models, ref, d: dict, device, thr: float | None, env: np.ndarray, lr=None,
                u_alarm_q80: float | None = None) -> tuple[dict, float, object]:
    """Metrics of one split; returns ``(report, threshold, fitted_lr)``.

    ``u_alarm_q80`` is the uncertainty cut taken from valid (q80 over the valid
    alarms); ``None`` computes it on this split.
    """
    from sklearn.linear_model import LogisticRegression

    preds = [predict(m, d, device) for m in models]
    target, valid = decision_targets(d)
    sel = valid & (d["src"] != SOURCE_IDS["still"])
    y = target[sel]
    scores = np.stack([p["score"][sel] for p in preds])
    pl = np.stack([p["light_prob"][sel] for p in preds]).mean(0)
    s = scores.mean(0)
    rep: dict = {"n_windows": int(sel.sum()), "positives": int(y.sum())}

    def f1_at(sc, t):
        p = sc >= t
        tp = float((p & y).sum())
        return 2 * tp / max(1.0, float(p.sum() + y.sum()))

    grid = np.arange(0.02, 0.96, 0.01)
    if thr is None:
        thr = float(grid[int(np.argmax([f1_at(s, t) for t in grid]))])
    rep["threshold_from_valid"] = thr
    rep["members"] = [{"auc": round(float(auc(y, sc)), 4), "ece": round(compute_ece(sc, y), 4),
                       "f1_best_in_split": round(max(f1_at(sc, t) for t in grid), 4)} for sc in scores]
    rep["ensemble"] = {"auc": round(float(auc(y, s)), 4), "ece": round(compute_ece(s, y), 4),
                       "f1_at_valid_thr": round(f1_at(s, thr), 4), "f1_best_in_split": round(max(f1_at(s, t) for t in grid), 4)}
    if ref is not None:
        sr = predict(ref, d, device)["score"][sel]
        rep["reference"] = {"auc": round(float(auc(y, sr)), 4), "ece": round(compute_ece(sr, y), 4),
                            "f1_best_in_split": round(max(f1_at(sr, t) for t in grid), 4)}
    err = ((s >= thr) != y).astype(np.float32)
    rep["error_rate"] = round(float(err.mean()), 4)
    rep["false_neg"] = int(((s < thr) & y).sum())
    rep["false_pos"] = int(((s >= thr) & ~y).sum())
    sig = {
        "ens_std": scores.std(0),
        "ent_light": binary_entropy(pl),
        "margin": -np.abs(s - thr),
        "track_gap": 1.0 - d["m"][sel].mean(1),
        "env": env[sel],
    }
    sig["combined"] = np.mean([_rank(sig[k]) for k in ("ens_std", "ent_light", "margin", "track_gap", "env")], 0)
    feats = np.stack([sig[k] for k in ("ens_std", "ent_light", "margin", "track_gap", "env")], 1)
    if lr is None and 0 < err.sum() < len(err):
        lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(feats, err)
    sig["combined_lr"] = lr.predict_proba(feats)[:, 1] if lr is not None else sig["combined"]
    rng = np.random.default_rng(0)
    rep["buckets_top20"] = {k: bucket_stats(err, v) for k, v in sig.items()}
    rep["buckets_top20"]["random"] = bucket_stats(err, rng.random(len(err)))
    # Errors by type: false negatives (missed alarms) vs false positives.
    hi_c = np.zeros(len(err), bool)
    hi_c[np.argsort(-sig["combined_lr"])[: max(1, int(0.2 * len(err)))]] = True
    rep["combined_lr_top20_fn_captured"] = round(float((hi_c & (s < thr) & y).sum() / max(1, rep["false_neg"])), 4)
    tp = (s >= thr) & y
    rep["combined_lr_top20_tp_in_caution"] = round(float((hi_c & tp).sum() / max(1, int(tp.sum()))), 4)
    rep["combined_lr_top20_fp_captured"] = round(float((hi_c & (s >= thr) & ~y).sum() / max(1, rep["false_pos"])), 4)
    # Among predicted alarms only: does uncertainty separate false from true alarms?
    alarm = s >= thr
    fp_mask = alarm & ~y
    rep["alarms"] = {"n": int(alarm.sum()), "precision": round(float((alarm & y).sum() / max(1, int(alarm.sum()))), 4)}
    if fp_mask.any() and (alarm & y).any():
        rep["alarms"]["auroc_fp_vs_tp"] = {k: round(float(auc(fp_mask[alarm], v[alarm])), 4) for k, v in sig.items()}
        u = sig["combined_lr"]
        cut = u_alarm_q80 if u_alarm_q80 is not None else float(np.quantile(u[alarm], 0.8))
        hi_a = alarm & (u >= cut)
        rep["alarms"]["u_cut"] = round(cut, 4)
        rep["alarms"]["top20_of_alarms"] = {
            "share_of_alarms": round(float(hi_a.sum() / alarm.sum()), 4),
            "fp_captured": round(float((hi_a & ~y).sum() / fp_mask.sum()), 4),
            "tp_delayed": round(float((hi_a & y).sum() / (alarm & y).sum()), 4),
            "precision_confident": round(float((alarm & ~hi_a & y).sum() / max(1, int((alarm & ~hi_a).sum()))), 4),
            "precision_caution": round(float((hi_a & y).sum() / max(1, int(hi_a.sum()))), 4),
        }
    rep["_sel"] = sel
    rep["_sig"] = sig
    rep["_err"] = err
    return rep, thr, lr


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--ref", type=Path, help="reference checkpoint (e.g. models/temporal_tcn_lab.pt)")
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("../dataset_ujednolicony"))
    ap.add_argument("--tracks", type=Path, default=Path("../cache/tracks"))
    ap.add_argument("--carla-root", type=Path)
    ap.add_argument("--carla-tracks", type=Path, default=Path("../cache/carla_tracks"))
    ap.add_argument("--carla-features", type=Path, default=Path("../cache/carla_feats"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev = torch.device("cpu")
    torch.set_num_threads(4)
    models = [build_temporal_from(p, dev) for p in args.ckpts]
    ref = build_temporal_from(args.ref, dev) if args.ref else None
    env_cache: dict[str, float] = {}
    stats_cache: dict[str, tuple[float, float]] = {}

    def env_for(clips: np.ndarray, mp4s: list[str]) -> np.ndarray:
        for c, p in zip(clips, mp4s):
            if c not in env_cache:
                stats_cache[c] = clip_env_stats(Path(p))
                env_cache[c] = env_score(*stats_cache[c])
        return np.array([env_cache[c] for c in clips], np.float32)

    report: dict = {"checkpoints": [p.name for p in args.ckpts], "reference": args.ref.name if args.ref else None, "splits": {}}
    thr, lr, u_alarm = None, None, None
    for split in ("valid", "test"):
        d = load_split(args.seq / f"{split}.npz")
        clips = d["clip"].astype(str)
        mp4 = {c: str(args.data / json.loads((args.tracks / f"{c}.json").read_text())["mp4"])
               for c in set(clips) if (args.tracks / f"{c}.json").exists()}
        env_cache.update({c: 0.0 for c in set(clips) if c not in mp4})  # stills: excluded from the video metrics
        env = env_for(clips, [mp4.get(c, "") for c in clips])
        rep, thr, lr = score_split(models, ref, d, dev, thr, env, lr, u_alarm)
        if split == "valid":
            u_alarm = rep["alarms"]["u_cut"]
        sig = rep["_sig"]
        for k in ("_sel", "_sig", "_err"):
            rep.pop(k)
        report["splits"][split] = rep
        if split == "valid":
            u_high_valid = float(np.quantile(sig["combined_lr"], 0.8))
        if split == "valid" and lr is not None:
            report["combined_lr_model"] = {"features": ["ens_std", "ent_light", "margin", "track_gap", "env"],
                                           "coef": lr.coef_[0].round(4).tolist(), "intercept": round(float(lr.intercept_[0]), 4),
                                           "threshold": thr, "u_high_q80_valid": round(u_high_valid, 4),
                                           "u_high_q80_valid_alarms": u_alarm}
        print(split, json.dumps({k: rep[k] for k in ("ensemble", "error_rate")}), flush=True)
    if args.carla_root:
        d = carla_windows(args.carla_root, args.carla_tracks, args.carla_features)
        env = env_for(d["clip"], list(d["mp4"]))
        rep, _, _ = score_split(models, ref, d, dev, thr, env, lr, u_alarm)
        sel, sig, err = rep.pop("_sel"), rep.pop("_sig"), rep.pop("_err")
        weather = d["weather"][sel]
        rep["by_weather"] = {}
        for w in sorted(set(weather)):
            ws = weather == w
            rep["by_weather"][w] = {"windows": int(ws.sum()), "error_rate": round(float(err[ws].mean()), 4),
                                    "mean_combined_lr": round(float(sig["combined_lr"][ws].mean()), 4),
                                    "mean_env": round(float(sig["env"][ws].mean()), 4),
                                    "share_in_global_top20": round(float((sig["combined_lr"][ws] >= np.quantile(sig["combined_lr"], 0.8)).mean()), 4)}
        report["splits"]["carla_test"] = rep
        print("carla", json.dumps({k: rep[k] for k in ("ensemble", "error_rate")}), flush=True)
    report["env_stats"] = {c: [round(a, 1), round(b, 1)] for c, (a, b) in stats_cache.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print("->", args.out)


if __name__ == "__main__":
    main()
