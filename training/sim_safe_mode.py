"""Clip-level replay of the temporal ensemble and the safe mode from cached features (item c3).

``training/tune_decision.py record`` runs the full detector. This script builds
records of the same format from the cached per-track features
(``build_sequences extract`` output, the features the temporal models were
trained on) instead: every 15 fps sample of a track becomes one temporal
update scored by each checkpoint. Detection and tracking come from the cached
tracker output, so the numbers are a *proxy* of the end-to-end evaluation
(``training/evaluate_e2e.py``). The default ``tcn_lab`` is replayed as well to
show how far the proxy is from the real end-to-end numbers.

Per configuration the decision parameters are tuned on valid with the grid and
objective of ``tune_decision search`` and evaluated once on test. The safe
mode (:mod:`ev_pipeline.safe_mode`) is then applied on top of the tuned
ensemble: an alarm counts only while the safe mode issues ``PREEMPT``.
Without a second source the ``CAUTION`` requests lapse; with
``preempt_on_timeout`` they turn into a preemption after the timeout (a
delay instead of a drop).
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ev_pipeline.safe_mode import Request, SafeModeConfig, SafeModePolicy, UncertaintyEstimator
from training.build_sequences import windows_for_track
from training.eval_c3_uncertainty import binary_entropy, clip_env_stats, env_score
from training.train_temporal import build_temporal_from
from training.tune_decision import clips_of, metrics


@torch.no_grad()
def _scores(models, x: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(score, light_prob)`` of shape ``(models, N)``."""
    out_s, out_l = [], []
    xt, mt = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(m.astype(np.float32))
    for model in models:
        ss, ll = [], []
        for i in range(0, len(xt), 4096):
            tl, lg, _ = model(xt[i : i + 4096], mt[i : i + 4096])
            pt, pl = torch.softmax(tl, 1).numpy(), torch.sigmoid(lg).numpy()
            ss.append((1.0 - pt[:, 4]) * pl)
            ll.append(pl)
        out_s.append(np.concatenate(ss))
        out_l.append(np.concatenate(ll))
    return np.stack(out_s), np.stack(out_l)


def build_records(args, split: str, models: list, names: list[str]) -> dict[str, dict]:
    """One ``tune_decision``-style record per configuration name and clip."""
    recs: dict[str, dict] = {n: {} for n in names}
    extra: dict[str, dict] = {}
    for cid, rel, kind in clips_of(args.data, split):
        fp, tp = args.features / f"{cid}.npz", args.tracks / f"{cid}.json"
        if kind == "unknown" or not fp.exists() or not tp.exists():
            continue
        meta = json.loads(tp.read_text())
        w, h = args.size_cache.setdefault(cid, _video_size(args.data / rel))
        n = len(meta["frames"])
        boxes = [{} for _ in range(n)]
        for e in meta["frames"]:
            if e["f"] < n:
                boxes[e["f"]] = {o["id"]: (o["box"][0] * w, o["box"][1] * h, o["box"][2] * w, o["box"][3] * h) for o in e["objs"]}
        z = np.load(fp)
        step = int(z["step"])
        xs, ms, info = [], [], []
        for tid in np.unique(z["ids"]):
            sel = np.where(z["ids"] == tid)[0]
            order = sel[np.argsort(z["frames"][sel])]
            tr = {"frames": z["frames"][order].tolist(), "feats": z["feats"][order].astype(np.float32)}
            for x, m, _, f1 in windows_for_track(tr, step, 1, args.min_samples, 16):
                xs.append(x)
                ms.append(m)
                info.append((min(f1, n - 1), int(tid)))
        if not xs:
            continue
        x, m = np.stack(xs), np.stack(ms)
        s, pl = _scores(models, x, m)
        env = env_score(*clip_env_stats(args.data / rel))
        base = {"kind": kind, "fps": meta["fps"], "size": (w, h), "n": n, "boxes": boxes}
        ens_s = s[: args.n_members].mean(0)
        # Rows of ``s``: the members first, the reference model last.
        for name in names:
            sc = ens_s if name == "ensemble" else s[args.n_members]
            ups = sorted(((f, tid, float(v), 1.0, 0.0) for (f, tid), v in zip(info, sc)), key=lambda u: u[0])
            recs[name][cid] = dict(base, updates=ups)
        extra[cid] = {"info": info, "member_scores": s[: args.n_members], "member_light": pl[: args.n_members],
                      "gap": 1.0 - m.mean(1), "env": env}
        print(split, cid, kind, len(info), "updates", flush=True)
    return recs, extra


def _video_size(path: Path) -> tuple[int, int]:
    """Frame size of a video."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return size


def tune(recs: dict, annotations: dict, fa_weight: float = 1.0) -> tuple[tuple, dict]:
    """Grid search of ``tune_decision`` (same grid and objective) on valid records."""
    best = None
    for params in itertools.product(np.round(np.arange(0.05, 0.96, 0.05), 2), (1, 2, 3, 4), (3, 5, 8, 12), (1, 2, 4, 6)):
        mt = metrics(recs, tuple(params) + (0.0,), annotations)
        obj = mt["clip_recall"] - fa_weight * (mt["neg_clip_fa"] + mt["inactive_fa"]) - 0.05 * mt["fa_events_per_min"] + 0.1 * mt["loc_recall"]
        if best is None or obj > best[2]:
            best = (tuple(float(p) for p in params), mt, obj)
    return best[0], best[1]


def apply_safe_mode(rec: dict, extra: dict, params: tuple, est: UncertaintyEstimator, cfg: SafeModeConfig) -> dict:
    """Return a copy of ``rec`` whose updates only stay above threshold while the safe mode says PREEMPT."""
    from training.tune_decision import simulate

    thr = params[0]
    active = simulate(rec, *params, 0.0)
    pol = SafeModePolicy(cfg)
    fps = rec["fps"]
    idx = {(f, tid): k for k, (f, tid) in enumerate(extra["info"])}
    new_updates, n_caution = [], 0
    for f, tid, s, pe, pl in rec["updates"]:
        k = idx[(f, tid)]
        t = f / fps
        pol.frame(t)
        sig = est.signals(extra["member_scores"][:, k], extra["member_light"][:, k], 1.0 - extra["gap"][k], extra["env"])
        req = pol.step(t, tid, alarm=tid in active[f], score=s, threshold=thr, uncertainty=est(sig), env=extra["env"])
        n_caution += req == Request.CAUTION
        keep = req == Request.PREEMPT
        new_updates.append((f, tid, s if keep else min(s, thr * 0.5), pe, pl))
    return dict(rec, updates=new_updates), n_caution


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--uncertainty-report", type=Path, required=True, help="eval_c3_uncertainty report with combined_lr_model")
    ap.add_argument("--data", type=Path, default=Path("../dataset_ujednolicony"))
    ap.add_argument("--tracks", type=Path, default=Path("../cache/tracks"))
    ap.add_argument("--features", type=Path, default=Path("../cache/seq_feats"))
    ap.add_argument("--min-samples", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    dev = torch.device("cpu")
    models = [build_temporal_from(p, dev) for p in args.ckpts] + [build_temporal_from(args.ref, dev)]
    args.n_members = len(args.ckpts)
    args.size_cache = {}
    names = ["tcn_lab_replay", "ensemble"]
    annotations = {s: defaultdict(list) for s in ("valid", "test")}
    for line in (args.data / "pojazd/wideo/klatki_pojazdow.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["podzial"] in annotations:
            annotations[e["podzial"]][e["id"]].append(e)
    recs, extra = {}, {}
    for split in ("valid", "test"):
        recs[split], extra[split] = build_records(args, split, models, names)
    est = UncertaintyEstimator.from_report(args.uncertainty_report)
    u_high = json.loads(args.uncertainty_report.read_text())["combined_lr_model"].get("u_high_q80_valid_alarms", 0.8)
    report = {"note": "proxy from cached tracks and features, not the full detector", "configs": {}}
    for name in names:
        params, mv = tune(recs["valid"][name], annotations["valid"])
        mt = metrics(recs["test"][name], params + (0.0,), annotations["test"])
        report["configs"][name] = {"params": params, "valid": mv, "test": mt}
        print(name, params, "valid", json.dumps(mv), "\n  test", json.dumps(mt), flush=True)
    params = tuple(report["configs"]["ensemble"]["params"])
    for label, cfg in (("safe_mode_lapse", SafeModeConfig(u_high=u_high)),
                       ("safe_mode_timeout_preempt", SafeModeConfig(u_high=u_high, preempt_on_timeout=True))):
        res = {}
        for split in ("valid", "test"):
            new, n_caution = {}, 0
            for cid, rec in recs[split]["ensemble"].items():
                new[cid], nc = apply_safe_mode(rec, extra[split][cid], params, est, cfg)
                n_caution += nc
            res[split] = dict(metrics(new, params + (0.0,), annotations[split]), caution_updates=int(n_caution))
        report["configs"][label] = {"params": params, "u_high": u_high, **res}
        print(label, "valid", json.dumps(res["valid"]), "\n  test", json.dumps(res["test"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print("->", args.out)


if __name__ == "__main__":
    main()
