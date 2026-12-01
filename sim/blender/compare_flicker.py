"""Compare light-stream (flash / flicker) features of synthetic and real lights-on tracks.

Domains:

* ``real`` - assembled real windows (``training/build_sequences.py assemble
  --extended-flash --flicker-grid``; per frame ``[128 embedding | 12 flash | 96 grid]``),
  emergency types only, video sources only (no stills);
* ``carla`` / ``blender`` - per-track features of ``build_sequences extract
  --extended-flash --flicker-grid`` on tracks of ``training/extract_tracks.py --carla``,
  labelled from the per-frame ground truth exactly like ``add_carla`` (IoU >= 0.3
  actor match, light label per window).

The embedding is ignored: only path B (what the light stream / ``tcn2d`` sees).
Each window is summarised by flash-only temporal descriptors: per flash
dimension the window mean, temporal standard deviation and mean absolute frame
difference, and for the flicker grid the mean / max over the window of the
frame-vs-previous-frame difference per channel (V, blue, red) and the temporal
standard deviation of the current grid.

Reported: per-domain medians for lights on / off, per-descriptor ROC-AUC (on vs
off) in every domain, the KS distance of the synthetic lights-on distribution to
the real one, and a cross-domain transfer test (logistic regression on the
descriptors trained on one domain, ROC-AUC on another).

Usage::

    python -m sim.blender.compare_flicker --real-seq ../cache/night/grid/seq \
        --domain blender:../dataset_syntetyczny/blender_v1:../cache/blender_tracks:../cache/blender_feats_grid \
        --domain carla:../dataset_syntetyczny/carla_500:../cache/carla_tracks:../cache/carla_feats_grid \
        --out reports/blender_flicker_compare.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ev_pipeline.flash import EXTENDED_FEATURE_NAMES
from ev_pipeline.flicker import GRID_DIM
from ev_pipeline.labels import CIVILIAN
from training.build_sequences import carla_window_light, label_carla, windows_for_track

EMB = 128
NF = len(EXTENDED_FEATURE_NAMES)
WINDOW = 16


def descriptor_names() -> list[str]:
    """Names of the window descriptors."""
    names = []
    for stat in ("mean", "std", "absdiff"):
        names += [f"{n}_{stat}" for n in EXTENDED_FEATURE_NAMES]
    for ch in ("v", "blue", "red"):
        names += [f"grid_{ch}_dprev_mean", f"grid_{ch}_dprev_max", f"grid_{ch}_tstd"]
    return names


def describe(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Descriptors of windows ``x`` (N, T, D) with validity mask ``m`` (N, T)."""
    out = np.zeros((len(x), len(descriptor_names())), np.float32)
    for i in range(len(x)):
        v = x[i][m[i] > 0].astype(np.float32)
        if len(v) < 2:
            continue
        fl = v[:, EMB:EMB + NF]
        cur = v[:, EMB + NF:EMB + NF + GRID_DIM].reshape(len(v), -1, 3)
        prev = v[:, EMB + NF + GRID_DIM:EMB + NF + 2 * GRID_DIM].reshape(len(v), -1, 3)
        d = np.abs(cur - prev).mean(axis=1)              # (T, 3)
        tstd = cur.std(axis=0).mean(axis=0)              # (3,)
        grid = np.stack([d.mean(0), d.max(0), tstd], axis=1).ravel()
        out[i] = np.concatenate([fl.mean(0), fl.std(0), np.abs(np.diff(fl, axis=0)).mean(0), grid])
    return out


def real_windows(seq: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Real emergency video windows pooled over the splits.

    ``real``: types 0-2 (police / fire / ambulance), lights on (1) vs off (0);
    ``real_amber``: the same lights-on windows vs amber warning vehicles (type 3,
    light 0), the hard negatives of the light stream.
    """
    xs, ys, ts = [], [], []
    for split in ("train", "valid", "test"):
        z = np.load(seq / f"{split}.npz", allow_pickle=True)
        sel = (z["type"] != CIVILIAN) & (z["src"] <= 2) & np.isin(z["light"], [0, 1])
        xs.append(describe(z["x"][sel], z["m"][sel]))
        ys.append(z["light"][sel].astype(int))
        ts.append(z["type"][sel].astype(int))
    x, y, t = np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)
    em = t <= 2
    amber = (t == 3) & (y == 0)
    return {"real": (x[em], y[em]), "real_amber": (x[(em & (y == 1)) | amber], y[(em & (y == 1)) | amber])}


def synthetic_windows(root: Path, tracks: Path, feats: Path, stride: int = 2) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Descriptors, light labels and clip ids of the emergency windows of a synthetic domain."""
    xs, ms, ys, clips = [], [], [], []
    for feat_file in sorted(feats.glob("*.npz")):
        meta = json.loads((tracks / f"{feat_file.stem}.json").read_text())
        z = np.load(feat_file)
        step = int(z["step"])
        labelled = label_carla(meta, root)
        for tid in np.unique(z["ids"]):
            if int(tid) not in labelled or labelled[int(tid)][0] == CIVILIAN:
                continue
            sel = np.where(z["ids"] == tid)[0]
            order = sel[np.argsort(z["frames"][sel])]
            tr = {"frames": z["frames"][order].tolist(), "feats": z["feats"][order].astype(np.float32)}
            for x, m, f0, f1 in windows_for_track(tr, step, stride, 6, WINDOW):
                yl = carla_window_light(labelled[int(tid)][1], f0, f1)
                if yl in (0, 1):
                    xs.append(x)
                    ms.append(m)
                    ys.append(yl)
                    clips.append(meta["id"])
    if not xs:
        return np.zeros((0, len(descriptor_names())), np.float32), np.zeros(0, int), []
    return describe(np.stack(xs), np.stack(ms)), np.array(ys), clips


def auc(y: np.ndarray, s: np.ndarray) -> float | None:
    """ROC-AUC or ``None`` if one class is missing."""
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None


def main() -> None:
    """Compute the comparison and write the JSON report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-seq", type=Path, required=True)
    ap.add_argument("--domain", action="append", default=[], help="NAME:dataset_root:tracks_dir:features_dir")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    names = descriptor_names()
    data = real_windows(args.real_seq)
    for spec in args.domain:
        name, root, tracks, feats = spec.split(":")
        x, y, clips = synthetic_windows(Path(root), Path(tracks), Path(feats))
        data[name] = (x, y)
        with open(Path(root) / "manifest.csv", newline="") as fh:
            group = {r["id"]: r["coverage_group"] for r in csv.DictReader(fh)}
        g = np.array([group.get(c, "?") for c in clips])
        # Sub-domains: lights on vs plain lights-off only; rolling-shutter / amber subsets where present.
        plain = (y == 1) | np.isin(g, ["off_parked", "off_driving"])
        data[f"{name}_plainoff"] = (x[plain], y[plain])
        for sub, on_groups, off_groups in (("gs", ["active"], ["off_parked", "off_driving"]),
                                           ("rs", ["active_rolling_shutter"], ["off_parked", "off_driving"]),
                                           ("amber", ["active", "active_rolling_shutter"], ["off_amber_warning", "off_hazards",
                                                                                            "off_turn_left", "off_turn_right"])):
            sel = ((y == 1) & np.isin(g, on_groups)) | ((y == 0) & np.isin(g, off_groups))
            if (y[sel] == 1).any() and (y[sel] == 0).any():
                data[f"{name}_{sub}"] = (x[sel], y[sel])
    report = {"descriptors": names, "counts": {k: {"on": int((y == 1).sum()), "off": int((y == 0).sum())} for k, (x, y) in data.items()}}

    per = {}
    ref_on = data["real"][0][data["real"][1] == 1]
    for j, n in enumerate(names):
        row = {}
        for k, (x, y) in data.items():
            if len(y) == 0:
                continue
            row[k] = {"median_on": float(np.median(x[y == 1, j])) if (y == 1).any() else None,
                      "median_off": float(np.median(x[y == 0, j])) if (y == 0).any() else None,
                      "auc_on_vs_off": auc(y, x[:, j])}
            if not k.startswith("real") and (y == 1).any():
                row[k]["ks_on_vs_real_on"] = float(ks_2samp(x[y == 1, j], ref_on[:, j]).statistic)
        per[n] = row
    report["per_descriptor"] = per

    transfer = {}
    sources = [k for k in data if not k.startswith("real")] + ["real"]
    for src in sources:
        xs, ys = data[src]
        if len(np.unique(ys)) < 2:
            continue
        sc = StandardScaler().fit(xs)
        clf = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced").fit(sc.transform(xs), ys)
        # In-domain number is a 5-fold cross-validated AUC (by window; optimistic for correlated windows).
        transfer[src] = {dst: auc(yd, clf.decision_function(sc.transform(xd))) for dst, (xd, yd) in data.items()
                         if dst != src and len(yd)}
        from sklearn.model_selection import cross_val_predict
        from sklearn.pipeline import make_pipeline
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))
        transfer[src]["self_cv5"] = auc(ys, cross_val_predict(pipe, xs, ys, cv=5, method="decision_function"))
    report["transfer_auc"] = transfer
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["counts"]))
    print(json.dumps(transfer, indent=1))
    key = ["peak_rel_absdiff", "blue_share_std", "blown_share_std", "left_signal_std", "grid_v_dprev_mean", "grid_blue_dprev_mean",
           "grid_blue_dprev_max", "grid_red_dprev_mean", "grid_v_tstd"]
    for n in key:
        print(n, json.dumps({k: {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()} for k, v in per[n].items()}))


if __name__ == "__main__":
    main()
