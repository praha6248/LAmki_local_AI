"""Flash-pattern signature of a track and light-type classification (item c2).

Stage ``extract`` decodes every tracked video at its native frame rate and
describes each track box (whole box, not only the roof) by a coarse
``ROWS x COLS`` grid of photometric cell means without any threshold:
brightness ``V`` and the blue, red and amber chroma
(``B - (R+G)/2``, ``R - (G+B)/2``, ``(R+G)/2 - B``).

:func:`signature` turns a time series of such grids into a fixed vector that
describes the 1-8 Hz flicker pattern of the most flickering cells per colour:

* colour energy shares (blue / red / amber) of the band-limited flicker;
* dominant frequency, spectral peak sharpness and the share of energy in the
  harmonics (a double flash puts energy at 2x and 3x the cycle frequency);
* duty cycle and number of pulses per cycle of the dominant-colour signal;
* left/right correlation of the dominant colour (alternating beacons are
  anti-correlated, hazard lights are in phase, a turn signal is one-sided);
* vertical position and spread of the flickering cells (roof versus lamp
  height).

Stage ``mine-turn`` ranks civilian tracks by an amber 1-2.5 Hz one/two-sided
heuristic and writes image strips for visual verification (there are no
turn-signal labels in the data set). Stage ``evaluate`` trains small
classifiers (emergency beacon / amber warning / turn signal or hazards and an
optional "no flash" class) on train and reports valid / test results. Stage
``freq-check`` compares flash-rate estimates with the manual 0.1 s on/off
phase labels. Stage ``external`` tests the classifiers per clip on the real
test clips plus an external, evaluation-only clip list.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROWS, COLS = 4, 8
CHANNELS = ("v", "blue", "red", "amber")
GRID_DIM = ROWS * COLS * len(CHANNELS)
BAND = (1.0, 8.0)
COLOR_IDX = {"blue": 1, "red": 2, "amber": 3}

SIG_NAMES: tuple[str, ...] = (
    "e_total",
    "share_blue",
    "share_red",
    "share_amber",
    "share_v",
    "f_dom",
    "peak_sharp",
    "harm_ratio",
    "low_band_share",
    "duty",
    "pulses_per_cycle",
    "lr_corr",
    "lr_balance",
    "row_center",
    "row_spread",
    "col_spread",
    "n_active",
    "f_dom_blue",
    "f_dom_red",
    "f_dom_amber",
    "intra_frame",
)


def cell_grid(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
    """Return ``(GRID_DIM,)`` cell means of V and the three chroma of a pixel box."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < COLS or y2 - y1 < ROWS:
        return None
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    small = cv2.resize(roi, (COLS * 4, ROWS * 4), interpolation=cv2.INTER_AREA)
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    v = np.maximum(np.maximum(b, g), r)
    blue = np.maximum(0.0, b - 0.5 * (r + g))
    red = np.maximum(0.0, r - 0.5 * (g + b))
    amber = np.maximum(0.0, np.minimum(r, g) - b)
    chans = np.stack([v, blue, red, amber], -1) / 255.0
    return chans.reshape(ROWS, 4, COLS, 4, 4).mean(axis=(1, 3)).reshape(-1).astype(np.float32)


def _extract_one(job: tuple[str, str, str]) -> str:
    """Extract the grids of all tracks of one video (worker)."""
    track_file, data, out = job
    meta = json.loads(Path(track_file).read_text())
    target = Path(out) / f"{meta['id']}.npz"
    if target.exists():
        return f"{meta['id']}: cached"
    cap = cv2.VideoCapture(str(Path(data) / meta["mp4"]))
    ids, frames, boxes, grids = [], [], [], []
    for entry in meta["frames"]:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        for obj in entry["objs"]:
            x1, y1, x2, y2 = obj["box"]
            if min((x2 - x1) * w, (y2 - y1) * h) < 16:
                continue
            g = cell_grid(frame, (x1 * w, y1 * h, x2 * w, y2 * h))
            if g is None:
                continue
            ids.append(obj["id"])
            frames.append(entry["f"])
            boxes.append(obj["box"])
            grids.append(g)
    cap.release()
    np.savez_compressed(
        target,
        ids=np.array(ids, np.int32),
        frames=np.array(frames, np.int32),
        boxes=np.array(boxes, np.float32).reshape(-1, 4),
        grids=(np.stack(grids) if grids else np.zeros((0, GRID_DIM))).astype(np.float16),
        fps=float(meta["fps"]),
    )
    return f"{meta['id']}: {len(ids)} boxes"


def extract(args: argparse.Namespace) -> None:
    """Extract grids of every track file in parallel."""
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(p), str(args.data), str(args.out)) for p in sorted(args.tracks.glob("*.json"))]
    with Pool(args.workers) as pool:
        for msg in pool.imap_unordered(_extract_one, jobs):
            print(msg, flush=True)


def _band_spectrum(x: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Power spectrum of demeaned, Hann-windowed signals along axis 0, with zero padding."""
    t = x.shape[0]
    n = max(256, 1 << int(np.ceil(np.log2(4 * t))))
    xw = (x - x.mean(0, keepdims=True)) * np.hanning(t)[:, None]
    spec = np.abs(np.fft.rfft(xw, n=n, axis=0)) ** 2 / t
    return np.fft.rfftfreq(n, 1.0 / fps), spec


def signature(grids: np.ndarray, fps: float, top_k: int = 3) -> np.ndarray:
    """Return the ``(len(SIG_NAMES),)`` flash-pattern signature of ``(T, GRID_DIM)`` grids."""
    out = np.zeros(len(SIG_NAMES), np.float32)
    t = len(grids)
    if t < 16:
        return out
    g = grids.astype(np.float32).reshape(t, ROWS * COLS, len(CHANNELS)).copy()
    # Half-wave rectify signed chroma channels so blue (B - (R+G)/2) and amber
    # ((R+G)/2 - B) do not produce identical power spectra |FFT(x)|^2 == |FFT(-x)|^2.
    g[..., 1:] = np.maximum(0.0, g[..., 1:])
    # Remove slow drift (illumination, box motion) with a ~1 s moving average.
    k = max(3, int(round(fps * 0.8)) | 1)
    pad = np.pad(g, ((k // 2, k // 2), (0, 0), (0, 0)), mode="edge")
    trend = np.cumsum(pad, 0)
    trend = (trend[k:] - trend[:-k]) / k
    hp = g - np.concatenate([trend[:1], trend])[: t] if len(trend) >= t else g - g.mean(0)
    freqs, spec = _band_spectrum(hp.reshape(t, -1), fps)
    spec = spec.reshape(len(freqs), ROWS * COLS, len(CHANNELS))
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    e_cell = spec[band].sum(0)  # (cells, channels)
    e_chan = np.sort(e_cell, 0)[-top_k:].sum(0)  # energy of the top-k cells per channel
    tot = float(e_chan.sum()) + 1e-9
    out[0] = np.log10(tot + 1e-9)
    out[1:5] = [e_chan[1] / tot, e_chan[2] / tot, e_chan[3] / tot, e_chan[0] / tot]
    chroma = e_chan[1:]
    dom_c = 1 + int(np.argmax(chroma)) if chroma.max() > 0.25 * e_chan[0] else 0
    cells = np.argsort(e_cell[:, dom_c])[-top_k:]
    sig = hp[:, cells, dom_c]
    sp = spec[:, cells, dom_c].sum(1)
    sb = np.where(band, sp, 0)
    i = int(np.argmax(sb))
    f0 = float(freqs[i])
    out[5] = f0
    out[6] = float(sb[i] / (sb[band].mean() + 1e-12))
    harm = 0.0
    for m in (2, 3):
        j = int(np.argmin(np.abs(freqs - m * f0)))
        harm += float(sp[max(0, j - 1) : j + 2].sum())
    out[7] = harm / (float(sp[max(0, i - 1) : i + 2].sum()) + 1e-12)
    out[8] = float(sp[(freqs >= 0.5) & (freqs < 2.5)].sum() / (sp[(freqs >= 0.5) & (freqs <= BAND[1])].sum() + 1e-12))
    s = sig.mean(1)
    s = (s - s.min()) / (np.ptp(s) + 1e-9)
    out[9] = float((s > 0.5).mean())
    # Pulses per cycle: rising edges through 0.5 per detected cycle.
    rises = int(((s[1:] > 0.5) & (s[:-1] <= 0.5)).sum())
    cycles = max(1e-3, f0 * t / fps)
    out[10] = rises / cycles
    # Left / right halves of the dominant colour.
    ch = hp[:, :, dom_c].reshape(t, ROWS, COLS)
    left, right = ch[:, :, : COLS // 2].mean((1, 2)), ch[:, :, COLS // 2 :].mean((1, 2))
    el, er = e_cell[:, dom_c].reshape(ROWS, COLS)[:, : COLS // 2].sum(), e_cell[:, dom_c].reshape(ROWS, COLS)[:, COLS // 2 :].sum()
    lc = e_cell[:, dom_c].reshape(ROWS, COLS)
    li = np.unravel_index(np.argmax(lc[:, : COLS // 2]), (ROWS, COLS // 2))
    ri = np.unravel_index(np.argmax(lc[:, COLS // 2 :]), (ROWS, COLS // 2))
    a, b = ch[:, li[0], li[1]], ch[:, ri[0], COLS // 2 + ri[1]]
    out[11] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else 0.0
    out[12] = float(abs(el - er) / (el + er + 1e-12))
    w = e_cell[:, dom_c].reshape(ROWS, COLS)
    wr = w.sum(1) / (w.sum() + 1e-12)
    wc = w.sum(0) / (w.sum() + 1e-12)
    rows_idx = np.arange(ROWS) / (ROWS - 1)
    cols_idx = np.arange(COLS) / (COLS - 1)
    out[13] = float((wr * rows_idx).sum())
    out[14] = float(np.sqrt((wr * (rows_idx - out[13]) ** 2).sum()))
    cc = float((wc * cols_idx).sum())
    out[15] = float(np.sqrt((wc * (cols_idx - cc) ** 2).sum()))
    out[16] = float((e_cell[:, dom_c] > 0.25 * e_cell[:, dom_c].max()).sum()) / (ROWS * COLS)
    for n, c in ((17, 1), (18, 2), (19, 3)):
        spc = np.where(band, spec[:, np.argsort(e_cell[:, c])[-top_k:], c].sum(1), 0)
        out[n] = float(freqs[int(np.argmax(spc))])
    # Frame-to-frame change relative to the 1-8 Hz amplitude (fast pulses / strobe).
    d = np.abs(np.diff(g[:, cells, dom_c], axis=0)).mean()
    out[20] = float(d / (np.sqrt(sb[band].sum() / max(1, band.sum())) + 1e-6))
    return out


def _windows(n: int, length: int, stride: int) -> list[tuple[int, int]]:
    """Start/end indices of sliding windows over ``n`` samples."""
    if n < length:
        return []
    return [(s, s + length) for s in range(0, n - length + 1, stride)]


def load_track_series(npz: Path) -> tuple[float, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Return ``(fps, {track_id: (frames, boxes, grids)})`` of one grid file."""
    z = np.load(npz)
    out = {}
    for tid in np.unique(z["ids"]):
        sel = z["ids"] == tid
        out[int(tid)] = (z["frames"][sel], z["boxes"][sel], z["grids"][sel].astype(np.float32))
    return float(z["fps"]), out


def contiguous(frames: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    """Index ranges of runs of frames without gaps larger than ``max_gap``."""
    if len(frames) == 0:
        return []
    cuts = np.where(np.diff(frames) > max_gap)[0]
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts + 1, len(frames)]
    return list(zip(starts.tolist(), ends.tolist()))


def build_windows(args: argparse.Namespace) -> list[dict]:
    """Labelled signature windows of all real long clips plus mined turn signals."""
    from training.build_sequences import label_video, load_annotations, load_light_intervals, window_light

    intervals_em, active_em = load_light_intervals(args.data, args.light_labels, include_warning_lights=False)
    intervals_all, active_all = load_light_intervals(args.data, args.light_labels, include_warning_lights=True)
    annotations = load_annotations(args.data)
    turn = {}
    if args.turn_labels and args.turn_labels.exists():
        for r in csv.DictReader(open(args.turn_labels)):
            if r["label"] in ("turn", "hazard", "none"):
                turn[(r["clip"], int(r["track"]))] = r["label"]
    rows = []
    for tp in sorted(args.tracks.glob("*.json")):
        meta = json.loads(tp.read_text())
        gp = args.grids / f"{meta['id']}.npz"
        if not gp.exists():
            continue
        fps, series = load_track_series(gp)
        labels = label_video(meta, annotations) if meta["id"].startswith("ev_") else {}
        win = int(round(args.window_s * fps))
        stride = max(1, int(round(args.stride_s * fps)))
        for tid, (frames, boxes, grids) in series.items():
            lab = labels.get(tid)
            tl = turn.get((meta["id"], tid))
            if lab is None and tl is None:
                continue
            for a, b in contiguous(frames):
                for s, e in _windows(b - a, win, stride):
                    f0, f1 = frames[a + s], frames[a + e - 1]
                    t0, t1 = f0 / fps, f1 / fps
                    if tl is not None:
                        cls = {"turn": "turn", "hazard": "turn", "none": "none"}[tl]
                    else:
                        vt, warn = lab
                        if vt == 4:
                            continue
                        light = window_light(meta["id"], t0, t1, intervals_all if warn else intervals_em, active_all if warn else active_em)
                        if light == 1:
                            cls = "warning" if warn else "emergency"
                        elif light == 0:
                            cls = "none"
                        else:
                            continue
                    rows.append({
                        "clip": meta["id"], "track": tid, "split": meta["split"], "klasa": meta["klasa"],
                        "cls": cls, "t0": t0, "t1": t1,
                        "box_h": float(np.median((boxes[a + s : a + e, 3] - boxes[a + s : a + e, 1]))),
                        "sig": signature(grids[a + s : a + e], fps).tolist(),
                    })
    return rows


def _turn_score(sig: np.ndarray) -> float:
    """Heuristic turn-signal score of a signature (amber, ~1-2.5 Hz, regular, low on the box)."""
    s = dict(zip(SIG_NAMES, sig))
    if not (0.9 <= s["f_dom_amber"] <= 2.6):
        return 0.0
    return float(s["share_amber"] * min(s["peak_sharp"], 20) * (0.5 + s["row_center"]) * (s["e_total"] > -3.5))


def mine_turn(args: argparse.Namespace) -> None:
    """Rank non-emergency tracks by the amber turn-signal heuristic and dump strips for checking."""
    from training.build_sequences import label_video, load_annotations

    annotations = load_annotations(args.data)
    cands = []
    for tp in sorted(args.tracks.glob("*.json")):
        meta = json.loads(tp.read_text())
        gp = args.grids / f"{meta['id']}.npz"
        if not gp.exists():
            continue
        fps, series = load_track_series(gp)
        labels = label_video(meta, annotations) if meta["id"].startswith("ev_") else {}
        win = int(round(args.window_s * fps))
        for tid, (frames, boxes, grids) in series.items():
            if tid in labels and labels[tid][0] != 4:
                continue
            best = (0.0, None)
            for a, b in contiguous(frames):
                for s, e in _windows(b - a, win, max(1, win // 2)):
                    sc = _turn_score(signature(grids[a + s : a + e], fps))
                    if sc > best[0]:
                        best = (sc, (int(frames[a + s]), int(frames[a + e - 1])))
            if best[1] is not None:
                cands.append((best[0], meta["id"], tid, best[1], meta["mp4"], fps))
    cands.sort(reverse=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "turn_candidates.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["rank", "score", "clip", "track", "f0", "f1"])
        for r, (sc, clip, tid, (f0, f1), _, _) in enumerate(cands[: args.top]):
            wr.writerow([r, f"{sc:.3f}", clip, tid, f0, f1])
    # Strips: 12 frames across the window of each top candidate.
    for r, (sc, clip, tid, (f0, f1), mp4, fps) in enumerate(cands[: args.top]):
        meta = json.loads((args.tracks / f"{clip}.json").read_text())
        boxes = {e["f"]: next((o["box"] for o in e["objs"] if o["id"] == tid), None) for e in meta["frames"]}
        want = set(np.linspace(f0, f1, 12).round().astype(int).tolist())
        cap = cv2.VideoCapture(str(args.data / mp4))
        tiles, idx = [], 0
        while idx <= f1:
            ok, fr = cap.read()
            if not ok:
                break
            if idx in want and boxes.get(idx) is not None:
                h, w = fr.shape[:2]
                x1, y1, x2, y2 = boxes[idx]
                crop = fr[int(y1 * h) : int(y2 * h) + 1, int(x1 * w) : int(x2 * w) + 1]
                tiles.append(cv2.resize(crop, (120, 90), interpolation=cv2.INTER_LINEAR))
            idx += 1
        cap.release()
        if tiles:
            cv2.imwrite(str(args.out / f"cand_{r:03d}_{clip}_{tid}.jpg"), np.hstack(tiles))
    print(f"{len(cands)} candidates, top {args.top} written to {args.out}")


def evaluate(args: argparse.Namespace) -> None:
    """Train light-type classifiers on train windows and report valid / test results."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = build_windows(args)
    classes = args.classes.split(",")
    rows = [r for r in rows if r["cls"] in classes]
    counts = defaultdict(lambda: defaultdict(int))
    tracks = defaultdict(lambda: defaultdict(set))
    for r in rows:
        counts[r["split"]][r["cls"]] += 1
        tracks[r["split"]][r["cls"]].add((r["clip"], r["track"]))
    report = {"classes": classes, "windows": {k: dict(v) for k, v in counts.items()},
              "tracks": {k: {c: len(s) for c, s in v.items()} for k, v in tracks.items()}, "results": {}}
    print(json.dumps(report["windows"]), json.dumps(report["tracks"]))
    X = {s: np.array([r["sig"] for r in rows if r["split"] == s], np.float32) for s in ("train", "valid", "test")}
    y = {s: np.array([classes.index(r["cls"]) for r in rows if r["split"] == s]) for s in ("train", "valid", "test")}
    # Class-balanced sample weights (emergency windows dominate).
    cw = {c: len(y["train"]) / (len(classes) * max(1, (y["train"] == c).sum())) for c in range(len(classes))}
    sw = np.array([cw[c] for c in y["train"]])
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "gbdt": HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0),
    }
    for name, model in models.items():
        if name == "logreg":
            model.fit(X["train"], y["train"], logisticregression__sample_weight=sw)
        else:
            model.fit(X["train"], y["train"], sample_weight=sw)
        res = {}
        for split in ("valid", "test"):
            if len(y[split]) == 0:
                continue
            pred = model.predict(X[split])
            present = sorted(set(y[split]) | set(pred))
            res[split] = {
                "balanced_acc": float(balanced_accuracy_score(y[split], pred)),
                "confusion": confusion_matrix(y[split], pred, labels=list(range(len(classes)))).tolist(),
                "report": classification_report(y[split], pred, labels=present, target_names=[classes[i] for i in present], output_dict=True, zero_division=0),
            }
            print(f"{name} {split} balanced acc {res[split]['balanced_acc']:.3f}\n{np.array(res[split]['confusion'])}")
        report["results"][name] = res
    # 5-fold clip-grouped CV across all windows so rare classes (e.g. warning) get full coverage.
    all_X = np.array([r["sig"] for r in rows], np.float32)
    all_y = np.array([classes.index(r["cls"]) for r in rows])
    all_groups = np.array([r["clip"] for r in rows])
    if len(set(all_y)) >= 2:
        sgkf = StratifiedGroupKFold(n_splits=5)
        oof = np.zeros_like(all_y)
        for tr_idx, va_idx in sgkf.split(all_X, all_y, all_groups):
            cw_f = {c: len(tr_idx) / (len(classes) * max(1, int((all_y[tr_idx] == c).sum()))) for c in range(len(classes))}
            sw_f = np.array([cw_f[c] for c in all_y[tr_idx]])
            clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0)
            clf.fit(all_X[tr_idx], all_y[tr_idx], sample_weight=sw_f)
            oof[va_idx] = clf.predict(all_X[va_idx])
        present = sorted(set(all_y) | set(oof))
        report["results"].setdefault("gbdt", {})["cv5_by_clip"] = {
            "balanced_acc": float(balanced_accuracy_score(all_y, oof)),
            "confusion": confusion_matrix(all_y, oof, labels=list(range(len(classes)))).tolist(),
            "report": classification_report(all_y, oof, labels=present, target_names=[classes[i] for i in present], output_dict=True, zero_division=0),
        }
        print(f"gbdt cv5_by_clip balanced acc {report['results']['gbdt']['cv5_by_clip']['balanced_acc']:.3f}\n{np.array(report['results']['gbdt']['cv5_by_clip']['confusion'])}")
    # Rule baseline: colour only (blue/red -> emergency, amber -> warning).
    for split in ("valid", "test"):
        if len(y[split]) == 0:
            continue
        si = SIG_NAMES.index
        pred = []
        for v in X[split]:
            amber = v[si("share_amber")] > max(v[si("share_blue")], v[si("share_red")])
            pred.append(classes.index("warning") if amber and "warning" in classes else classes.index("emergency"))
        report["results"].setdefault("colour_rule", {})[split] = {
            "balanced_acc": float(balanced_accuracy_score(y[split], pred)),
            "confusion": confusion_matrix(y[split], pred, labels=list(range(len(classes)))).tolist(),
        }
    # Feature medians per class (train+valid) for the report.
    allx = np.concatenate([X["train"], X["valid"]])
    ally = np.concatenate([y["train"], y["valid"]])
    report["medians"] = {classes[c]: dict(zip(SIG_NAMES, np.median(allx[ally == c], 0).round(3).tolist())) for c in range(len(classes)) if (ally == c).any()}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1))
    print("->", args.report)


def _freq_estimates(grids: np.ndarray, fps: float, channel: int) -> tuple[float, float, float]:
    """Flash-rate estimates of one colour channel: spectrum argmax, f-weighted spectrum, autocorrelation."""
    t = len(grids)
    g = grids.reshape(t, ROWS * COLS, len(CHANNELS)).astype(np.float32).copy()
    g[..., 1:] = np.maximum(0.0, g[..., 1:])
    x = g[:, :, channel]
    k = max(3, int(fps * 0.5) | 1)
    cs = np.cumsum(np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge"), 0)
    hp = x - ((cs[k - 1 :] - np.r_[np.zeros((1, x.shape[1])), cs[:-k]]) / k)[:t]
    freqs, p_all = _band_spectrum(hp, fps)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    cells = np.argsort(p_all[band].sum(0))[-3:]
    p = p_all[:, cells].sum(1)
    f_a = float(freqs[np.argmax(np.where(band, p, 0))])
    f_b = float(freqs[np.argmax(np.where(band, p * freqs, 0))])
    sig = hp[:, cells].mean(1)
    sig = sig - sig.mean()
    ac = np.correlate(sig, sig, "full")[t - 1 :]
    lo, hi = max(1, int(fps / BAND[1])), min(int(fps / BAND[0]), t - 2)
    f_c = float(fps / (lo + int(np.argmax(ac[lo : hi + 1])))) if hi > lo else 0.0
    return f_a, f_b, f_c


def freq_check(args: argparse.Namespace) -> None:
    """Compare flash-rate estimates with the rate of the manual 0.1 s on/off phase labels (sekwencje_migania)."""
    from training.build_sequences import label_video, load_annotations

    annotations = load_annotations(args.data)
    rows = []
    for line in (args.data / "lampa/wideo/dlugie/sekwencje_migania.jsonl").read_text().splitlines():
        s = json.loads(line)
        st = np.array([f["state"] == "on" for f in s["frames"]])
        ts = np.array([f["timestamp_s"] for f in s["frames"]])
        gp = args.grids / f"{s['id']}.npz"
        if s["state"] != "flashing" or len(st) < 6 or not gp.exists():
            continue
        gt = float(((st[1:]) & (~st[:-1])).sum() / (ts[-1] - ts[0]))
        meta = json.loads((args.tracks / f"{s['id']}.json").read_text())
        fps, series = load_track_series(gp)
        labels = label_video(meta, annotations)
        best = None
        for tid, (frames, _, grids) in series.items():
            if tid not in labels:
                continue
            sel = (frames >= (s["start_s"] - 0.5) * fps) & (frames <= (s["end_s"] + 0.5) * fps)
            if sel.sum() >= 16 and (best is None or sel.sum() > best[0]):
                best = (int(sel.sum()), grids[sel])
        if best is not None:
            rows.append({"clip": s["id"], "color": s["color"], "gt_hz": round(gt, 3), "duration_s": round(float(ts[-1] - ts[0]), 2),
                         "est_hz": [round(v, 3) for v in _freq_estimates(best[1], fps, COLOR_IDX.get(s["color"], 1))]})
    gt = np.array([r["gt_hz"] for r in rows])
    est = np.array([r["est_hz"] for r in rows])
    summary = {}
    for i, name in enumerate(("spectrum_argmax", "f_weighted_spectrum", "autocorrelation")):
        summary[name] = {"within_0p5_hz": int((np.abs(est[:, i] - gt) <= 0.5).sum()), "n": len(rows),
                         "pearson": round(float(np.corrcoef(gt, est[:, i])[0, 1]), 3), "median_hz": round(float(np.median(est[:, i])), 3)}
        print(name, summary[name])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"summary": summary, "gt_median_hz": float(np.median(gt)), "rows": rows}, indent=1))
    print("->", args.report)


def _whole_frame_grids(mp4: str, max_frames: int = 900) -> tuple[float, np.ndarray]:
    """Grids of the whole frame (fallback for close-ups where no vehicle is detected)."""
    cap = cv2.VideoCapture(mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    while len(out) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        g = cell_grid(fr, (0, 0, fr.shape[1], fr.shape[0]))
        if g is not None:
            out.append(g)
    cap.release()
    return float(fps), np.stack(out) if out else np.zeros((0, GRID_DIM), np.float32)


def _rule_class(sig: np.ndarray) -> str:
    """Hand rule from the train/valid medians: weak flicker -> none, amber one-sided or low -> turn, amber -> warning, else emergency."""
    v = dict(zip(SIG_NAMES, sig))
    if v["e_total"] < -0.7:
        return "none"
    colour = max(("blue", "red", "amber"), key=lambda c: v[f"share_{c}"])
    if colour == "amber":
        return "turn" if (v["lr_balance"] > 0.5 or v["row_center"] > 0.5) else "warning"
    return "emergency"


def external(args: argparse.Namespace) -> None:
    """External, evaluation-only c2 test.

    Classifiers are trained on the real train + valid windows (emergency /
    warning / none; there is no turn-signal training data). They are tested per
    clip on the real test clips (emergency with lights on, emergency with
    lights off -> none) and on an external clip list (``--ext-manifest`` CSV with
    ``id, plik, klasa, light_state``: ``warning`` / ``turn_hazard`` with lights
    active, ``no_visible_lights`` -> none). Per clip, the track with the
    strongest band-limited flicker is used (mean class probability over its
    windows); clips without a usable track fall back to whole-frame grids.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train_classes = ["emergency", "warning", "none"]
    all_classes = ["emergency", "warning", "turn", "none"]
    rows = build_windows(args)
    tr = [r for r in rows if r["split"] in ("train", "valid") and r["cls"] in train_classes]
    X = np.array([r["sig"] for r in tr], np.float32)
    y = np.array([train_classes.index(r["cls"]) for r in tr])
    cw = {c: len(y) / (3 * max(1, (y == c).sum())) for c in range(3)}
    sw = np.array([cw[c] for c in y])
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "gbdt": HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0),
    }
    models["logreg"].fit(X, y, logisticregression__sample_weight=sw)
    models["gbdt"].fit(X, y, sample_weight=sw)

    # Test clips: real test (per clip, labelled tracks only) ...
    clips: list[dict] = []
    by_clip = defaultdict(list)
    for r in rows:
        if r["split"] == "test" and r["cls"] in ("emergency", "none"):
            by_clip[(r["clip"], r["cls"])].append(r)
    for (clip, cls), rs in sorted(by_clip.items()):
        clips.append({"clip": clip, "source": "real_test", "truth": cls, "sigs": np.array([r["sig"] for r in rs], np.float32),
                      "fallback": False})
    # ... and the external list.
    win_s, stride_s = args.window_s, args.stride_s
    for r in csv.DictReader(open(args.ext_manifest)):
        truth = "none" if r["light_state"] == "no_visible_lights" else ("turn" if r["klasa"] == "turn_hazard" else "warning")
        gp = args.ext_grids / f"{r['id']}.npz"
        best, fallback = None, False
        if gp.exists():
            fps, series = load_track_series(gp)
            win, stride = int(round(win_s * fps)), max(1, int(round(stride_s * fps)))
            for tid, (frames, _, grids) in series.items():
                sigs = [signature(grids[a + s0 : a + e0], fps) for a, b in contiguous(frames) for s0, e0 in _windows(b - a, win, stride)]
                if sigs:
                    sigs = np.array(sigs, np.float32)
                    energy = float(np.mean(sigs[:, 0]))
                    if best is None or energy > best[0]:
                        best = (energy, sigs, tid)
        if best is None:
            fps, grids = _whole_frame_grids(r["plik"])
            win, stride = int(round(win_s * fps)), max(1, int(round(stride_s * fps)))
            sigs = [signature(grids[s0:e0], fps) for s0, e0 in _windows(len(grids), win, stride)]
            if not sigs:
                continue
            best, fallback = (0.0, np.array(sigs, np.float32), -1), True
        clips.append({"clip": r["id"], "source": f"external_{r['light_state']}", "truth": truth, "sigs": best[1],
                      "fallback": fallback, "track": int(best[2])})

    report = {"train_windows": {c: int((y == i).sum()) for i, c in enumerate(train_classes)}, "clips": [], "results": {}}
    preds = {"logreg": [], "gbdt": [], "rule": []}
    for c in clips:
        out = {"clip": c["clip"], "source": c["source"], "truth": c["truth"], "fallback": c["fallback"], "windows": int(len(c["sigs"]))}
        for name, model in models.items():
            p = model.predict_proba(c["sigs"]).mean(0)
            out[name] = train_classes[int(np.argmax(p))]
            out[f"{name}_proba"] = [round(float(v), 3) for v in p]
            preds[name].append(out[name])
        votes = [_rule_class(sg) for sg in c["sigs"]]
        out["rule"] = max(set(votes), key=votes.count)
        preds["rule"].append(out["rule"])
        med = np.median(c["sigs"], 0)
        out["median_sig"] = {k: round(float(med[SIG_NAMES.index(k)]), 3) for k in
                             ("e_total", "share_blue", "share_red", "share_amber", "f_dom", "duty", "lr_corr", "lr_balance", "row_center")}
        report["clips"].append(out)
    truth = [c["truth"] for c in clips]
    for name, pr in preds.items():
        conf = np.zeros((4, 4), int)
        for t, p in zip(truth, pr):
            conf[all_classes.index(t), all_classes.index(p)] += 1
        recall = {c: (round(float(conf[i, i] / conf[i].sum()), 3) if conf[i].sum() else None) for i, c in enumerate(all_classes)}
        present = [r for r in recall.values() if r is not None]
        report["results"][name] = {"confusion_rows_truth_cols_pred": conf.tolist(), "recall": recall,
                                   "balanced_acc": round(float(np.mean(present)), 3)}
        print(name, "balanced acc", report["results"][name]["balanced_acc"], recall, "\n", conf)
    report["classes"] = all_classes
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1))
    print("->", args.report)


def main() -> None:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("extract", "mine-turn", "evaluate", "freq-check", "external"))
    ap.add_argument("--data", type=Path, default=Path("../dataset_ujednolicony"))
    ap.add_argument("--tracks", type=Path, default=Path("../cache/tracks"))
    ap.add_argument("--grids", type=Path, default=Path("../cache/c2_grids"))
    ap.add_argument("--out", type=Path, default=Path("../cache/c2_grids"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--window-s", type=float, default=2.5)
    ap.add_argument("--stride-s", type=float, default=1.0)
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--light-labels", type=Path, default=Path("labels/light_state_long.csv"))
    ap.add_argument("--turn-labels", type=Path, default=Path("labels/turn_signal_tracks.csv"))
    ap.add_argument("--classes", default="emergency,warning,turn,none")
    ap.add_argument("--ext-manifest", type=Path, help="external clip list (CSV id, plik, klasa, light_state)")
    ap.add_argument("--ext-grids", type=Path, help="grids of the external clips (stage extract)")
    ap.add_argument("--report", type=Path, default=Path("reports/flash_signature.json"))
    args = ap.parse_args()
    {"extract": extract, "mine-turn": mine_turn, "evaluate": evaluate, "freq-check": freq_check, "external": external}[args.stage](args)


if __name__ == "__main__":
    main()
