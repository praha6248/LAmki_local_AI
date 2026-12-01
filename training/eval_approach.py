"""Evaluate approach direction and ETA (``ev_pipeline.approach``) on the CARLA clips of ``carla_500``.

Ground truth: ``ev_track`` in each clip's JSON is the emergency vehicle's position in the ego
vehicle frame (x forward, y right, metres) every 15 frames (0.5 s). The camera sits ``camera.x``
metres ahead of the ego origin, so the range along the optical axis is ``Z = x - camera.x``.

* Direction (per frame, from the GT range rate dZ/dt over +-0.5 s): ``approaching`` if
  ``dZ/dt < -rate_mps``, ``receding`` if ``> +rate_mps``, otherwise ``not moving in depth``
  (parked, crossing, waiting). Predictions come from the estimator fed with the EV's track boxes
  of the per-frame JSONL (a perfect tracker; optional Gaussian box jitter imitates detector noise).
* ETA: a virtual stop line ``--stop-m`` metres ahead of the camera is projected into the image
  (pinhole with the clip's fov, pitch and camera height; the barrel lens is undone on the boxes
  with ``generator_syntetyczny/lens.py`` unless ``--keep-distortion``). The GT ETA is the time
  the interpolated ``Z(t)`` reaches the stop line inside the clip. Frames where the estimator
  says approaching and a GT crossing exists are scored.

  OCL_ICD_VENDORS=/nonexistent PYTHONPATH=. python -m training.eval_approach \\
      --carla ../dataset_syntetyczny/carla_500 --out output/approach_eval
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ev_pipeline.approach import ApproachConfig, ApproachEstimator, ground_row, horizon_row

EV_CLS = {"vehicle.ambulance.ford": "karetki", "vehicle.dodgecop.charger": "policja", "vehicle.firetruck.actors": "straz_pozarna"}
W, H, FPS = 1280, 720, 30.0


def gt_series(clip: dict):
    """(t, Z) at 0.5 s steps; Z is the range along the camera axis."""
    tr = np.array(clip["ev_track"], float)
    t = np.arange(len(tr)) * 0.5
    return t, tr[:, 0] - clip["camera"]["x"], tr[:, 1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carla", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("output/approach_eval"))
    ap.add_argument("--stop-m", type=float, nargs="+", default=[10.0, 20.0])
    ap.add_argument("--rate-mps", type=float, default=1.5, help="GT |dZ/dt| that counts as moving in depth")
    ap.add_argument("--jitter", type=float, nargs="+", default=[0.0, 0.03], help="box noise, fraction of box height")
    ap.add_argument("--keep-distortion", action="store_true")
    ap.add_argument("--generator-dir", type=Path, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="ApproachConfig overrides, e.g. min_rate=0.08 cross_ratio=5")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    a = ap.parse_args()
    gen_dir = a.generator_dir or a.carla.resolve().parents[1] / "generator_syntetyczny"
    sys.path.insert(0, str(gen_dir))
    import lens  # noqa: E402

    a.out.mkdir(parents=True, exist_ok=True)
    overrides = {k: float(v) for k, v in (x.split("=") for x in a.set)}
    clips = []
    for jf in sorted(glob.glob(str(a.carla / "*" / "**" / "carla_*.json"), recursive=True)):
        c = json.loads(Path(jf).read_text())
        if c.get("status") == "ok" and c.get("ev_track") and Path(jf[:-5] + ".jsonl").exists():
            clips.append((jf, c))
    print(f"{len(clips)} clips", flush=True)
    rng = np.random.default_rng(0)
    results = {}
    for jit in a.jitter:
        for undist in ([False] if a.keep_distortion else [True, False]):
            key = f"jitter{jit:g}_{'undist' if undist else 'raw'}"
            conf = Counter()
            eta_rows = defaultdict(list)    # stop_m -> [(gt, est, scenario)]
            per_scn = defaultdict(Counter)
            for jf, c in clips:
                cam = c["camera"]
                kx = cam.get("lens_k", 0.0)
                hz = horizon_row(cam["fov"], cam["pitch"], W, H)
                f_px = W / (2 * math.tan(math.radians(cam["fov"]) / 2))
                ests = {sm: ApproachEstimator(ApproachConfig(**overrides, horizon_y=hz, stop_line_y=ground_row(sm, cam["z"], cam["fov"], cam["pitch"], W, H),
                                                             focal_px=f_px, camera_height_m=cam["z"], image_height_px=H), (W, H))
                        for sm in a.stop_m}
                tg, zg, _ = gt_series(c)
                cls = EV_CLS.get(c["ev"])
                frames = [json.loads(line) for line in open(jf[:-5] + ".jsonl")]
                # The main EV: the track of its class seen in most frames.
                cnt = Counter(o["track_id"] for fr in frames for o in fr["objects"] if o["cls"] == cls)
                if not cnt:
                    continue
                tid = cnt.most_common(1)[0][0]
                zt = np.interp(np.arange(len(frames)) / FPS, tg, zg)
                for i, fr in enumerate(frames):
                    t = i / FPS
                    o = next((o for o in fr["objects"] if o["track_id"] == tid), None)
                    if o is None or o.get("truncated"):
                        continue
                    x0, y0, x1, y1 = o["xyxy_norm"]
                    if undist and kx:
                        u, v = lens.dst_to_src(np.array([x0, x1]), np.array([y0, y1]), kx, W / H)
                        x0, x1, y0, y1 = float(u[0]), float(u[1]), float(v[0]), float(v[1])
                    bh = (y1 - y0) * H
                    if jit:
                        n = rng.normal(0, jit * bh, 4)
                        box = [x0 * W + n[0], y0 * H + n[1], x1 * W + n[2], y1 * H + n[3]]
                    else:
                        box = [x0 * W, y0 * H, x1 * W, y1 * H]
                    sts = {sm: e.update(t, {0: box})[0] for sm, e in ests.items()}
                    st = sts[a.stop_m[0]]
                    if st.direction == "unknown":
                        continue
                    k = np.searchsorted(tg, t)
                    lo, hi = max(0, k - 1), min(len(tg) - 1, k + 1)
                    if hi == lo:
                        continue
                    rate = (zg[hi] - zg[lo]) / (tg[hi] - tg[lo])
                    gt_dir = "approaching" if rate < -a.rate_mps else "receding" if rate > a.rate_mps else "not_in_depth"
                    pd = st.direction if st.direction in ("approaching", "receding") else "not_in_depth"
                    conf[(gt_dir, pd)] += 1
                    per_scn[c["scenario"]][(gt_dir == "approaching", pd == "approaching")] += 1
                    for sm, s2 in sts.items():
                        if s2.direction != "approaching" or s2.eta_s is None or zt[i] <= sm:
                            continue
                        after = np.nonzero(zt[i:] <= sm)[0]
                        if len(after):
                            eta_rows[sm].append((after[0] / FPS, s2.eta_s, c["scenario"], s2.speed_mps, -rate))
            labels = ["approaching", "receding", "not_in_depth"]
            n = sum(conf.values())
            acc = sum(conf[(l, l)] for l in labels) / max(n, 1)
            tp = conf[("approaching", "approaching")]
            fp = sum(conf[(g, "approaching")] for g in labels if g != "approaching")
            fn = sum(conf[("approaching", p)] for p in labels if p != "approaching")
            res = dict(frames=n, accuracy_3class=round(acc, 4),
                       approaching_precision=round(tp / max(tp + fp, 1), 4), approaching_recall=round(tp / max(tp + fn, 1), 4),
                       confusion={f"{g}->{p}": conf[(g, p)] for g in labels for p in labels},
                       per_scenario_binary_acc={s: round((v[(True, True)] + v[(False, False)]) / max(sum(v.values()), 1), 3)
                                                for s, v in sorted(per_scn.items())})
            for sm, rows in eta_rows.items():
                if not rows:
                    continue
                g = np.array([r[0] for r in rows])
                e = np.array([r[1] for r in rows])
                err = e - g
                bins = {}
                for lo, hi in ((0, 2), (2, 4), (4, 8)):
                    m = (g >= lo) & (g < hi)
                    if m.any():
                        bins[f"{lo}-{hi}s"] = dict(n=int(m.sum()), mae_s=round(float(np.abs(err[m]).mean()), 3),
                                                   median_abs_s=round(float(np.median(np.abs(err[m]))), 3),
                                                   bias_s=round(float(err[m].mean()), 3),
                                                   median_rel=round(float(np.median(np.abs(err[m]) / np.maximum(g[m], 0.3))), 3))
                sp = np.array([(r[3], r[4]) for r in rows if r[3] is not None], float)
                res[f"eta_stop{sm:g}m"] = dict(n=len(rows), mae_s=round(float(np.abs(err).mean()), 3),
                                              median_abs_s=round(float(np.median(np.abs(err))), 3), bias_s=round(float(err.mean()), 3),
                                              p90_abs_s=round(float(np.percentile(np.abs(err), 90)), 3), by_gt_eta=bins,
                                              speed_median_abs_err_mps=None if not len(sp) else round(float(np.median(np.abs(sp[:, 0] - sp[:, 1]))), 2))
            results[key] = res
            print(key, json.dumps({k: v for k, v in res.items() if k != "confusion"}), flush=True)
    (a.out / f"approach_eval{a.tag}.json").write_text(json.dumps(dict(overrides=overrides, results=results), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
