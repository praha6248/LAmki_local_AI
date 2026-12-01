"""Retrain, tune and test variant A with the manual light labels (one unattended run).

Intended to run as the systemd user service ``lamki-quality`` (see
``scripts/systemd/``), started after labelling clips with
``training/label_lights.py``. Steps:

1. assemble 16-frame training windows; manual ``inactive`` clip labels become
   light negatives of the emergency tracks (``training/build_sequences.py``);
2. train a TCN with the E4 recipe (frozen-window negatives + hard negatives);
3. export the candidate to OpenVINO as ``models/temporal_tcn_lab_candidate.xml``;
4. record the current preset (``EdgeConfig``) and the candidate on the valid clips
   and tune threshold / hysteresis for both (inactive clips count as false alarms);
5. evaluate both tuned configurations once on test;
6. write ``reports/runs/<timestamp>/summary.md`` and ``result.json``.

With ``--carla-root`` the synthetic CARLA clips are tracked, featurised and
added to the training windows (``training/build_sequences.py``, source
``carla``, train split only); the candidates are then named
``temporal_tcn_carla_candidate*``. Tuning and selection stay on the real valid
clips. With ``--carla-eval`` every tuned configuration is also run on the CARLA
test clips (``training/evaluate_carla.py``), reported separately.

The run never changes the defaults of the pipeline and never commits: the
summary says which configuration won on valid and how all did on test.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from ev_pipeline.variants import EdgeConfig

log = logging.getLogger("quality_run")
REPO = Path(__file__).resolve().parents[1]
PY = str(REPO / ".venv/bin/python")


def run(cmd: list[str], logfile: Path) -> None:
    """Run one step, append its output to ``logfile`` and fail loudly."""
    log.info("$ %s", " ".join(cmd))
    t0 = time.time()
    with open(logfile, "a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"step failed ({proc.returncode}): {' '.join(cmd)}; see {logfile}")
    log.info("done in %.0f s", time.time() - t0)


def best_params(result: Path) -> tuple[dict, dict]:
    """Top parameter set and its valid metrics from a ``tune_decision search`` result."""
    top = json.loads(result.read_text())[0]
    return top["params"], top["valid"]


def custom_spec(name: str, temporal: str, detector: str, p: dict) -> str:
    """``--custom`` argument of ``training/evaluate_e2e.py``."""
    return f"{name}:{temporal}:{detector}:{p['threshold']:.2f}:{int(p['attack'])}:{int(p['release'])}:{int(p['min_updates'])}"


def fmt(m: dict | None, key: str, pct: bool = False) -> str:
    """Format one metric for the summary table."""
    v = None if m is None else m.get(key)
    if v is None:
        return "—"
    return f"{100 * v:.0f} %" if pct else f"{v:.2f}"


def main() -> None:
    """Run all steps."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("LAMKI_DATA", REPO.parent / "dataset_ujednolicony")))
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("LAMKI_CACHE", REPO.parent / "cache")))
    parser.add_argument("--labels", type=Path, default=REPO / "labels/light_state_long.csv")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--carla-root", type=Path, help="add the synthetic CARLA clips of this dataset to training")
    parser.add_argument("--carla-share", type=float, default=0.5, help="sampling share of CARLA windows (train_temporal)")
    parser.add_argument("--carla-eval", action="store_true", help="also evaluate on the CARLA test clips")
    parser.add_argument("--skip-train", action="store_true", help="only tune and test the existing models")
    parser.add_argument("--smoke", action="store_true", help="1 epoch, 3 valid clips, short test clips: checks the chain only")
    args = parser.parse_args()
    smoke_rec = ["--max-clips", "3", "--max-frames", "120"] if args.smoke else []
    smoke_e2e = ["--max-frames", "45"] if args.smoke else []
    if args.smoke:
        args.epochs = 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M") + ("_smoke" if args.smoke else "")
    work = args.cache / "quality_runs" / stamp
    out = REPO / "reports/runs" / stamp
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    logfile = out / "steps.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "run.log")])
    os.environ.setdefault("OCL_ICD_VENDORS", "/nonexistent")   # OpenVINO GPU plugin breaks on the NVIDIA OpenCL ICD
    os.environ["PYTHONPATH"] = str(REPO)

    lock = open(args.cache / "quality_run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another quality run is in progress")

    n_labels = sum(1 for _ in open(args.labels)) - 1 if args.labels.exists() else 0
    log.info("run %s, %d manual clip labels, work dir %s", stamp, n_labels, work)
    if args.labels.exists():
        shutil.copy(args.labels, out / "labels_used.csv")
    data = str(args.data)
    models = REPO / "models"
    baseline = EdgeConfig(models_dir=models)
    detector = baseline.detector_model
    candidate = "tcn_carla_candidate" if args.carla_root else "tcn_lab_candidate"
    if args.smoke:
        candidate = candidate.replace("_candidate", "_smoke")
    carla_seq, carla_train = [], []
    if args.carla_root:
        carla_tracks, carla_feats = args.cache / "carla_tracks", args.cache / "carla_feats"
        carla_seq = ["--carla-root", str(args.carla_root), "--carla-tracks", str(carla_tracks), "--carla-features", str(carla_feats)]
        carla_train = ["--carla-share", str(args.carla_share)]

    if not args.skip_train:
        seq = work / "seq"
        if args.carla_root:
            run([PY, "-m", "training.extract_tracks", "--carla", "--data", str(args.carla_root), "--out", str(carla_tracks)], logfile)
            run([PY, "-m", "training.build_sequences", "extract", "--data", str(args.carla_root), "--tracks", str(carla_tracks),
                 "--features", str(carla_feats), "--student", "models/student_best.pt"], logfile)
        run([PY, "-m", "training.build_sequences", "assemble", "--data", data, "--tracks", str(args.cache / "tracks"),
             "--features", str(args.cache / "seq_feats"), "--student", "models/student_best.pt", "--crops", str(args.cache / "crops"),
             "--out", str(seq), "--window", "16", "--intersection-keep", "1.0", "--stills", "--still-light-neg", *carla_seq], logfile)
        run([PY, "-m", "training.train_temporal", "--seq", str(seq), "--out", str(work), "--models", "tcn", "tcn2",
             "--epochs", str(args.epochs), "--patience", "12", "--emb-drop", "0.5", "--wd", "0.05", "--still-light-ignore",
             "--freeze-neg", "0.3", "--pair-freeze-weight", "0.5", "--hard-neg-model", f"models/temporal_{baseline.temporal}.pt",
             "--tag", "_lab", *carla_train], logfile)
        shutil.copy(work / "temporal_tcn_lab.pt", models / f"temporal_{candidate}.pt")
        shutil.copy(work / "temporal_tcn2_lab.pt", models / f"temporal_{candidate}_v2.pt")
        run([PY, "-c", "from pathlib import Path; from training.export_openvino import export_temporal; "
             f"export_temporal(Path('models'), ('{candidate}', '{candidate}_v2'))"], logfile)

    candidates = {"current": baseline.temporal}
    prefix = "carla" if args.carla_root else "labels"
    if (models / f"temporal_{candidate}.xml").is_file() and (models / f"temporal_{candidate}.bin").is_file():
        candidates[f"{prefix}_tcn"] = candidate
    if (models / f"temporal_{candidate}_v2.xml").is_file() and (models / f"temporal_{candidate}_v2.bin").is_file():
        candidates[f"{prefix}_tcn2"] = f"{candidate}_v2"
    tuned = {}
    for name, temporal in candidates.items():
        pkl, res = work / f"valid_{name}.pkl", work / f"valid_{name}_tuning.json"
        run([PY, "-m", "training.tune_decision", "record", "--data", data, "--temporal", temporal,
             "--detector-model", detector, "--out", str(pkl), *smoke_rec], logfile)
        run([PY, "-m", "training.tune_decision", "search", "--data", data, "--out", str(pkl), "--result", str(res)], logfile)
        tuned[name] = best_params(res)
        shutil.copy(res, out / res.name)
        log.info("%s valid: %s %s", name, tuned[name][0], tuned[name][1])

    winner = max(tuned, key=lambda n: tuned[n][1]["objective"])
    specs = [custom_spec(n, candidates[n], detector, tuned[n][0]) for n in tuned]
    run([PY, "-m", "training.evaluate_e2e", "--data", data, "--custom", *specs,
         "--out", str(out / "e2e_test.json"), *smoke_e2e], logfile)
    test = json.loads((out / "e2e_test.json").read_text())
    carla_test = {}
    if args.carla_eval and args.carla_root:
        run([PY, "-m", "training.evaluate_carla", "--carla", str(args.carla_root), "--split", "test", "--custom", *specs,
             "--out", str(out / "carla_test.json"), *smoke_e2e], logfile)
        carla_test = json.loads((out / "carla_test.json").read_text())

    result = {"run": stamp, "manual_labels": n_labels, "winner_on_valid": winner,
              "configs": {n: {"temporal": candidates[n], "detector": detector, "params": tuned[n][0],
                              "valid": tuned[n][1], "test": test.get(n),
                              "carla_test": {k: v for k, v in carla_test.get(n, {}).items() if k != "clips"} or None}
                          for n in tuned}}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    rows = []
    for n in tuned:
        v, t = tuned[n][1], test.get(n)
        rows.append(f"| {n}{' (winner on valid)' if n == winner else ''} | {candidates[n]} | {fmt(v, 'clip_recall', True)} | "
                    f"{fmt(v, 'neg_clip_fa', True)} | {fmt(v, 'inactive_fa', True)} | {fmt(t, 'clip_recall', True)} | "
                    f"{fmt(t, 'clip_false_alarm_rate', True)} | {fmt(t, 'alarm_rate_inactive_clips', True)} | "
                    f"{fmt(t, 'false_alarm_events_per_min')} | {fmt(t, 'median_time_to_alarm_s')} |")
    (out / "summary.md").write_text(
        f"# Quality run {stamp}\n\nManual clip labels: {n_labels}. Detector: `{detector}`.\n"
        f"Decision parameters tuned on valid; test evaluated once.\n\n"
        "| Config | Temporal | Valid recall | Valid neg. FA clips | Valid lights-off FA | Test recall | "
        "Test neg. FA clips | Test lights-off FA | Test FA/min | Test time to alarm [s] |\n|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n\n"
        + ("| Config | CARLA test recall (lights on) | CARLA test FA (lights off) | off parked | off driving |\n|---|---|---|---|---|\n"
           + "\n".join(f"| {n} | {fmt(carla_test[n], 'recall_lights_on', True)} | {fmt(carla_test[n], 'false_alarm_rate_lights_off', True)} | "
                        f"{fmt(carla_test[n]['by_group'].get('off_parked'), 'alarm_rate', True)} | "
                        f"{fmt(carla_test[n]['by_group'].get('off_driving'), 'alarm_rate', True)} |" for n in tuned if n in carla_test)
           + "\n\nCARLA numbers are synthetic and are not used for selection.\n\n" if carla_test else "")
        + "Parameters: " + json.dumps({n: tuned[n][0] for n in tuned}) + "\n\n"
        "Nothing was changed in the pipeline defaults (`EdgeConfig` in `ev_pipeline/variants.py`).\n")
    log.info("finished, summary in %s", out / "summary.md")


if __name__ == "__main__":
    main()
