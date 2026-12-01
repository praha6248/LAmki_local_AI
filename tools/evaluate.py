"""Clip-level evaluation on the team dataset (dataset_ujednolicony/wideo/<set>/manifest.csv).

    uv run python tools/evaluate.py --split valid --type-backend clip

Label: rodzaj_lampy_docelowej = emergency -> POSITIVE (police / fire / ambulance with lights on),
       warning -> NEGATIVE (tow trucks, road works, ploughs: amber beacons).
A clip counts as detected when the alert covers >= --min-frac of its frames.
Output: output/eval_<set>_<split>_<backend>/report.csv + summary (precision, recall, F1, FP, time to alert, FPS).
"""
import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evd.config import DEFAULT_DATASET
from src.evd.main import Pipeline, add_common_args, build_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--set", default="dlugie", help="dlugie / krotkie")
    ap.add_argument("--split", default="valid", help="train / valid / test / all")
    ap.add_argument("--limit", type=int, default=0, help="max number of clips (0 = all)")
    ap.add_argument("--min-frac", type=float, default=0.15, help="min. share of alert frames for a detected clip")
    ap.add_argument("--save-videos", type=int, default=0, help="save annotated videos for the first N clips")
    add_common_args(ap)
    a = ap.parse_args()

    ds = Path(a.dataset)
    rows = list(csv.DictReader(open(ds / "wideo" / a.set / "manifest.csv", encoding="utf-8")))
    if a.split != "all":
        rows = [r for r in rows if r["podzial"] == a.split]
    # negatives first, then classes in order, so --limit gives a mixed sample
    rows.sort(key=lambda r: (r["rodzaj_lampy_docelowej"] != "warning", r["klasa"], r["id"]))
    if a.limit:
        rows = rows[:a.limit]

    cfg = build_config(a)
    pipe = Pipeline(cfg)
    out_dir = ROOT / "output" / f"eval_{a.set}_{a.split}_{pipe.classifier.backend}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    t0 = time.perf_counter()
    for i, r in enumerate(rows):
        path = ds / r["plik"]
        if not path.exists():
            print(f"[missing] {path}")
            continue
        st = pipe.process(path, out_dir / "clips", write_video=i < a.save_videos, verbose=False)
        positive = r["rodzaj_lampy_docelowej"] == "emergency"
        detected = st["alert_frac"] >= a.min_frac
        results.append({
            "id": r["id"], "klasa": r["klasa"], "kraj": r["kraj"], "positive": int(positive),
            "detected": int(detected), "alert_frac": round(st["alert_frac"], 3),
            "first_alert_s": "" if st["first_alert_s"] is None else round(st["first_alert_s"], 2),
            "fps": round(st["fps"], 1), "frames": st["frames"], "plik": r["plik"],
        })
        mark = "OK " if detected == positive else ("FP!" if detected else "FN ")
        print(f"[{i + 1}/{len(rows)}] {mark} {r['id']} {r['klasa']:<24} {r['kraj']} "
              f"alert={st['alert_frac']:.0%} first={results[-1]['first_alert_s']}s fps={st['fps']:.1f}",
              flush=True)

    if not results:
        sys.exit("No clips")
    with open(out_dir / "report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    tp = sum(1 for x in results if x["positive"] and x["detected"])
    fn = sum(1 for x in results if x["positive"] and not x["detected"])
    fp = sum(1 for x in results if not x["positive"] and x["detected"])
    tn = sum(1 for x in results if not x["positive"] and not x["detected"])
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    firsts = [x["first_alert_s"] for x in results if x["positive"] and x["detected"] and x["first_alert_s"] != ""]
    frames = sum(x["frames"] for x in results)

    by_cls = defaultdict(lambda: [0, 0])
    for x in results:
        by_cls[x["klasa"]][0] += x["detected"]
        by_cls[x["klasa"]][1] += 1

    print("\n==== SUMMARY ====")
    print(f"type backend: {pipe.classifier.backend} | clips: {len(results)} | time: {time.perf_counter() - t0:.0f}s")
    print(f"TP={tp} FN={fn} FP={fp} TN={tn}  precision={prec:.2f} recall={rec:.2f} F1={f1:.2f}")
    print(f"negatives with a false alert: {fp}/{fp + tn}")
    if firsts:
        firsts.sort()
        print(f"time to first alert (detected positives): median {firsts[len(firsts) // 2]:.2f}s")
    print(f"average FPS: {sum(x['fps'] * x['frames'] for x in results) / max(frames, 1):.1f}")
    print("detections per class:")
    for k, (d, n) in sorted(by_cls.items()):
        print(f"  {k:<26} {d}/{n}")
    print(f"report: {out_dir / 'report.csv'}")


if __name__ == "__main__":
    main()
