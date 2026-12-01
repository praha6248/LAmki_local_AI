"""Compile all evaluation JSON files from ``reports/`` into ``reports/SUMMARY.md``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ev_pipeline.labels import VEHICLE_TYPES


def _load(path: Path) -> dict:
    """Load a JSON file or return an empty dict."""
    return json.loads(path.read_text()) if path.exists() else {}


def _f(x, digits: int = 3) -> str:
    """Format a number or a missing value."""
    if x is None:
        return "—"
    return f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def main() -> None:
    """Write the markdown summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    r = args.reports
    lines = ["# Comparison of all methods", "", "All numbers on the **test** split; models fitted on train, epochs / hyper-parameters / thresholds chosen on valid.", ""]

    e2e = _load(r / "e2e.json")
    if e2e:
        lines += [
            "## 1. End-to-end on test videos (full OpenVINO pipeline, CPU)",
            "",
            "Positive clips: long test clips with active lights; negative clips: test intersection videos (ordinary traffic).",
            "",
            "| Method | Threshold | Clip recall | Neg. clips with false alarm | False alarm events / min | Median time to alarm [s] | Localisation recall (IoU≥0.3) |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, v in e2e.items():
            lines.append(
                f"| {name} | {_f(v['threshold'], 2)} | {v['clip_recall'] * v['n_pos']:.0f}/{v['n_pos']} ({v['clip_recall']:.0%}) | "
                f"{v['clip_false_alarm_rate'] * v['n_neg']:.0f}/{v['n_neg']} | {_f(v['false_alarm_events_per_min'], 2)} | "
                f"{_f(v['median_time_to_alarm_s'], 2)} | {_f(v['localisation_recall_iou30'], 2)} |"
            )
        lines.append("")

    bench = _load(r / "benchmark_cpu.json")
    if bench:
        clips = list(next(iter(bench.values())).keys())
        head = " | ".join(f"{bench[next(iter(bench))][c]['resolution']} ({Path(c).stem})" for c in clips)
        lines += ["## 2. Throughput (Intel i5-14400F, OpenVINO CPU, idle machine)", "", f"| Method | {head} |", "|---|" + "---|" * len(clips)]
        for name, per in bench.items():
            lines.append(f"| {name} | " + " | ".join(f"{per[c]['fps_median']:.1f} FPS" for c in clips) + " |")
        lines.append("")

    off = _load(r / "compare_offline.json")
    if off:
        lines += [
            "## 3. Decision model on shared decision points (offline, test)",
            "",
            "Same tracks, frames and labels for every model; target = emergency vehicle **and** lights active.",
            "",
            "| Model | F1 | Precision | Recall | ROC AUC | FPR intersections | FPR other vehicles in emergency clips |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, v in off.items():
            t = v["test_tuned"]
            lines.append(f"| {name} | {_f(t['f1'])} | {_f(t['precision'])} | {_f(t['recall'])} | {_f(t['auc'])} | {_f(t['fpr_intersection'], 4)} | {_f(t['fpr_unmatched'], 4)} |")
        lines.append("")

    temp = _load(r / "temporal_report.json")
    if temp:
        lines += ["## 4. Variant A temporal models (16-frame windows, test)", "", "| Model | Params | Decision F1 | Decision AUC | Light F1 | Type macro-F1 | CPU latency [ms] |", "|---|---|---|---|---|---|---|"]
        for name, v in temp.items():
            t = v["test"]
            lines.append(
                f"| {name.upper()} + attention | {v['params']:,} | {_f(t['decision_video']['f1'])} | {_f(t['decision_video']['auc'])} | "
                f"{_f(t['light_video']['f1'])} | {_f(t['type_video']['macro_f1'])} | {_f(v['cpu_latency_ms_torch_1thread'], 2)} |"
            )
        lines.append("")

    stu, probe = _load(r / "student_crops.json"), _load(r / "probe_dinov2_base.json")
    if stu:
        lines += ["## 5. Embedding network on vehicle crops (5 types)", "", "| Model | Split | Accuracy | Macro-F1 | Emergency vs civilian F1 | " + " | ".join(VEHICLE_TYPES) + " |", "|---|---|---|---|---|" + "---|" * len(VEHICLE_TYPES)]
        for name, rep in (("Student ResNet18-D + CBAM (INT8-ready)", stu), ("Linear probe on frozen DINOv2-B (teacher)", probe)):
            for split in ("valid", "test"):
                v = rep.get(split)
                if v:
                    lines.append(f"| {name} | {split} | {_f(v['accuracy'])} | {_f(v['macro_f1'])} | {_f(v['emergency_vs_civilian']['f1'])} | " + " | ".join(_f(x, 2) for x in v["per_class_f1"]) + " |")
        lines.append("")

    lamp = _load(r / "lamp_detector.json")
    if lamp:
        lines += ["## 6. Light-bar detector (YOLO11n fine-tuned on Roboflow lamps)", "", f"Test mAP50 {lamp['map50']:.3f}, mAP50-95 {lamp['map50_95']:.3f}; fires on only {lamp['video_full_frame_hit_rate_valid_active']:.0%} of frames of active valid videos (domain gap), so the flicker mask remains the fallback.", ""]
    (r / "SUMMARY.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
