"""Linear-probe baseline: frozen DINOv2 features + logistic regression on the crop dataset.

Shows how much of the teacher's knowledge the distilled student retains.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from ev_pipeline.labels import CIVILIAN, VEHICLE_TYPES
from training.build_cascade import Dino
from training.common import binary_metrics, macro_f1


def main() -> None:
    """Extract features, fit the probe on train and report valid/test metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dino = Dino(args.model, torch.device("cuda"))
    with open(args.crops / "crops.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    feats = {}
    for split in ("train", "valid", "test"):
        sel = [r for r in rows if r["split"] == split]
        x = np.concatenate([dino([cv2.imread(str(args.crops / r["path"])) for r in sel[i : i + 512]]) for i in range(0, len(sel), 512)])
        feats[split] = (x, np.array([int(r["label"]) for r in sel]))
    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(*feats["train"])
    report = {}
    for split in ("valid", "test"):
        x, y = feats[split]
        p = clf.predict(x)
        f1, per = macro_f1(y, p, len(VEHICLE_TYPES))
        report[split] = {"accuracy": float((p == y).mean()), "macro_f1": f1, "per_class_f1": per, "emergency_vs_civilian": binary_metrics(y != CIVILIAN, p != CIVILIAN)}
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
