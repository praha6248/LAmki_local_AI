"""Evaluate the trained student on the crop dataset (valid and test splits)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training.build_sequences import load_student
from training.train_student import CropDataset, evaluate, load_rows


def main() -> None:
    """Parse arguments and write crop-level metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--student", type=Path, default=Path("models/student_best.pt"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_student(args.student, device)
    rows = load_rows(args.crops / "crops.csv")
    report = {s: evaluate(model, DataLoader(CropDataset(args.crops, rows[s], False), batch_size=128, num_workers=4), device) for s in ("valid", "test")}
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
