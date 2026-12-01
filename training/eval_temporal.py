"""Evaluate saved temporal checkpoints on one split of a sequence directory (window-independent)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from training.train_temporal import build_temporal_from, evaluate, load_split, predict


def main() -> None:
    """Print decision AUC, best F1, frozen-window FPR and type F1 of each checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=Path, required=True)
    parser.add_argument("--split", default="valid")
    parser.add_argument("ckpts", nargs="+", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_split(args.seq / f"{args.split}.npz")
    for c in args.ckpts:
        m = evaluate(predict(build_temporal_from(c, device), d, device), d)
        dv = m["decision_video"]
        print(json.dumps({"ckpt": c.name, "auc": round(dv["auc"], 4), "f1_best": round(dv["f1_best"], 4), "thr": round(dv["thr_best"], 3),
                          "frozen_fpr_at_best": round(m.get("frozen_fpr_at_best", -1), 4), "type_f1": round(m["type_video"]["macro_f1"], 4)}))


if __name__ == "__main__":
    main()
