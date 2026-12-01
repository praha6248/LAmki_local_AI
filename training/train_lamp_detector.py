"""Fine-tune YOLO11n as a single-class beacon / light-bar detector.

Training data: Roboflow "Emergency vehicles" lamp boxes (5 lamp classes merged
into one). At run time the detector is applied to the crop of a vehicle that
is already classified as an emergency vehicle with active lights, and its
boxes give ``lightbar_box_2d``. The flicker mask remains the fallback.

``--dataset-yaml`` trains on another dataset instead, e.g. the roof-ROI set of
``training/build_lamp_carla.py`` (Roboflow + CARLA ROIs, validated on real ROIs);
such runs go to ``models/runs/<name>`` and are not exported unless ``--export``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def main() -> None:
    """Write the dataset YAML, train, validate on the test split and export to OpenVINO."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="dataset root")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--dataset-yaml", type=Path, help="train on this dataset YAML instead of Roboflow only")
    parser.add_argument("--name", default="lamp", help="run name under models/runs")
    parser.add_argument("--export", action="store_true", help="export to OpenVINO INT8 also with --dataset-yaml")
    args = parser.parse_args()
    if args.dataset_yaml:
        yaml_path = args.dataset_yaml
    else:
        root = (args.data / "lampa/roboflow").resolve()
        cfg = {"path": str(root), "train": "train/images", "val": "valid/images", "test": "test/images", "names": {0: "lamp"}}
        yaml_path = args.models / "lamp_data.yaml"
        yaml_path.write_text(yaml.safe_dump(cfg))
    model = YOLO(str(args.models / "yolo11n.pt"))
    model.train(
        data=str(yaml_path), single_cls=True, epochs=args.epochs, imgsz=args.imgsz, batch=32, patience=20,
        optimizer="AdamW", lr0=0.002, cos_lr=True, project=str(args.models.resolve() / "runs"), name=args.name, exist_ok=True,
        hsv_h=0.0, verbose=False,
    )
    best = YOLO(str(args.models / f"runs/{args.name}/weights/best.pt"))
    for split in ("val", "test"):
        metrics = best.val(data=str(yaml_path), split=split, single_cls=True, imgsz=args.imgsz, plots=False)
        print(split.upper(), "P", metrics.box.mp, "R", metrics.box.mr, "mAP50", metrics.box.map50, "mAP50-95", metrics.box.map)
    if args.dataset_yaml and not args.export:
        return
    best.export(format="openvino", int8=True, data=str(yaml_path), imgsz=args.imgsz)


if __name__ == "__main__":
    main()
