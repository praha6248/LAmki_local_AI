"""Fine-tune YOLO11n as a single-class beacon / light-bar detector.

Training data: Roboflow "Emergency vehicles" lamp boxes (5 lamp classes merged
into one). At run time the detector is applied to the crop of a vehicle that
is already classified as an emergency vehicle with active lights, and its
boxes give ``lightbar_box_2d``. The flicker mask remains the fallback.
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
    args = parser.parse_args()
    root = (args.data / "lampa/roboflow").resolve()
    cfg = {"path": str(root), "train": "train/images", "val": "valid/images", "test": "test/images", "names": {0: "lamp"}}
    yaml_path = args.models / "lamp_data.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg))
    model = YOLO(str(args.models / "yolo11n.pt"))
    model.train(
        data=str(yaml_path), single_cls=True, epochs=args.epochs, imgsz=args.imgsz, batch=32, patience=20,
        optimizer="AdamW", lr0=0.002, cos_lr=True, project=str(args.models.resolve() / "runs"), name="lamp", exist_ok=True,
        hsv_h=0.0, verbose=False,
    )
    best = YOLO(str(args.models / "runs/lamp/weights/best.pt"))
    metrics = best.val(data=str(yaml_path), split="test", single_cls=True, imgsz=args.imgsz)
    print("TEST mAP50", metrics.box.map50, "mAP50-95", metrics.box.map)
    best.export(format="openvino", int8=True, data=str(yaml_path), imgsz=args.imgsz)


if __name__ == "__main__":
    main()
