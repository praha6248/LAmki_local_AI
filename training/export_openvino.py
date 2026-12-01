"""Export all models to OpenVINO IR.

* YOLO11n        -> INT8 (NNCF via Ultralytics), calibrated on dataset images;
* student        -> FP16 and INT8 (NNCF PTQ on training crops), static batch;
* temporal TCN/GRU -> FP32, dynamic batch, fixed window (length stored in the checkpoint);
* DINOv2-S       -> FP16 (variant B appearance prior).
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import nncf
import numpy as np
import openvino as ov
import timm
import torch
import yaml

from ev_pipeline.edge import WINDOW
from ev_pipeline.models.student import INPUT_SIZE, EmbeddingExport
from ev_pipeline.models.temporal import FRAME_DIM, from_checkpoint
from training.build_sequences import load_student
from training.common import preprocess_batch


def export_yolo(models: Path, data: Path, calib_images: int) -> None:
    """Export YOLO11n to OpenVINO INT8 with images of the dataset as calibration set."""
    from ultralytics import YOLO

    images = sorted((data / "pojazd/bdd100k/train/images").glob("*.jpg"))[: calib_images // 2]
    images += sorted((data / "pojazd/evdet/train/images").glob("*.jpg"))[:: 20][: calib_images // 2]
    calib = models / "_calib"
    (calib / "images").mkdir(parents=True, exist_ok=True)
    for p in images:
        target = calib / "images" / p.name
        if not target.exists():
            target.symlink_to(p.resolve())
    model = YOLO(str(models / "yolo11n.pt"))
    cfg = {"path": str(calib.resolve()), "train": "images", "val": "images", "names": model.names}
    (calib / "calib.yaml").write_text(yaml.safe_dump(cfg))
    model.export(format="openvino", int8=True, data=str(calib / "calib.yaml"), imgsz=640, batch=1, fraction=1.0)


def export_student(models: Path, crops: Path, batch: int, calib: int) -> None:
    """Export the student embedding network (FP16 and INT8, static shapes)."""
    student = load_student(models / "student_best.pt", torch.device("cpu")).float()
    wrapper = EmbeddingExport(student).eval()
    example = torch.zeros(batch, 3, INPUT_SIZE, INPUT_SIZE)
    ov_model = ov.convert_model(wrapper, example_input=example, input=[(batch, 3, INPUT_SIZE, INPUT_SIZE)])
    ov.save_model(ov_model, models / "student_fp16.xml", compress_to_fp16=True)
    with open(crops / "crops.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "train"]
    random.Random(0).shuffle(rows)
    images = [cv2.imread(str(crops / r["path"])) for r in rows[:calib]]
    batches = [preprocess_batch(images[i : i + batch]) for i in range(0, len(images) - batch + 1, batch)]
    quantized = nncf.quantize(ov_model, nncf.Dataset(batches), subset_size=len(batches), preset=nncf.QuantizationPreset.MIXED)
    ov.save_model(quantized, models / "student_int8.xml")


def export_temporal(models: Path, kinds: tuple[str, ...] = ("tcn", "gru")) -> None:
    """Export temporal models ``models/temporal_<kind>.pt`` with a dynamic batch dimension."""
    for kind in kinds:
        path = models / f"temporal_{kind}.pt"
        if not path.exists():
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = from_checkpoint(ckpt)

        class Wrap(torch.nn.Module):
            """Drop the attention output for the exported graph."""

            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x, mask):
                t, l, a = self.m(x, mask)
                return t, l, a

        win = int(ckpt.get("window", WINDOW))
        example = (torch.zeros(2, win, FRAME_DIM), torch.ones(2, win))
        ov_model = ov.convert_model(Wrap(model), example_input=example, input=[([-1, win, FRAME_DIM], ov.Type.f32), ([-1, win], ov.Type.f32)])
        ov.save_model(ov_model, models / f"temporal_{kind}.xml", compress_to_fp16=False)


def export_dino(models: Path, name: str) -> None:
    """Export the frozen DINOv2-S backbone (CLS output) to FP16 IR."""
    model = timm.create_model(name, pretrained=True, num_classes=0, img_size=224).eval()
    ov_model = ov.convert_model(model, example_input=torch.zeros(1, 3, 224, 224), input=[(1, 3, 224, 224)])
    ov.save_model(ov_model, models / "dinov2_small.xml", compress_to_fp16=True)


def main() -> None:
    """Parse arguments and export the requested models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--only", nargs="+", default=["yolo", "student", "temporal", "dino"])
    parser.add_argument("--temporal-kinds", nargs="+", default=["tcn", "gru"], help="e.g. tcn_w32 for models/temporal_tcn_w32.pt")
    parser.add_argument("--embed-batch", type=int, default=8)
    parser.add_argument("--calib", type=int, default=512)
    parser.add_argument("--dino", default="vit_small_patch14_dinov2.lvd142m")
    args = parser.parse_args()
    if "yolo" in args.only:
        export_yolo(args.models, args.data, args.calib)
    if "student" in args.only:
        export_student(args.models, args.crops, args.embed_batch, args.calib)
    if "temporal" in args.only:
        export_temporal(args.models, tuple(args.temporal_kinds))
    if "dino" in args.only:
        export_dino(args.models, args.dino)


if __name__ == "__main__":
    main()
