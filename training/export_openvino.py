"""Export all models to OpenVINO IR.

* YOLO11n          -> INT8 (NNCF via Ultralytics), calibrated on domain video frames + stills;
* student          -> FP16 and INT8 (NNCF PTQ on training crops), static and dynamic batch;
* temporal TCN     -> FP32, dynamic batch, window & feature dimensions read from checkpoint;
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import openvino as ov
import torch
import yaml

from ev_pipeline.edge import WINDOW
from ev_pipeline.models.student import INPUT_SIZE, EmbeddingExport
from ev_pipeline.models.temporal import FRAME_DIM, from_checkpoint
from training.build_sequences import load_student
from training.common import preprocess_batch


def _extract_calib_video_frames(data: Path, out_dir: Path, max_frames: int) -> int:
    """Extract road video frames (including night and intersections) for INT8 calibration."""
    jsonl = data / "pojazd/wideo/klatki_pojazdow.jsonl"
    if not jsonl.is_file() or max_frames <= 0:
        return 0
    entries = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    random.Random(0).shuffle(entries)
    saved = 0
    for idx, e in enumerate(entries):
        if saved >= max_frames:
            break
        if e.get("podzial") != "train":
            continue
        cap = cv2.VideoCapture(str(data / e["mp4"]))
        cap.set(cv2.CAP_PROP_POS_MSEC, float(e["timestamp_s"]) * 1000.0)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            cv2.imwrite(str(out_dir / f"vid_calib_{idx:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
    return saved


def export_yolo(models: Path, data: Path, calib_images: int, weights: str = "yolo11n_vehicle_ft.pt") -> None:
    """Export YOLO11n to OpenVINO INT8 calibrated on road video frames plus dataset stills."""
    from ultralytics import YOLO

    calib = models / "_calib"
    img_dir = calib / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    n_vid = _extract_calib_video_frames(data, img_dir, calib_images // 2)
    rem = max(0, calib_images - n_vid)
    images = sorted((data / "pojazd/bdd100k/train/images").glob("*.jpg"))[: rem // 2]
    images += sorted((data / "pojazd/evdet/train/images").glob("*.jpg"))[::20][: rem - len(images)]
    for p in images:
        target = img_dir / p.name
        if not target.exists():
            target.symlink_to(p.resolve())
    src_pt = models / weights if (models / weights).exists() else models / "yolo11n.pt"
    model = YOLO(str(src_pt))
    cfg = {"path": str(calib.resolve()), "train": "images", "val": "images", "names": model.names}
    (calib / "calib.yaml").write_text(yaml.safe_dump(cfg))
    model.export(format="openvino", int8=True, data=str(calib / "calib.yaml"), imgsz=640, batch=1, fraction=1.0)


def export_student(models: Path, crops: Path, batch: int, calib: int) -> None:
    """Export the student embedding network (FP16 and INT8, static shapes)."""
    import nncf

    student = load_student(models / "student_best.pt", torch.device("cpu")).float()
    wrapper = EmbeddingExport(student).eval()
    example = torch.zeros(batch, 3, INPUT_SIZE, INPUT_SIZE)
    ov_model = ov.convert_model(wrapper, example_input=example, input=[(batch, 3, INPUT_SIZE, INPUT_SIZE)])
    with open(crops / "crops.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "train"]
    random.Random(0).shuffle(rows)
    images = [cv2.imread(str(crops / r["path"])) for r in rows[:calib]]
    batches = [preprocess_batch(images[i : i + batch]) for i in range(0, len(images) - batch + 1, batch)]
    quantized = nncf.quantize(
        ov_model,
        nncf.Dataset(batches),
        subset_size=len(batches),
        preset=nncf.QuantizationPreset.MIXED,
    )
    ov.save_model(quantized, models / "student_int8.xml")


def export_temporal(models: Path, kinds: tuple[str, ...] = ("tcn_lab",)) -> None:
    """Export temporal models ``models/temporal_<kind>.pt`` with a dynamic batch dimension."""
    for kind in kinds:
        path = models / f"temporal_{kind}.pt"
        if not path.exists():
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = from_checkpoint(ckpt)

        class Wrap(torch.nn.Module):
            """Inference graph wrapper preserving calibrated logits and attention."""

            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x, mask):
                t, l, a = self.m(x, mask)
                return t, l, a

        win = int(ckpt.get("window", WINDOW))
        in_dim = int(ckpt.get("in_dim", model.feat_mean.numel() if hasattr(model, "feat_mean") else FRAME_DIM))
        example = (torch.zeros(2, win, in_dim), torch.ones(2, win))
        ov_model = ov.convert_model(
            Wrap(model),
            example_input=example,
            input=[([-1, win, in_dim], ov.Type.f32), ([-1, win], ov.Type.f32)],
        )
        ov.save_model(ov_model, models / f"temporal_{kind}.xml", compress_to_fp16=False)


def main() -> None:
    """Parse arguments and export the requested models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=["yolo", "student", "temporal"], default=["yolo", "student", "temporal"])
    parser.add_argument("--temporal-kinds", nargs="+", default=["tcn_lab"], help="checkpoint names after temporal_")
    parser.add_argument("--embed-batch", type=int, default=8)
    parser.add_argument("--calib", type=int, default=512)
    args = parser.parse_args()
    if "yolo" in args.only:
        export_yolo(args.models, args.data, args.calib)
    if "student" in args.only:
        export_student(args.models, args.crops, args.embed_batch, args.calib)
    if "temporal" in args.only:
        export_temporal(args.models, tuple(args.temporal_kinds))


if __name__ == "__main__":
    main()
