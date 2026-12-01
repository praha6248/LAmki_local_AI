"""Export all models to OpenVINO IR in models/. Run ONCE (needs internet); afterwards everything is offline.

    uv run python tools/export_ov.py                                   # YOLO26s + CLIP + DINOv2
    uv run python tools/export_ov.py --only yolo --yolo yolo11n --int8  # extra: small INT8 detector
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
sys.path.insert(0, str(ROOT))

# zero-shot prompts: (class, text). Classes must come from appearance.CLASSES
PROMPTS = [
    ("police", "a photo of a police car"),
    ("police", "a police vehicle with a light bar on the roof"),
    ("police", "a police van"),
    ("fire_truck", "a photo of a fire truck"),
    ("fire_truck", "a red fire engine"),
    ("ambulance", "a photo of an ambulance"),
    ("ambulance", "an emergency medical ambulance van"),
    ("civilian", "a photo of a car"),
    ("civilian", "a photo of a truck"),
    ("civilian", "a photo of a bus"),
    ("civilian", "a photo of a delivery van"),
    ("civilian", "a photo of a taxi"),
    ("civilian", "a photo of a tow truck"),
    ("civilian", "a photo of a pickup truck"),
]


def export_yolo(name="yolo26s", int8=False):
    """FP16 by default; int8=True -> NNCF quantization (calibrated on coco8, downloaded automatically)."""
    from ultralytics import YOLO
    out = MODELS / f"{name}_openvino_model"
    m = YOLO(f"{name}.pt")
    kw = dict(quantize=8, data="coco8.yaml") if int8 else dict(quantize=16)
    p = Path(m.export(format="openvino", imgsz=640, **kw))
    if out.exists():
        shutil.rmtree(out)
    shutil.move(str(p), str(out))
    print(f"[yolo] -> {out}")


def export_clip(hf_id="openai/clip-vit-base-patch32", model=None, processor=None):
    import openvino as ov
    import torch
    from transformers import CLIPModel, CLIPTokenizer

    from src.evd.appearance import CLASSES

    model = model or CLIPModel.from_pretrained(hf_id).eval()

    class Vision(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            v = self.m.vision_model(pixel_values=pixel_values).pooler_output
            return self.m.visual_projection(v)

    with torch.no_grad():
        ovm = ov.convert_model(Vision(model).eval(), example_input=torch.zeros(1, 3, 224, 224))
    out = MODELS / "clip_vision_ov"
    out.mkdir(parents=True, exist_ok=True)
    ov.save_model(ovm, str(out / "model.xml"))

    tok = processor or CLIPTokenizer.from_pretrained(hf_id)
    texts = [p for _, p in PROMPTS]
    with torch.no_grad():
        t = tok(texts, padding=True, return_tensors="pt")
        out_t = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output
        e = model.text_projection(out_t).numpy()
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    cls = np.array([CLASSES.index(c) for c, _ in PROMPTS])
    np.savez(MODELS / "clip_text_embeds.npz", embeds=e.astype(np.float32), classes=cls, prompts=np.array(texts))
    print(f"[clip] -> {out}/model.xml + clip_text_embeds.npz ({len(texts)} prompts)")


def export_dinov2(hf_id="facebook/dinov2-small", model=None):
    import openvino as ov
    import torch
    from transformers import AutoModel

    model = model or AutoModel.from_pretrained(hf_id).eval()

    class Emb(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).pooler_output  # CLS token after LayerNorm, 384-d

    with torch.no_grad():
        ovm = ov.convert_model(Emb(model).eval(), example_input=torch.zeros(1, 3, 224, 224))
    out = MODELS / "dinov2_small_ov"
    out.mkdir(parents=True, exist_ok=True)
    ov.save_model(ovm, str(out / "model.xml"))
    print(f"[dinov2] -> {out}/model.xml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["yolo", "clip", "dinov2"])
    ap.add_argument("--yolo", default="yolo26s", help="e.g. yolo26s, yolo26n, yolo11n, yolo11s")
    ap.add_argument("--int8", action="store_true", help="INT8 YOLO (faster on iGPU/NPU, slightly lower accuracy)")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    if "yolo" in a.only:
        export_yolo(a.yolo, a.int8)
    if "clip" in a.only:
        export_clip()
    if "dinov2" in a.only:
        export_dinov2()
