"""Train the ResNet18-D/CBAM embedding student with clean-teacher DINOv2 distillation.

Loss = CE (label smoothing, class weights; optional multi-prototype sub-center head)
     + triplet (batch-hard, cosine distance)
     + distillation (cosine to frozen DINOv2 CLS on clean, undegraded 224x224 crops)
     + attention consistency (CBAM spatial map vs. OpenCV flash mask).

Feeding the teacher clean high-resolution crops while degrading the student
input (blur, rain, night gamma, JPEG compression) trains the student to recover
clean representations from low-quality road video crops.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ev_pipeline.flash import FlashAnalyzer
from ev_pipeline.labels import CIVILIAN, VEHICLE_TYPES
from ev_pipeline.models.student import INPUT_SIZE, StudentNet
from training.common import binary_metrics, letterbox, macro_f1, robust_augment, to_tensor

TEACHER_SIZE = 224
ATT_GRID = INPUT_SIZE // 16


class CropDataset(Dataset):
    """Vehicle crops with clean teacher view, degraded student view and flash attention target."""

    def __init__(self, root: Path, rows: list[dict], train: bool) -> None:
        """Store the crop rows; ``train`` enables asymmetric student augmentation."""
        self.root, self.rows, self.train = root, rows, train
        self.flash = FlashAnalyzer()

    def __len__(self) -> int:
        """Return the number of crops."""
        return len(self.rows)

    def __getitem__(self, index: int):
        """Return ``(student_img, teacher_img, label, att_target, att_valid)``."""
        row = self.rows[index]
        clean = cv2.imread(str(self.root / row["path"]))
        rng = random.Random()
        if self.train and rng.random() < 0.5:
            clean = cv2.flip(clean, 1)

        # Flash attention target and teacher input are computed from the clean crop
        # before blur, rain or JPEG compression corrupts beacon colours and details.
        _, mask = self.flash.analyze(clean)
        teacher_boxed, _ = letterbox(clean, TEACHER_SIZE)
        teacher = to_tensor(teacher_boxed)

        img = clean
        if self.train:
            # Horizontal flip was already applied symmetrically above; apply photometric/crop noise.
            img = robust_augment(clean, rng)
        boxed, _ = letterbox(img, INPUT_SIZE)
        target = torch.zeros(1, ATT_GRID, ATT_GRID)
        valid = 0.0
        if mask.any():
            mask_full = cv2.resize(mask.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            boxed_mask, _ = letterbox(mask_full, INPUT_SIZE, value=0)
            grid = cv2.resize(boxed_mask, (ATT_GRID, ATT_GRID), interpolation=cv2.INTER_AREA)
            target = torch.from_numpy(np.clip(grid * 6.0, 0, 1)).unsqueeze(0).float()
            valid = 1.0
        student = to_tensor(boxed)
        return student, teacher, int(row["label"]), target, valid


def batch_hard_triplet(emb: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    """Batch-hard triplet loss on L2-normalised embeddings (cosine distance)."""
    dist = 1.0 - emb @ emb.t()
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos = (dist * (same & ~eye)).amax(dim=1)
    neg = dist.masked_fill(same, float("inf")).amin(dim=1)
    valid = (same & ~eye).any(dim=1) & torch.isfinite(neg)
    if not valid.any():
        return emb.sum() * 0.0
    return F.relu(pos - neg + margin)[valid].mean()


def load_rows(path: Path) -> dict[str, list[dict]]:
    """Read ``crops.csv`` grouped by split."""
    rows: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["split"]].append(row)
    return rows


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Return classification metrics of the student on a loader."""
    model.eval()
    preds, labels = [], []
    use_amp = device.type == "cuda"
    for student, _, label, _, _ in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(student.to(device, non_blocking=True))
        preds.append(out["logits"].float().argmax(1).cpu())
        labels.append(label)
    y_pred, y_true = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    f1, per_class = macro_f1(y_true, y_pred, len(VEHICLE_TYPES))
    em = binary_metrics(y_true != CIVILIAN, y_pred != CIVILIAN)
    return {"accuracy": float((y_pred == y_true).mean()), "macro_f1": f1, "per_class_f1": per_class, "emergency_vs_civilian": em}


def main() -> None:
    """Parse arguments and run training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backbone", default="resnet18d")
    parser.add_argument("--teacher", default="vit_base_patch14_dinov2.lvd142m")
    parser.add_argument("--subcenters", type=int, default=3, help="prototypes per class in the cosine head (1 = linear)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--adv-epochs", type=int, default=3, help="final epochs with FGSM adversarial fine-tuning")
    parser.add_argument("--adv-eps", type=float, default=2.0 / 255.0)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--w-triplet", type=float, default=1.0)
    parser.add_argument("--w-distill", type=float, default=1.0)
    parser.add_argument("--w-att", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    rows = load_rows(args.crops / "crops.csv")
    counts = Counter(int(r["label"]) for r in rows["train"])
    print("train class counts", dict(sorted(counts.items())))
    sample_w = [1.0 / math.sqrt(counts[int(r["label"])]) for r in rows["train"]]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)
    train_dl = DataLoader(
        CropDataset(args.crops, rows["train"], True),
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=use_amp,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    valid_dl = DataLoader(CropDataset(args.crops, rows["valid"], False), batch_size=256, num_workers=args.workers, pin_memory=use_amp)
    eff = np.array([math.sqrt(max(1, counts[c])) for c in range(len(VEHICLE_TYPES))])
    class_w = torch.tensor(eff.sum() / (len(eff) * eff), dtype=torch.float32, device=device)

    teacher = timm.create_model(args.teacher, pretrained=True, num_classes=0, img_size=TEACHER_SIZE).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model = StudentNet(args.backbone, teacher_dim=teacher.num_features, subcenters=args.subcenters).to(device)
    ema = ModelEmaV3(model, decay=0.998)
    backbone_params = list(model.backbone.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": backbone_params, "lr": args.lr * 0.3}, {"params": other, "lr": args.lr}], weight_decay=0.05)
    total_epochs = args.epochs + args.adv_epochs
    steps = total_epochs * len(train_dl)
    warm = len(train_dl)
    base_lrs = [g["lr"] for g in opt.param_groups]

    def set_lr(step: int) -> None:
        f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * max(f, 0.01)

    best, history, step = -1.0, [], 0
    for epoch in range(total_epochs):
        adversarial = epoch >= args.epochs
        model.train()
        t0, agg = time.time(), Counter()
        for student, teacher_in, labels, att_t, att_v in train_dl:
            set_lr(step)
            student, teacher_in = student.to(device, non_blocking=True), teacher_in.to(device, non_blocking=True)
            labels, att_t, att_v = labels.to(device), att_t.to(device), att_v.to(device).float()
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                t_emb = F.normalize(teacher(teacher_in).float(), dim=1)
            if adversarial:
                student = student.clone().requires_grad_(True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    adv_loss = F.cross_entropy(model(student)["logits"].float(), labels)
                (grad,) = torch.autograd.grad(adv_loss, student)
                eps = args.adv_eps / 0.226
                half = len(student) // 2
                student = student.detach()
                student[:half] = student[:half] + eps * grad[:half].sign()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(student)
            logits, emb = out["logits"].float(), out["embedding"].float()
            l_ce = F.cross_entropy(logits, labels, weight=class_w, label_smoothing=0.1)
            l_tri = batch_hard_triplet(emb, labels, margin=0.3)
            l_dist = (1.0 - F.cosine_similarity(out["distill"].float(), t_emb, dim=1)).mean()
            sel = (att_v > 0) & (labels != CIVILIAN)
            if sel.any():
                l_att = F.binary_cross_entropy_with_logits(out["attention"].float()[sel], att_t[sel])
            else:
                l_att = logits.sum() * 0.0
            loss = l_ce + args.w_triplet * l_tri + args.w_distill * l_dist + args.w_att * l_att
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ema.update(model)
            step += 1
            agg.update({"loss": loss.item(), "ce": l_ce.item(), "tri": l_tri.item(), "dist": l_dist.item(), "att": l_att.item(), "n": 1})
        metrics = evaluate(ema.module, valid_dl, device)
        n = agg.pop("n")
        entry = {"epoch": epoch, "adv": adversarial, "time_s": round(time.time() - t0, 1), **{k: round(v / n, 4) for k, v in agg.items()}, "valid": metrics}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        meta = {"state_dict": ema.module.state_dict(), "backbone": args.backbone, "teacher_dim": teacher.num_features, "subcenters": args.subcenters, "epoch": epoch}
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            torch.save({**meta, "valid": metrics}, args.out / "student_best.pt")
        torch.save(meta, args.out / "student_last.pt")
    (args.out / "student_history.json").write_text(json.dumps(history, indent=1))
    print("best valid macro F1", best)


if __name__ == "__main__":
    main()
