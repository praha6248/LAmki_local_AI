"""Train and compare temporal decision models (TCN vs. GRU, both with attention).

Input windows come from :mod:`training.build_sequences`. The loss is the
sum of the vehicle-type cross-entropy and the light-state BCE; labels equal
to ``IGNORE`` are masked. Random frame dropout imitates occlusions and
tracking gaps, so the attention learns to down-weight missing frames.

The final decision of the system is *emergency vehicle with lights on*:
``score = P(type != civilian) * P(lights active)``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from timm.utils import ModelEmaV3

from ev_pipeline.labels import CIVILIAN, IGNORE, VEHICLE_TYPES
from ev_pipeline.models.temporal import build_temporal
from training.build_sequences import SOURCE_IDS
from training.common import binary_metrics, macro_f1


def load_split(path: Path) -> dict[str, np.ndarray]:
    """Load one split produced by ``build_sequences assemble``."""
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def decision_targets(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(target, valid)`` of the binary 'emergency with lights on' task."""
    t, l = d["type"], d["light"]
    valid = (t == CIVILIAN) | ((t >= 0) & (l != IGNORE))
    target = (t != CIVILIAN) & (l == 1)
    return target, valid


@torch.no_grad()
def predict(model: torch.nn.Module, d: dict[str, np.ndarray], device: torch.device, batch: int = 4096) -> dict[str, np.ndarray]:
    """Run the model over all windows and return probabilities."""
    model.eval()
    types, lights = [], []
    for i in range(0, len(d["type"]), batch):
        x = torch.from_numpy(d["x"][i : i + batch].astype(np.float32)).to(device)
        m = torch.from_numpy(d["m"][i : i + batch]).to(device)
        tl, ll, _ = model(x, m)
        types.append(torch.softmax(tl, 1).cpu().numpy())
        lights.append(torch.sigmoid(ll).cpu().numpy())
    pt, pl = np.concatenate(types), np.concatenate(lights)
    return {"type_prob": pt, "light_prob": pl, "score": (1.0 - pt[:, CIVILIAN]) * pl}


def evaluate(pred: dict[str, np.ndarray], d: dict[str, np.ndarray], threshold: float = 0.5) -> dict:
    """Compute type, light and final decision metrics, split by data source."""
    res: dict = {}
    video = d["src"] != SOURCE_IDS["still"]
    for name, sel in (("video", video), ("still", ~video)):
        known = sel & (d["type"] >= 0)
        if known.sum() == 0:
            continue
        y, p = d["type"][known], pred["type_prob"][known].argmax(1)
        f1, per = macro_f1(y, p, len(VEHICLE_TYPES))
        res[f"type_{name}"] = {"accuracy": float((y == p).mean()), "macro_f1": f1, "per_class_f1": per, "n": int(known.sum())}
    lk = video & (d["light"] != IGNORE)
    if lk.any():
        res["light_video"] = binary_metrics(d["light"][lk] == 1, pred["light_prob"][lk] >= threshold)
        em = lk & (d["type"] != CIVILIAN)
        res["light_on_emergency_tracks"] = {"windows": int(em.sum()), "recall": float((pred["light_prob"][em & (d["light"] == 1)] >= threshold).mean()) if (em & (d["light"] == 1)).any() else None}
    target, valid = decision_targets(d)
    sel = valid & video
    res["decision_video"] = binary_metrics(target[sel], pred["score"][sel] >= threshold)
    res["decision_video"]["auc"] = auc(target[sel], pred["score"][sel])
    # Clip level: a clip is positive when any matched emergency track window is positive.
    return res


def auc(y: np.ndarray, s: np.ndarray) -> float | None:
    """Rank-based ROC AUC."""
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def augment(x: torch.Tensor, m: torch.Tensor, emb_drop: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random frame dropout (occlusion), embedding-dimension dropout and feature noise.

    Embedding dropout keeps the 128 appearance dimensions from dominating the
    six flash features, so the model cannot just memorise vehicle looks.
    """
    drop = (torch.rand_like(m) < 0.15) & (m > 0)
    m = m * (~drop).float()
    # Guarantee at least four valid frames per window.
    few = m.sum(1) < 4
    if few.any():
        m[few] = torch.maximum(m[few], (torch.rand_like(m[few]) < 0.5).float())
    x = x + torch.randn_like(x) * 0.01
    if emb_drop > 0:
        keep = (torch.rand(x.shape[0], 1, x.shape[2] - 6, device=x.device) >= emb_drop).float()
        x = torch.cat([x[..., :-6] * keep, x[..., -6:]], dim=-1)
    return x, m


def train_one(kind: str, train: dict, valid: dict, args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, list]:
    """Train one temporal model and return the best EMA model and the history."""
    torch.manual_seed(args.seed)
    width = {"tcn": {"width": args.width}, "gru": {"hidden": args.width // 2}}[kind]
    model = build_temporal(kind, **width).to(device)
    x = train["x"].astype(np.float32)
    m = train["m"]
    flat = x[m > 0]
    model.set_normalization(torch.from_numpy(flat.mean(0)), torch.from_numpy(flat.std(0)))
    ema = ModelEmaV3(model, decay=0.995)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(x)
    # Each source contributes equally per epoch regardless of its size.
    src = train["src"]
    w_src = np.zeros(n)
    for s in np.unique(src):
        w_src[src == s] = 1.0 / (src == s).sum()
    pos = (train["light"] == 1)
    w_src[pos] *= 3.0  # light-positive windows are rare
    w_src /= w_src.sum()
    steps_per_epoch = max(1, n // args.batch)
    total = args.epochs * steps_per_epoch
    types = train["type"]
    counts = np.bincount(types[types >= 0], minlength=len(VEHICLE_TYPES)).astype(np.float64)
    cw = torch.tensor((counts.sum() / (len(counts) * np.maximum(counts, 1))) ** 0.5, dtype=torch.float32, device=device)
    X, M = torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)
    YT, YL = torch.from_numpy(types).long().to(device), torch.from_numpy(train["light"]).long().to(device)
    W = torch.from_numpy(train["w"]).float().to(device)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3) if args.scheduler == "plateau" else None
    best, best_state, history, step, stale = -1.0, None, [], 0, 0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        idx_all = torch.from_numpy(np.random.choice(n, size=steps_per_epoch * args.batch, p=w_src)).to(device)
        losses = []
        for b in range(steps_per_epoch):
            if plateau is None:
                lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / total))
                for g in opt.param_groups:
                    g["lr"] = lr
            idx = idx_all[b * args.batch : (b + 1) * args.batch]
            xb, mb = augment(X[idx], M[idx].clone(), args.emb_drop)
            tl, ll, _ = model(xb, mb)
            yt, yl, wb = YT[idx], YL[idx], W[idx]
            lt = F.cross_entropy(tl, yt.clamp_min(0), weight=cw, reduction="none", label_smoothing=0.05)
            lt = (lt * wb * (yt >= 0)).sum() / ((wb * (yt >= 0)).sum() + 1e-6)
            lmask = (yl != IGNORE).float()
            ll_ = F.binary_cross_entropy_with_logits(ll, yl.clamp_min(0).float(), reduction="none")
            ll_ = (ll_ * wb * lmask).sum() / ((wb * lmask).sum() + 1e-6)
            loss = lt + args.w_light * ll_
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
            step += 1
            losses.append(loss.item())
        metrics = evaluate(predict(ema.module, valid, device), valid)
        score = metrics["decision_video"]["f1"] + 0.5 * metrics.get("type_video", {}).get("macro_f1", 0.0)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "time_s": round(time.time() - t0, 2), "valid": metrics})
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(kind, epoch, f"loss={np.mean(losses):.4f}", "dec_f1", round(metrics["decision_video"]["f1"], 4), "auc", metrics["decision_video"]["auc"], "type_f1", round(metrics.get("type_video", {}).get("macro_f1", 0), 4), flush=True)
        if plateau is not None:
            plateau.step(score)
        if score > best:
            best, stale = score, 0
            best_state = {k: v.detach().clone() for k, v in ema.module.state_dict().items()}
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                print(kind, f"early stopping at epoch {epoch} (best valid score {best:.4f})", flush=True)
                break
    model.load_state_dict(best_state)
    return model.eval(), history


def cpu_latency(model: torch.nn.Module, runs: int = 300) -> float:
    """Median single-window CPU latency of the PyTorch model in milliseconds."""
    model = model.cpu().eval()
    x, m = torch.randn(1, 16, model.feat_mean.numel()), torch.ones(1, 16)
    torch.set_num_threads(1)
    times = []
    with torch.no_grad():
        for _ in range(30):
            model(x, m)
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x, m)
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main() -> None:
    """Parse arguments, train the requested models and write a comparison report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["tcn", "gru"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--w-light", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=128, help="TCN channels; the GRU uses width/2 hidden units")
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--emb-drop", type=float, default=0.0, help="per-window dropout of embedding dimensions")
    parser.add_argument("--scheduler", default="cosine", choices=["cosine", "plateau"], help="cosine annealing or ReduceLROnPlateau on the validation score")
    parser.add_argument("--patience", type=int, default=0, help="early stopping patience in epochs (0 = off)")
    parser.add_argument("--tag", default="", help="suffix of the output files")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    train, valid, test = (load_split(args.seq / f"{s}.npz") for s in ("train", "valid", "test"))
    report = {}
    for kind in args.models:
        model, history = train_one(kind, train, valid, args, device)
        test_metrics = evaluate(predict(model, test, device), test)
        valid_metrics = evaluate(predict(model, valid, device), valid)
        torch.save({"kind": kind, "width": args.width, "state_dict": model.state_dict()}, args.out / f"temporal_{kind}{args.tag}.pt")
        report[kind] = {
            "params": sum(p.numel() for p in model.parameters()),
            "cpu_latency_ms_torch_1thread": cpu_latency(model),
            "valid": valid_metrics,
            "test": test_metrics,
        }
        (args.out / f"temporal_{kind}{args.tag}_history.json").write_text(json.dumps(history))
        print(kind, json.dumps(report[kind]["test"]["decision_video"]), flush=True)
    (args.out / f"temporal_report{args.tag}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
