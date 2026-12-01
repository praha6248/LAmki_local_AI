"""Self-supervised pretraining of the ``tcn2d`` light stream on unlabelled windows (b5).

The light stream of :class:`~ev_pipeline.models.temporal.TemporalTwoStreamTCN`
(``light_proj``, ``light_blocks``, ``light_att`` and, with ``--band``,
``band_proj``) is pretrained without light labels on every window of the
chosen splits (labels are ignored), with two pretext tasks:

* **order**: is the window in its true temporal order, or were its valid
  samples shuffled / reversed? (3 classes). Flicker of a beacon has a regular
  on/off rhythm that a shuffle destroys, while static or slowly changing
  vehicles are hard to tell apart, so the task forces the stream to model
  temporal structure rather than appearance;
* **next grid**: predict the standardised current-frame flicker grid of the
  last valid sample from the window with that sample masked out.

The resulting checkpoint is loaded by ``train_temporal --init`` (matching
tensors only), and the model is then fine-tuned with the usual recipe.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ev_pipeline.flicker import GRID_DIM, NUM_GRID_FEATURES
from ev_pipeline.models.student import EMBED_DIM
from ev_pipeline.models.temporal import build_temporal
from training.build_sequences import SOURCE_IDS


def light_context(model, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Pooled light-stream context ``(B, width)`` (same path as the light head in ``forward``)."""
    x_norm = model.normalize(x, m)
    h = model.light_proj(model._dynamic_features(x, x_norm, m))
    for block in model.light_blocks:
        h = h + block(h)
    ctx, _ = model.light_att(h.transpose(1, 2), m)
    if model.band:
        mm = (m >= 0.5).to(x_norm.dtype)
        sig = x_norm[..., model.embed_dim :] * mm.unsqueeze(-1)
        if model.grid_dim:
            sig = torch.cat([sig, model._intra(x, mm)], dim=-1)
        ctx = ctx + model.band_proj(model._band_features(sig, mm))
    return ctx


def permute_windows(x: torch.Tensor, m: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    """Reorder the samples of each window: 0 = keep, 1 = shuffle valid samples, 2 = reverse valid samples."""
    out = x.clone()
    for i in torch.where(kind > 0)[0].tolist():
        idx = torch.where(m[i] > 0.5)[0]
        if len(idx) < 2:
            continue
        src = idx[torch.randperm(len(idx), device=x.device)] if kind[i] == 1 else idx.flip(0)
        out[i, idx] = x[i, src]
    return out


def main() -> None:
    """Pretrain the light stream and save a checkpoint usable as ``train_temporal --init``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seq", type=Path, required=True, help="build_sequences output (train.npz ...)")
    parser.add_argument("--splits", nargs="+", default=["train"], help="splits whose windows are used without labels")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="more .npz window files (e.g. CARLA windows)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--band", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    xs, ms = [], []
    for f in [args.seq / f"{s}.npz" for s in args.splits] + list(args.extra):
        z = np.load(f)
        keep = z["src"] != SOURCE_IDS["still"] if "src" in z.files else np.ones(len(z["m"]), bool)
        xs.append(z["x"][keep])
        ms.append(z["m"][keep])
    x_all = np.concatenate(xs)
    m_all = np.concatenate(ms).astype(np.float32)
    in_dim, win = int(x_all.shape[2]), int(x_all.shape[1])
    if in_dim - EMBED_DIM - NUM_GRID_FEATURES not in (6, 12):
        raise SystemExit("pretraining needs flicker-grid features")
    print(f"{len(x_all)} unlabelled windows, in_dim {in_dim}", flush=True)

    model = build_temporal("tcn2d", in_dim=in_dim, width=args.width, grid_dim=NUM_GRID_FEATURES, band=args.band, window=win).to(device)
    flat = x_all[m_all > 0].astype(np.float32)
    model.set_normalization(torch.from_numpy(flat.mean(0)), torch.from_numpy(flat.std(0)))
    order_head = nn.Sequential(nn.Linear(args.width, args.width), nn.GELU(), nn.Linear(args.width, 3)).to(device)
    grid_head = nn.Sequential(nn.Linear(args.width, args.width), nn.GELU(), nn.Linear(args.width, GRID_DIM)).to(device)
    params = [p for n, p in model.named_parameters() if n.startswith(("light_", "band_proj"))]
    params += list(order_head.parameters()) + list(grid_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    X = torch.from_numpy(x_all).to(device)
    M = torch.from_numpy(m_all).to(device)
    g0 = in_dim - NUM_GRID_FEATURES
    history = []
    steps = max(1, len(X) // args.batch)
    total = args.epochs * steps
    step = 0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(X), device=device)
        acc, mse = [], []
        for b in range(steps):
            lr = args.lr * 0.5 * (1 + np.cos(np.pi * step / total))
            for g in opt.param_groups:
                g["lr"] = lr
            idx = perm[b * args.batch : (b + 1) * args.batch]
            xb, mb = X[idx].float(), M[idx]
            xb = xb + torch.randn_like(xb) * 0.01
            kind = torch.randint(0, 3, (len(idx),), device=device)
            ctx_o = light_context(model, permute_windows(xb, mb, kind), mb)
            loss_o = F.cross_entropy(order_head(ctx_o), kind)
            # next grid: hide the last valid sample (windows are right aligned, the last slot is the newest one)
            last = mb[:, -1] > 0.5
            mh = mb.clone()
            mh[:, -1] = 0
            target = ((xb[:, -1, g0 : g0 + GRID_DIM] - model.feat_mean[g0 : g0 + GRID_DIM]) / model.feat_std[g0 : g0 + GRID_DIM])
            pred = grid_head(light_context(model, xb * mh.unsqueeze(-1), mh))
            loss_g = (F.smooth_l1_loss(pred, target, reduction="none").mean(1) * last).sum() / last.sum().clamp_min(1)
            loss = loss_o + loss_g
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            step += 1
            acc.append(float((order_head(ctx_o).argmax(1) == kind).float().mean()))
            mse.append(float(loss_g))
        history.append({"epoch": epoch, "order_acc": float(np.mean(acc)), "grid_loss": float(np.mean(mse)), "time_s": round(time.time() - t0, 1)})
        print(json.dumps(history[-1]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "tcn2d", "width": args.width, "in_dim": in_dim, "window": win, "embed_dim": EMBED_DIM,
                "grid_dim": NUM_GRID_FEATURES, "band": bool(args.band), "state_dict": model.state_dict(),
                "pretext": history}, args.out)


if __name__ == "__main__":
    main()
