"""Train and compare the temporal decision models of variant A (TwoStreamTCN ``tcn2`` and TCN).

Input windows come from :mod:`training.build_sequences`. Improvements over the
initial baseline:

* Disentangled ``tcn2`` (:class:`~ev_pipeline.models.temporal.TemporalTwoStreamTCN`)
  keeps vehicle appearance out of the light head.
* Pairwise freeze-ranking loss contrasts each flashing emergency window against
  its own frozen (static) counterpart in the same step, directly suppressing
  frozen-window false positives.
* Random prefix masking teaches calibrated early scores on newly started tracks
  (4..W samples), reducing time-to-first-alarm.
* Optional post-hoc temperature scaling on ``valid`` calibrates ``type`` and
  ``light`` logits before OpenVINO export.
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

from ev_pipeline.flicker import NUM_GRID_FEATURES
from ev_pipeline.labels import CIVILIAN, IGNORE, VEHICLE_TYPES
from ev_pipeline.models.student import EMBED_DIM
from ev_pipeline.models.temporal import build_temporal, from_checkpoint
from training.build_sequences import SOURCE_IDS
from training.common import binary_metrics, macro_f1


def build_temporal_from(path: Path, device: torch.device) -> torch.nn.Module:
    """Load a saved temporal checkpoint (used for hard-negative mining and eval)."""
    return from_checkpoint(torch.load(path, map_location="cpu", weights_only=False)).to(device).eval()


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
    return {
        "type_prob": pt,
        "light_prob": pl,
        "score": (1.0 - pt[:, CIVILIAN]) * pl,
        "frozen_score": frozen_scores(model, d, device),
    }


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
        res["light_on_emergency_tracks"] = {
            "windows": int(em.sum()),
            "recall": float((pred["light_prob"][em & (d["light"] == 1)] >= threshold).mean())
            if (em & (d["light"] == 1)).any()
            else None,
        }
    target, valid = decision_targets(d)
    sel = valid & video
    res["decision_video"] = binary_metrics(target[sel], pred["score"][sel] >= threshold)
    res["decision_video"]["auc"] = auc(target[sel], pred["score"][sel])
    best = max(
        ((binary_metrics(target[sel], pred["score"][sel] >= t)["f1"], t) for t in np.arange(0.05, 0.96, 0.025)),
        default=(0.0, 0.5),
    )
    res["decision_video"]["f1_best"], res["decision_video"]["thr_best"] = float(best[0]), float(best[1])
    if "frozen_score" in pred and len(pred["frozen_score"]):
        res["frozen_fpr"] = float((pred["frozen_score"] >= threshold).mean())
        res["frozen_fpr_at_best"] = float((pred["frozen_score"] >= best[1]).mean())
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


def freeze(x: torch.Tensor, m: torch.Tensor, embed_dim: int = EMBED_DIM, grid_dim: int = 0) -> torch.Tensor:
    """Replace every window by one of its valid frames repeated over the valid positions.

    The appearance stays, the temporal flicker disappears: such a window shows
    an emergency vehicle whose lights are *not* flashing. With a flicker grid
    (``grid_dim`` trailing features) the previous-frame grid is set to the
    current one, so the intra-frame change vanishes as well.
    """
    probs = m / m.sum(1, keepdim=True).clamp_min(1)
    pick = torch.multinomial(probs.clamp_min(1e-8), 1).squeeze(1)
    frame = x[torch.arange(len(x), device=x.device), pick]
    out = frame[:, None, :].expand_as(x).clone()
    out[..., :embed_dim] += torch.randn_like(out[..., :embed_dim]) * 0.01
    out[..., embed_dim:] *= 1.0 + torch.randn_like(out[..., embed_dim:]) * 0.03
    if grid_dim:
        half = grid_dim // 2
        d = out.shape[-1]
        out[..., d - half :] = out[..., d - grid_dim : d - half]
    return out * (m[..., None] > 0)


@torch.no_grad()
def frozen_scores(model: torch.nn.Module, d: dict[str, np.ndarray], device: torch.device) -> np.ndarray:
    """Decision scores of frozen copies of the light-positive emergency video windows."""
    sel = (d["src"] != SOURCE_IDS["still"]) & (d["type"] >= 0) & (d["type"] != CIVILIAN) & (d["light"] == 1)
    if not sel.any():
        return np.zeros(0)
    torch.manual_seed(0)
    x = torch.from_numpy(d["x"][sel].astype(np.float32)).to(device)
    m = torch.from_numpy(d["m"][sel]).to(device)
    model.eval()
    tl, ll, _ = model(freeze(x, m, grid_dim=getattr(model, "grid_dim", 0)), m)
    return ((1.0 - torch.softmax(tl, 1)[:, CIVILIAN]) * torch.sigmoid(ll)).cpu().numpy()


def augment(
    x: torch.Tensor,
    m: torch.Tensor,
    emb_drop: float = 0.0,
    min_prefix: int = 0,
    embed_dim: int = EMBED_DIM,
    grid_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random frame dropout, short-track prefix masking, embedding dropout and feature noise.

    The previous-frame grid gets the same noise as the current grid, so the
    noise does not create a fake intra-frame flicker.
    """
    b, win, dim = x.shape
    if min_prefix > 0 and min_prefix < win:
        # Mask left prefix on 25 % of windows to imitate freshly born runtime tracks.
        apply_pref = torch.rand(b, device=x.device) < 0.25
        if apply_pref.any():
            keep_len = torch.randint(min_prefix, win + 1, (b,), device=x.device)
            slots = torch.arange(win, device=x.device).unsqueeze(0)
            pref_mask = (slots >= (win - keep_len.unsqueeze(1))).float()
            m = torch.where(apply_pref.unsqueeze(1), m * pref_mask, m)

    drop = (torch.rand_like(m) < 0.15) & (m > 0)
    m = m * (~drop).float()
    few = m.sum(1) < 4
    if few.any():
        m[few] = torch.maximum(m[few], (torch.rand_like(m[few]) < 0.5).float())
    noise = torch.randn_like(x) * 0.01
    if grid_dim:
        half = grid_dim // 2
        noise[..., dim - half :] = noise[..., dim - grid_dim : dim - half]
    x = x + noise
    if emb_drop > 0 and dim > embed_dim:
        keep = (torch.rand(b, 1, embed_dim, device=x.device) >= emb_drop).float()
        x = torch.cat([x[..., :embed_dim] * keep, x[..., embed_dim:]], dim=-1)
    return x * (m.unsqueeze(-1) > 0), m


def build_pairs(train: dict[str, np.ndarray], max_per_key: int = 4, seed: int = 0) -> np.ndarray:
    """``(P, 2)`` index pairs ``(flashing, not flashing)`` of windows of the same real track and end frame."""
    if "pair" not in train:
        return np.zeros((0, 2), np.int64)
    rng = np.random.default_rng(seed)
    key, light, typ = train["pair"], train["light"], train["type"]
    em = (typ >= 0) & (typ != CIVILIAN)
    groups: dict[int, list[int]] = {}
    for i in np.where((key >= 0) & em & (light != IGNORE))[0]:
        groups.setdefault(int(key[i]), []).append(int(i))
    pairs = []
    for idx in groups.values():
        pos = [i for i in idx if light[i] == 1]
        neg = [i for i in idx if light[i] == 0]
        cand = [(a, b) for a in pos for b in neg]
        if len(cand) > max_per_key:
            cand = [cand[j] for j in rng.choice(len(cand), max_per_key, replace=False)]
        pairs += cand
    return np.array(pairs, np.int64).reshape(-1, 2)


def calibrate_temperatures(model: torch.nn.Module, valid: dict[str, np.ndarray], device: torch.device) -> tuple[float, float]:
    """Fit post-hoc temperatures ``(T_type, T_light)`` by NLL grid search on valid video windows."""
    model.eval()
    model.set_temperature(1.0, 1.0)
    video = valid["src"] != SOURCE_IDS["still"]
    with torch.no_grad():
        x = torch.from_numpy(valid["x"][video].astype(np.float32)).to(device)
        m = torch.from_numpy(valid["m"][video]).to(device)
        tl, ll, _ = model(x, m)
    yt = torch.from_numpy(valid["type"][video]).long().to(device)
    yl = torch.from_numpy(valid["light"][video]).long().to(device)

    best_tt, best_tl = 1.0, 1.0
    t_sel = yt >= 0
    if t_sel.any():
        best_nll = float("inf")
        for cand in np.linspace(0.4, 3.0, 53):
            nll = float(F.cross_entropy(tl[t_sel] / float(cand), yt[t_sel]).item())
            if nll < best_nll:
                best_nll, best_tt = nll, float(cand)
    l_sel = yl != IGNORE
    if l_sel.any():
        best_nll = float("inf")
        y_bin = (yl[l_sel] == 1).float()
        for cand in np.linspace(0.4, 3.0, 53):
            nll = float(F.binary_cross_entropy_with_logits(ll[l_sel] / float(cand), y_bin).item())
            if nll < best_nll:
                best_nll, best_tl = nll, float(cand)
    model.set_temperature(best_tt, best_tl)
    return round(best_tt, 4), round(best_tl, 4)


def train_one(kind: str, train: dict, valid: dict, args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, list]:
    """Train one temporal model and return the best EMA model and the history."""
    torch.manual_seed(args.seed)
    x = train["x"].astype(np.float32)
    m = train["m"]
    in_dim = int(x.shape[2])
    kw: dict = {"in_dim": in_dim}
    if kind in ("tcn", "tcn2", "tcn2d"):
        kw["width"] = args.width
        if args.grid_dim:
            kw["grid_dim"] = args.grid_dim
        if args.band and kind in ("tcn2", "tcn2d"):
            kw["band"] = True
            kw["window"] = int(x.shape[1])
    else:
        kw["hidden"] = args.width // 2
    model = build_temporal(kind, **kw).to(device)
    flat = x[m > 0]
    model.set_normalization(torch.from_numpy(flat.mean(0)), torch.from_numpy(flat.std(0)))
    if args.init:
        init = torch.load(args.init, map_location="cpu", weights_only=False)["state_dict"]
        own = model.state_dict()
        take = {k: v for k, v in init.items() if k.startswith(("light_", "band_proj", "dft_")) and k in own and own[k].shape == v.shape}
        model.load_state_dict(take, strict=False)
        print(kind, f"initialised {len(take)} light-stream tensors from {args.init}", flush=True)
    ema = ModelEmaV3(model, decay=0.995)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(x)
    src = train["src"]
    w_src = np.zeros(n)
    for s in np.unique(src):
        w_src[src == s] = 1.0 / (src == s).sum()
    w_src[src == SOURCE_IDS["carla"]] *= args.carla_share   # synthetic windows: smaller share than a real source
    if "paired_aug" in SOURCE_IDS:
        w_src[src == SOURCE_IDS["paired_aug"]] *= args.paired_share
    pos = train["light"] == 1
    w_src[pos] *= 3.0
    em_off = (train["type"] >= 0) & (train["type"] != CIVILIAN) & (train["light"] == 0)
    w_src[em_off] *= 3.0
    if args.hard_neg_model:
        target, valid_t = decision_targets(train)
        ref = build_temporal_from(args.hard_neg_model, device)
        if ref.feat_mean.numel() == in_dim:
            ref_score = predict(ref, train, device)["score"]
            hard = valid_t & ~target & (ref_score >= args.hard_neg_thr)
            w_src[hard] *= args.hard_neg_boost
            print(kind, f"hard negatives: {int(hard.sum())} windows boosted x{args.hard_neg_boost}", flush=True)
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
    pairs = build_pairs(train) if args.pair_aug_weight > 0 else np.zeros((0, 2), np.int64)
    if len(pairs):
        print(kind, f"paired ranking: {len(pairs)} (flashing, not flashing) pairs", flush=True)
    PAIRS = torch.from_numpy(pairs).to(device)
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
            xb, mb = augment(X[idx], M[idx].clone(), args.emb_drop, min_prefix=args.min_prefix, grid_dim=args.grid_dim)
            yt, yl, wb = YT[idx], YL[idx].clone(), W[idx]
            em_active = (yt >= 0) & (yt != CIVILIAN) & (yl == 1)
            xb_pos_orig, mb_pos_orig = (xb[em_active].clone(), mb[em_active].clone()) if em_active.any() else (None, None)

            if args.freeze_neg > 0:
                em = (yt >= 0) & (yt != CIVILIAN) & (torch.rand_like(wb) < args.freeze_neg)
                if em.any():
                    xb[em] = freeze(xb[em], mb[em], grid_dim=args.grid_dim)
                    yl[em] = 0
            tl, ll, _ = model(xb, mb)
            lt = F.cross_entropy(tl, yt.clamp_min(0), weight=cw, reduction="none", label_smoothing=0.05)
            lt = (lt * wb * (yt >= 0)).sum() / ((wb * (yt >= 0)).sum() + 1e-6)
            lmask = (yl != IGNORE).float()
            ll_ = F.binary_cross_entropy_with_logits(ll, yl.clamp_min(0).float(), reduction="none")
            ll_ = (ll_ * wb * lmask).sum() / ((wb * lmask).sum() + 1e-6)
            loss = lt + args.w_light * ll_

            if args.pair_freeze_weight > 0 and xb_pos_orig is not None and len(xb_pos_orig) > 0:
                # Contrastive ranking between real flashing emergency tracks and their frozen copies.
                _, ll_real, _ = model(xb_pos_orig, mb_pos_orig)
                _, ll_frz, _ = model(freeze(xb_pos_orig, mb_pos_orig, grid_dim=args.grid_dim), mb_pos_orig)
                rank_loss = F.softplus(args.pair_freeze_margin - (ll_real - ll_frz)).mean()
                frz_bce = F.binary_cross_entropy_with_logits(ll_frz, torch.zeros_like(ll_frz))
                loss = loss + args.pair_freeze_weight * (rank_loss + 0.5 * frz_bce)

            if len(PAIRS):
                pk = PAIRS[torch.randint(len(PAIRS), (max(8, args.batch // 4),), device=device)]
                both = pk.reshape(-1)
                xp, mp = augment(X[both], M[both].clone(), args.emb_drop, min_prefix=0, grid_dim=args.grid_dim)
                _, llp, _ = model(xp, mp)
                llp = llp.reshape(-1, 2)
                pair_loss = F.softplus(args.pair_freeze_margin - (llp[:, 0] - llp[:, 1])).mean()
                pair_bce = F.binary_cross_entropy_with_logits(llp, torch.tensor([1.0, 0.0], device=device).expand_as(llp))
                loss = loss + args.pair_aug_weight * (pair_loss + 0.5 * pair_bce)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
            step += 1
            losses.append(loss.item())
        metrics = evaluate(predict(ema.module, valid, device), valid)
        dv = metrics["decision_video"]
        frozen_pen = 0.15 * float(metrics.get("frozen_fpr_at_best", 0.0))
        if args.select == "auc":
            score = (dv["auc"] or 0.0) + dv["f1_best"] + 0.5 * metrics.get("type_video", {}).get("macro_f1", 0.0) - frozen_pen
        else:
            score = dv["f1"] + 0.5 * metrics.get("type_video", {}).get("macro_f1", 0.0) - frozen_pen
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "time_s": round(time.time() - t0, 2), "valid": metrics})
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(
                kind,
                epoch,
                f"loss={np.mean(losses):.4f}",
                "dec_f1",
                round(metrics["decision_video"]["f1"], 4),
                "f1_best",
                round(dv["f1_best"], 4),
                "frozen",
                metrics.get("frozen_fpr_at_best"),
                "auc",
                round(dv["auc"] or 0, 4),
                "type_f1",
                round(metrics.get("type_video", {}).get("macro_f1", 0), 4),
                flush=True,
            )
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
    model.load_state_dict(best_state, strict=False)
    if args.calibrate:
        tt, tl_temp = calibrate_temperatures(model, valid, device)
        print(kind, f"calibrated temperatures: T_type={tt}, T_light={tl_temp}", flush=True)
    return model.eval(), history


def cpu_latency(model: torch.nn.Module, window: int = 16, runs: int = 300) -> float:
    """Median single-window CPU latency of the PyTorch model in milliseconds."""
    model = model.cpu().eval()
    x, m = torch.randn(1, window, model.feat_mean.numel()), torch.ones(1, window)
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
    parser.add_argument("--models", nargs="+", choices=["tcn", "tcn2", "tcn2d", "gru"], default=["tcn"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--w-light", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=128, help="TCN channels")
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--emb-drop", type=float, default=0.0, help="per-window dropout of embedding dimensions")
    parser.add_argument("--min-prefix", type=int, default=4, help="minimum valid prefix length during augmentation (0 = off)")
    parser.add_argument("--scheduler", default="cosine", choices=["cosine", "plateau"])
    parser.add_argument("--patience", type=int, default=0, help="early stopping patience in epochs (0 = off)")
    parser.add_argument("--tag", default="", help="suffix of the output files")
    parser.add_argument("--select", default="auc", choices=["auc", "f1"])
    parser.add_argument("--carla-share", type=float, default=0.5,
                        help="sampling share of the CARLA source relative to one real source")
    parser.add_argument("--still-light-ignore", action="store_true", help="do not use emergency stills as light negatives")
    parser.add_argument("--freeze-neg", type=float, default=0.0, help="probability of turning an emergency window into a frozen negative")
    parser.add_argument("--pair-freeze-weight", type=float, default=0.5, help="weight of pairwise real-vs-frozen ranking loss")
    parser.add_argument("--pair-freeze-margin", type=float, default=2.5, help="logit margin for pairwise freeze ranking")
    parser.add_argument("--calibrate", action="store_true", default=True, help="fit post-hoc temperature scaling on valid")
    parser.add_argument("--no-calibrate", dest="calibrate", action="store_false")
    parser.add_argument("--pair-aug-weight", type=float, default=0.0,
                        help="weight of the ranking loss between flashing / non-flashing versions of the same real window (paired_aug)")
    parser.add_argument("--paired-share", type=float, default=0.5, help="sampling share of paired_aug windows relative to one real source")
    parser.add_argument("--no-paired", action="store_true", help="drop paired_aug windows from train (reference runs)")
    parser.add_argument("--init", type=Path, help="pretrained light stream (training/pretrain_flicker.py) to start from")
    parser.add_argument("--grid-dim", type=int, default=-1,
                        help="trailing flicker-grid features (-1 = infer from the feature size, 0 = none)")
    parser.add_argument("--band", action="store_true", help="1-5 Hz band energy branch in the tcn2/tcn2d light stream")
    parser.add_argument("--hard-neg-model", type=Path, help="existing checkpoint used to mine hard negatives in train")
    parser.add_argument("--hard-neg-thr", type=float, default=0.3)
    parser.add_argument("--hard-neg-boost", type=float, default=4.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, valid, test = (load_split(args.seq / f"{s}.npz") for s in ("train", "valid", "test"))
    if args.grid_dim < 0:
        flash_part = int(train["x"].shape[2]) - EMBED_DIM
        args.grid_dim = NUM_GRID_FEATURES if flash_part in (NUM_GRID_FEATURES + 6, NUM_GRID_FEATURES + 12) else 0
    print("grid_dim", args.grid_dim, "band", args.band, flush=True)
    if args.no_paired and "src" in train:
        keep = train["src"] != SOURCE_IDS["paired_aug"]
        train = {k: v[keep] for k, v in train.items()}
    if args.still_light_ignore:
        st = (train["src"] == SOURCE_IDS["still"]) & (train["type"] != CIVILIAN)
        train["light"] = np.where(st, IGNORE, train["light"])
    report = {}
    for kind in args.models:
        model, history = train_one(kind, train, valid, args, device)
        test_metrics = evaluate(predict(model, test, device), test)
        valid_metrics = evaluate(predict(model, valid, device), valid)
        in_dim = int(train["x"].shape[2])
        win = int(train["x"].shape[1])
        ckpt = {
            "kind": kind,
            "width": args.width,
            "window": win,
            "in_dim": in_dim,
            "embed_dim": EMBED_DIM,
            "grid_dim": int(getattr(model, "grid_dim", 0)),
            "band": bool(getattr(model, "band", False)),
            "temp_type": float(model.temp_type.item()),
            "temp_light": float(model.temp_light.item()),
            "state_dict": model.state_dict(),
        }
        torch.save(ckpt, args.out / f"temporal_{kind}{args.tag}.pt")
        report[kind] = {
            "params": sum(p.numel() for p in model.parameters()),
            "window": win,
            "in_dim": in_dim,
            "temp_type": ckpt["temp_type"],
            "temp_light": ckpt["temp_light"],
            "cpu_latency_ms_torch_1thread": cpu_latency(model, win),
            "valid": valid_metrics,
            "test": test_metrics,
        }
        (args.out / f"temporal_{kind}{args.tag}_history.json").write_text(json.dumps(history))
        print(kind, json.dumps(report[kind]["test"]["decision_video"]), flush=True)
    (args.out / f"temporal_report{args.tag}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
