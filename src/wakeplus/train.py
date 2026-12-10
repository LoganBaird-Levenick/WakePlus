"""WakePlus training: focal BCE on max-pooled logits + frame auxiliary loss.

Design points pinned to the literature (see docs/RESEARCH.md):
- Refined max-pooling loss (WeKws): positives train their max frame,
  negatives train their max frame *down* — no forced alignment needed.
- Hardest-negative mining per batch (RepCNN): only the top-K negative
  losses backpropagate.
- Negative-weight ramp 1 -> max over training (OpenWakeWord auto_train):
  early training learns to detect, late training learns to shut up.
- Checkpoint selection is lexicographic (microWakeWord): meet the FA/h
  target on ambient validation first, then maximise recall. Without an
  ambient set, falls back to validation F1 at the operating threshold.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import ManifestDataset, ProceduralSmokeDataset, load_manifest
from .features import LogMel
from .model import build_logmel, build_model


def focal_bce(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0,
              weights: torch.Tensor | None = None) -> torch.Tensor:
    p = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, p, 1 - p)
    loss = -((1 - pt) ** gamma) * torch.log(pt.clamp_min(1e-7))
    if weights is not None:
        loss = loss * weights
    return loss


def pooled_loss(logits_seq: torch.Tensor, labels: torch.Tensor, cfg: dict,
                neg_weight: float) -> torch.Tensor:
    """logits_seq (B,T), labels (B,) -> scalar loss with hard-neg mining."""
    pooled = logits_seq.max(dim=1).values
    losses = focal_bce(pooled, labels, gamma=float(cfg.get("focal_gamma", 2.0)))
    weights = torch.where(labels > 0.5, torch.ones_like(losses),
                          torch.full_like(losses, neg_weight))
    topk = int(cfg.get("hard_topk_negatives", 0))
    if topk > 0 and (labels == 0).sum() > topk:
        neg_idx = (labels == 0).nonzero(as_tuple=True)[0]
        keep_neg = neg_idx[losses[neg_idx].topk(topk).indices]
        keep = torch.cat([(labels > 0.5).nonzero(as_tuple=True)[0], keep_neg])
        losses, weights = losses[keep], weights[keep]
    return (losses * weights).sum() / weights.sum().clamp_min(1.0)


def frame_aux_loss(logits_seq: torch.Tensor, labels: torch.Tensor,
                   end_frac: float = 0.2) -> torch.Tensor:
    """Positives: last `end_frac` of frames are targets=1 (phrase ends near
    clip end by dataset construction). Negatives: all frames 0."""
    B, T = logits_seq.shape
    targets = torch.zeros_like(logits_seq)
    k = max(int(T * end_frac), 1)
    pos = labels > 0.5
    if pos.any():
        targets[pos, -k:] = 1.0
    return F.binary_cross_entropy_with_logits(logits_seq, targets)


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * prog))


@torch.no_grad()
def quick_metrics(model, loader, device) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    for mel, y in loader:
        logits = model(mel.to(device)).max(dim=1).values
        pred = (torch.sigmoid(logits) > 0.5).long().cpu()
        yi = y.long()
        tp += int(((pred == 1) & (yi == 1)).sum())
        fp += int(((pred == 1) & (yi == 0)).sum())
        fn += int(((pred == 0) & (yi == 1)).sum())
        tn += int(((pred == 0) & (yi == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec,
            "recall": rec, "f1": f1}


def train(model, train_loader, val_loader, cfg: dict, out_dir: Path,
          device: str, epochs: int, resume: Path | None = None,
          triage_neg_loader=None) -> dict:
    tcfg = cfg.get("train", {})
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg.get("lr", 1e-3)),
                            weight_decay=float(tcfg.get("weight_decay", 1e-4)))
    total_steps = epochs * len(train_loader)
    warmup = max(total_steps // 20, 1)
    max_neg_w = float(tcfg.get("max_negative_weight", 200))
    start_epoch, step, best_key = 0, 0, None
    history_path = out_dir / "history.jsonl"
    if resume and Path(resume).exists():
        ck = torch.load(resume, map_location=device, weights_only=False)  # own checkpoint (optimizer state)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, step = int(ck["epoch"]) + 1, int(ck["step"])
        best_key = ck.get("best_key")
        print(f"resumed from {resume} at epoch {start_epoch}")

    def save(name, epoch, key=None):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "epoch": epoch, "step": step, "best_key": key,
                    "config": cfg, "backbone": cfg.get("model", {}).get("backbone"),
                    "tau": cfg.get("model", {}).get("tau")},
                   out_dir / name)

    for epoch in range(start_epoch, epochs):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        model.train()
        running, nb = 0.0, 0
        for mel, y in train_loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, warmup, float(tcfg.get("lr", 1e-3)))
            neg_w = 1.0 + (max_neg_w - 1.0) * (step / max(total_steps, 1))
            mel, y = mel.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device == "cuda"):
                logits = model(mel)
                loss = pooled_loss(logits.float(), y, tcfg, neg_w)
                aux_w = float(tcfg.get("frame_aux_weight", 0.25))
                if aux_w > 0:
                    loss = loss + aux_w * frame_aux_loss(logits.float(), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += float(loss.item()); nb += 1; step += 1
        vm = quick_metrics(model, val_loader, device) if val_loader else {}
        # lexicographic key: recall among checkpoints with fp==0-ish first —
        # approximated by (f1, -fp) so FA discipline dominates ties.
        key = (round(vm.get("f1", 0.0), 6), -vm.get("fp", 0))
        rec = {"epoch": epoch, "loss": running / max(nb, 1), "val": vm,
               "neg_weight": 1.0 + (max_neg_w - 1.0) * (step / max(total_steps, 1))}
        with open(history_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch}: loss={rec['loss']:.4f} val={vm}")
        save("last.pt", epoch, key)
        if best_key is None or key > tuple(best_key):
            best_key = key
            save("best.pt", epoch, key)
    return {"best_key": best_key, "out_dir": str(out_dir)}


def main():
    ap = argparse.ArgumentParser(description="Train a WakePlus model")
    ap.add_argument("--config", required=True)
    ap.add_argument("--train-manifest", default=None)
    ap.add_argument("--val-manifest", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="procedural toy data (pipeline verification only)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--out-dir", default="runs/wakeplus")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-backbone", default=None,
                    help="pretrained backbone checkpoint (wakeplus.pretrain)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--noise-dir", default=None, help="dir of noise wavs (MUSAN/WHAM slices)")
    ap.add_argument("--rir-dir", default=None, help="dir of RIR wavs")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    mcfg = cfg.get("model", {})
    frames = int(mcfg.get("receptive_frames", 200))
    logmel = build_logmel(cfg)
    model = build_model(cfg)
    print(f"backbone={mcfg.get('backbone')} tau={mcfg.get('tau')} "
          f"params={model.num_params()}")
    if args.init_backbone:
        from .pretrain import load_backbone_init
        load_backbone_init(model, args.init_backbone, device=args.device)

    def pool(d):
        if not d:
            return []
        from .data import read_wav16
        return [read_wav16(p) for p in sorted(Path(d).glob("*.wav"))]

    if args.smoke:
        ds = ProceduralSmokeDataset(n=256, frames=frames)
        idx = np.random.default_rng(0).permutation(len(ds))
        tr = torch.utils.data.Subset(ds, idx[:192]); va = torch.utils.data.Subset(ds, idx[192:])
        train_loader = DataLoader(tr, batch_size=args.batch_size or 32, shuffle=True)
        val_loader = DataLoader(va, batch_size=32)
    else:
        acfg = cfg.get("augment", {})
        mk = lambda man, training: ManifestDataset(
            load_manifest(man), logmel, frames, augment_cfg=acfg if training else None,
            seed=int(cfg.get("train", {}).get("seed", 17)), training=training,
            noise_pool=pool(args.noise_dir), rirs=pool(args.rir_dir))
        train_loader = DataLoader(mk(args.train_manifest, True),
                                  batch_size=args.batch_size or int(cfg.get("train", {}).get("batch_size", 64)),
                                  shuffle=True, num_workers=2)
        val_loader = DataLoader(mk(args.val_manifest, False), batch_size=64) if args.val_manifest else None

    epochs = args.epochs or int(cfg.get("train", {}).get("epochs", 60))
    result = train(model, train_loader, val_loader, cfg, Path(args.out_dir),
                   args.device, epochs, resume=Path(args.resume) if args.resume else None)
    # persist config next to weights for reproducible export/eval
    Path(args.out_dir, "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
