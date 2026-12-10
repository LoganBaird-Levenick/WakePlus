"""Evaluation: DET curve, FRR at fixed FA/h, per-phrase scorecard.

Protocol follows OpenWakeWord/Picovoice practice but reports the stricter
operating points used by recent KWS papers (0.05 FA/h), because 1 FA/h is
saturated on clean benchmarks. ``false_activations`` counts *events*
(rising edges with refractory), not frames — FA/h must be events per hour
of continuous audio.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_manifest, read_wav16
from .features import LogMel
from .inference import activations_from_probs
from .model import WakePlusModel


@torch.no_grad()
def predict_probs(model: torch.nn.Module, logmel: LogMel, wav: np.ndarray,
                  device: str = "cpu", batch_frames: int = 512) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        mel = logmel(torch.from_numpy(np.asarray(wav, dtype=np.float32))[None, :].to(device))
        probs = []
        # model is causal & fully convolutional in time: chunking with no
        # overlap would change border frames, so run the whole clip (clips
        # here are seconds-to-minutes; long-form eval should window outside)
        logits = model(mel)
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()
    return probs


def peak_prob(probs: np.ndarray, smoothing: int = 5) -> float:
    if len(probs) == 0:
        return 0.0
    from .inference import smooth_probs
    return float(smooth_probs(probs, smoothing).max())


def det_table(pos_peaks: np.ndarray, neg_probs_list: list[tuple[np.ndarray, float]],
              thresholds: np.ndarray, hop_sec: float, smoothing: int = 5,
              refractory_sec: float = 1.0) -> list[dict]:
    """neg_probs_list: [(probs, duration_sec), ...] continuous negatives."""
    total_hours = sum(d for _, d in neg_probs_list) / 3600.0
    rows = []
    for thr in thresholds:
        n_fa = 0
        for probs, _ in neg_probs_list:
            n_fa += len(activations_from_probs(probs, hop_sec, float(thr),
                                               refractory_sec, smoothing))
        far = n_fa / total_hours if total_hours > 0 else float("inf")
        frr = float(np.mean(pos_peaks < thr)) if len(pos_peaks) else 1.0
        rows.append({"threshold": float(thr), "frr": frr,
                     "false_accepts_per_hour": float(far), "n_fa": int(n_fa),
                     "neg_hours": float(total_hours)})
    return rows


def frr_at_fa(rows: list[dict], far_target: float) -> dict:
    eligible = [r for r in rows if r["false_accepts_per_hour"] <= far_target]
    if not eligible:
        return {"threshold": None, "frr": 1.0, "false_accepts_per_hour": None}
    return min(eligible, key=lambda r: r["frr"])


@torch.no_grad()
def evaluate(model, logmel, pos_clips, neg_clips, device="cpu",
             thresholds=None, smoothing=5, refractory_sec=1.0) -> dict:
    thresholds = np.linspace(0.05, 0.95, 19) if thresholds is None else np.asarray(thresholds)
    hop_sec = logmel.hop / logmel.sr
    pos_peaks, by_text = [], {}
    for c in pos_clips:
        wav = read_wav16(c.path)
        probs = predict_probs(model, logmel, wav, device)
        pk = peak_prob(probs, smoothing)
        pos_peaks.append(pk)
        by_text.setdefault(c.text or c.path, []).append(pk)
    neg_probs = []
    for c in neg_clips:
        wav = read_wav16(c.path)
        probs = predict_probs(model, logmel, wav, device)
        neg_probs.append((probs, len(wav) / logmel.sr))
    rows = det_table(np.array(pos_peaks), neg_probs, thresholds, hop_sec, smoothing, refractory_sec)
    out = {
        "n_pos": len(pos_peaks), "n_neg_clips": len(neg_clips),
        "neg_hours": rows[0]["neg_hours"] if rows else 0.0,
        "det": rows,
        "frr_at_far_per_hour": {str(t): frr_at_fa(rows, t) for t in (0.05, 0.5, 1.0, 3.0)},
        "per_phrase_peak_mean": {k: float(np.mean(v)) for k, v in sorted(by_text.items())},
        "per_phrase_n": {k: len(v) for k, v in sorted(by_text.items())},
    }
    return out


def main():
    ap = argparse.ArgumentParser(description="WakePlus DET evaluation")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--positives", required=True, help="manifest CSV (label=1)")
    ap.add_argument("--negatives", required=True, help="manifest CSV (label=0, continuous clips)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--output", default="metrics.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = {}
    if args.config:
        import yaml
        cfg = yaml.safe_load(Path(args.config).read_text())
    from .model import build_logmel, build_model
    model = build_model(cfg) if cfg else WakePlusModel()
    logmel = build_logmel(cfg) if cfg else LogMel()
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)  # own checkpoints only
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.to(args.device).eval()

    ev_cfg = cfg.get("eval", {}) if cfg else {}
    metrics = evaluate(model, logmel, load_manifest(args.positives),
                       load_manifest(args.negatives), device=args.device,
                       smoothing=int(ev_cfg.get("smoothing_frames", 5)),
                       refractory_sec=float(ev_cfg.get("refractory_sec", 1.0)))
    Path(args.output).write_text(json.dumps(metrics, indent=2))
    det_csv = Path(args.output).with_suffix(".det.csv")
    with open(det_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics["det"][0].keys()) if metrics["det"] else ["threshold"])
        w.writeheader()
        w.writerows(metrics["det"])
    print(json.dumps(metrics["frr_at_far_per_hour"], indent=2))
    print(f"wrote {args.output} and {det_csv}")


if __name__ == "__main__":
    main()
