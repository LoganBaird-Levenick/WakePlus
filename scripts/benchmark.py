#!/usr/bin/env python3
"""Benchmark WakePlus vs OpenWakeWord on identical wav phrase directories.

Protocol (Picovoice-style): positives = per-phrase wav dirs; negatives =
continuous wav files (LibriSpeech test-clean concatenation, DiPCo, ...).
Reports peak-prob hit rate per phrase for WakePlus, and — if openwakeword
is installed — the same for its models where a matching .onnx exists.
This script never fabricates a comparison: missing engines are reported
as skipped.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def wakeplus_peaks(checkpoint, config, pos_dir, device="cpu"):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import torch
    import yaml
    from wakeplus.data import read_wav16
    from wakeplus.eval import peak_prob, predict_probs
    from wakeplus.export import load_checkpoint
    from wakeplus.model import build_logmel
    cfg = yaml.safe_load(Path(config).read_text()) if config else None
    model, cfg, _ = load_checkpoint(checkpoint, device=device, cfg=cfg)
    logmel = build_logmel(cfg)
    out = {}
    for wav in sorted(Path(pos_dir).glob("*.wav")):
        probs = predict_probs(model, logmel, read_wav16(wav), device)
        out[wav.name] = peak_prob(probs)
    return out


def openwakeword_peaks(model_path, pos_dir):
    try:
        from openwakeword.model import Model
    except ImportError:
        return None
    m = Model(wakeword_models=[str(model_path)], inference_framework="onnx")
    out = {}
    for wav in sorted(Path(pos_dir).glob("*.wav")):
        # reuse openWakeWord's clip API via its feature pipeline
        from wakeplus.data import read_wav16
        import numpy as np
        audio = (read_wav16(wav) * 32767).astype(np.int16)
        preds = m.predict_clips(audio[None, :])
        name = list(preds.keys())[0] if isinstance(preds, dict) else "model"
        seq = np.asarray(preds[name] if isinstance(preds, dict) else preds)
        out[wav.name] = float(seq.max()) if seq.size else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="configs/wakeplus_edge.yaml")
    ap.add_argument("--positives", required=True, help="wav dir for ONE phrase")
    ap.add_argument("--oww-model", default=None, help="openWakeWord .onnx to compare (optional)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--output", default="benchmark.json")
    args = ap.parse_args()

    wp = wakeplus_peaks(args.checkpoint, args.config, args.positives)
    report = {
        "n": len(wp),
        "wakeplus_hit_rate": float(np.mean([v >= args.threshold for v in wp.values()])) if wp else None,
        "wakeplus_mean_peak": float(np.mean(list(wp.values()))) if wp else None,
    }
    if args.oww_model:
        ow = openwakeword_peaks(args.oww_model, args.positives)
        if ow is None:
            report["openwakeword"] = "skipped: openwakeword not installed (pip install openwakeword)"
        else:
            report["openwakeword_hit_rate_at_same_threshold"] = float(
                np.mean([v >= args.threshold for v in ow.values()]))
            report["openwakeword_mean_peak"] = float(np.mean(list(ow.values())))
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
