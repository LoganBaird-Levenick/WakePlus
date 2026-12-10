"""Export: PyTorch checkpoint -> ONNX (FP32), INT8 ONNX, ESPHome manifest.

The mel-in graph is the canonical export (features computed by the host
runtime / ESPHome preprocessor identically in training and serving). The
wav-in graph bundles LogMel for Edge consumers that prefer raw audio in.
TFLite-Micro conversion for ESP32-S3 lives in scripts/export_tflite.py
(requires TensorFlow; not exercised in the default test suite).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .features import LogMel
from .model import WakePlusModel, WakePlusWaveModel, build_logmel, build_model


def load_checkpoint(path: str | Path, device: str = "cpu", cfg: dict | None = None):
    ck = torch.load(path, map_location=device, weights_only=False)  # own checkpoints only
    state = ck.get("model", ck) if isinstance(ck, dict) else ck
    if cfg is None and isinstance(ck, dict):
        cfg = ck.get("config", {})
    model = build_model(cfg) if cfg else WakePlusModel()
    model.load_state_dict(state)
    model.to(device).eval()
    return model, cfg, ck


def export_onnx(model: torch.nn.Module, out: str | Path, example: torch.Tensor,
                input_names=("mel",), output_names="logits") -> Path:
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    last_in = example.dim() - 1  # mel: (B,F,T)->2 ; wav: (B,N)->1
    torch.onnx.export(model, example, str(out), input_names=list(input_names),
                      output_names=[output_names], opset_version=17,
                      dynamic_axes={input_names[0]: {0: "batch", last_in: "time"},
                                    output_names: {0: "batch", 1: "time"}},
                      dynamo=False)
    return out


def verify_onnx(onnx_path: str | Path, torch_model, example: torch.Tensor,
                input_type: str = "mel") -> dict:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    ort_out = sess.run(None, {name: example.detach().cpu().numpy()})
    with torch.no_grad():
        torch_out = torch_model(example).detach().cpu().numpy()
    diff = float(np.max(np.abs(ort_out[0] - torch_out))) if ort_out[0].size else 0.0
    return {"max_abs_diff": diff, "onnx_shape": list(ort_out[0].shape),
            "torch_shape": list(torch_out.shape)}


def quantize_dynamic_int8(onnx_path: str | Path, out: str | Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(onnx_path), str(out), weight_type=QuantType.QInt8)
    return out


def esphome_manifest(model_file: str, probability_cutoff: float = 0.9,
                     tensor_arena_bytes: int = 32768, wake_word: str = "hey wakeplus",
                     version: int = 1, min_esphome: str = "2024.7") -> dict:
    return {
        "type": "micro",
        "wake_word": wake_word,
        "author": "WakePlus contributors",
        "website": "https://huggingface.co/wakeplus",
        "model": model_file,
        "trained_languages": ["en"],
        "version": version,
        "micro": {
            "probability_cutoff": probability_cutoff,
            "sliding_window_size": 5,
            "feature_step_size": 10,
            "tensor_arena_size": tensor_arena_bytes,
            "minimum_esphome_version": min_esphome,
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Export WakePlus ONNX + INT8 + ESPHome JSON")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-dir", default="runs/export")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--wav-in", action="store_true", help="also export a wav-in graph (LogMel bundled)")
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--probability-cutoff", type=float, default=0.9)
    ap.add_argument("--tensor-arena-bytes", type=int, default=32768)
    args = ap.parse_args()

    cfg = None
    if args.config:
        import yaml
        cfg = yaml.safe_load(Path(args.config).read_text())
    model, cfg, _ = load_checkpoint(args.checkpoint, cfg=cfg)
    n = model.reparameterize()
    if n:
        print(f"re-parameterised {n} RepConv blocks")

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    ex = torch.randn(1, model.n_mels, args.frames)
    mel_onnx = export_onnx(model, out / "wakeplus_mel_fp32.onnx", ex)
    report = {"mel_fp32": verify_onnx(mel_onnx, model, ex), "size_bytes": mel_onnx.stat().st_size}
    print("mel fp32:", json.dumps(report))

    if not args.skip_int8:
        iq = quantize_dynamic_int8(mel_onnx, out / "wakeplus_mel_int8.onnx")
        report["mel_int8_size_bytes"] = iq.stat().st_size
        print(f"mel int8: {iq} ({iq.stat().st_size} bytes)")

    manifest = esphome_manifest("wakeplus_mel_int8.tflite",
                                probability_cutoff=args.probability_cutoff,
                                tensor_arena_bytes=args.tensor_arena_bytes)
    (out / "hey_wakeplus.json").write_text(json.dumps(manifest, indent=2))

    if args.wav_in:
        # Best-effort: current torch ONNX exporter rejects dynamic-length
        # Unfold/STFT framing. The mel-in graph above is canonical; hosts
        # compute LogMel (same code as training) and feed mel frames.
        try:
            logmel = build_logmel(cfg) if cfg else LogMel()
            wave_model = WakePlusWaveModel(model, logmel).eval()
            exw = torch.randn(1, 32000)
            w_onnx = export_onnx(wave_model, out / "wakeplus_wav_fp32.onnx", exw,
                                 input_names=("wav",))
            report["wav_fp32"] = verify_onnx(w_onnx, wave_model, exw)
            print("wav fp32:", json.dumps(report["wav_fp32"]))
        except Exception as e:  # recorded, not fatal to the mel export
            report["wav_fp32_error"] = f"{type(e).__name__}: {str(e)[:400]}"
            print(f"wav-in export unavailable ({type(e).__name__}); using mel-in graph")

    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    print(f"wrote exports to {out} (ESPHome JSON is for the TFLite-Micro file; "
          f"see scripts/export_tflite.py)")


if __name__ == "__main__":
    main()
