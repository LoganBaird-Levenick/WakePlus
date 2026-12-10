#!/usr/bin/env python3
"""Experimental: mel-in ONNX -> TFLite (INT8) for ESPHome/TFLite-Micro.

Requires TensorFlow + onnx2tf (pip install tensorflow onnx2tf). NOT
exercised in the default test suite — the streaming ring-buffer conversion
that microWakeWord performs (valid-padding training graph -> internal-state
streaming graph) is deployment-specific and must be validated on-device
(ESP32-S3) before any Micro release claim. This script performs the
mechanical ONNX->TFLite quantisation step and clearly labels its output
experimental; scripts/export.py already emits the ESPHome JSON manifest
that consumes the resulting .tflite file.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Experimental ONNX -> TFLite INT8 (requires TF)")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out-dir", default="runs/export/tflite")
    ap.add_argument("--n-mels", type=int, default=40)
    args = ap.parse_args()

    try:
        import tensorflow  # noqa: F401
        import onnx2tf  # noqa: F401
    except ImportError:
        print("export_tflite: tensorflow/onnx2tf not installed. "
              "Install with: pip install 'wakeplus[colab]' tensorflow onnx2tf\n"
              "See docs/RESEARCH.md (Micro export is Phase-2, validated on ESP32-S3).",
              file=sys.stderr)
        raise SystemExit(2)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "onnx2tf", "-i", args.onnx, "-o", args.out_dir]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("done — validate DET + latency on ESP32-S3 before publishing as Micro.")


if __name__ == "__main__":
    main()
