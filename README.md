# WakePlus

Open-weights streaming wake-word engine for the phrase **"Hey WakePlus"** —
an end-to-end trained alternative to OpenWakeWord / microWakeWord / Porcupine,
designed to win on accuracy-per-byte and accuracy-per-ms rather than by bolting
a classifier onto frozen 2019 embeddings.

- **Phrase:** `Hey WakePlus` (variants: `WakePlus`, `Okay WakePlus`) · English v1
- **Tiers:** Edge (Pi 5 / Home Assistant / phone, ONNX) and Micro (ESP32-S3 / ESPHome, TFLite-Micro)
- **Licence:** Apache-2.0 (weights + code), with a licence-audited data pipeline
- **Training:** Google Colab Pro — L4 by default, A100 for teacher stages ([notebook](notebooks/colab_train.ipynb))
- **Release:** Hugging Face open weights via `wakeplus-publish` (model card generated from measured DET metrics)

## Why this design

OpenWakeWord trains only a small head on a frozen Google speech embedding; anything that embedding discards (e.g. loud-music behaviour) is unrecoverable downstream. WakePlus trains the whole streaming backbone end-to-end on log-mel, combining the strongest published ideas for small-footprint keyword spotting:

- **BC-ResNet** broadcasted-residual backbone (or **RepCNN**, re-parameterised to a single branch at export: same accuracy, ~10× lower latency in the paper) — causal convolutions, per-frame wake head.
- **Refined max-pooling loss** (WeKws/MDTC), **focal loss + hardest-negative mining** (RepCNN), **negative-weight ramp** (OpenWakeWord), **lexicographic checkpointing: FA/h first, then recall** (microWakeWord).
- **Confusable hard negatives**: LLM/phoneme-edited near-misses ("Hey wake up", "Hey wake bus", …) synthesised alongside positives, plus a **false-positive mining loop** over long-form audio.
- **Multi-condition augmentation**: RIR convolution (far-field), MUSAN/WHAM/DEMAND-style noise at −5…20 dB SNR, SpecAugment, speed/EQ/gain — all on-the-fly.
- Optional **backbone pretraining** (Speech Commands multiclass; CTC-phoneme is Phase 2) and **teacher distillation** from WavLM/Whisper embeddings.

See [docs/RESEARCH.md](docs/RESEARCH.md) for the full literature synthesis, licence audit, honest limitations, and measured prototype findings (including two deviations from the papers that streaming causality forced).

## Measured sizes (this codebase)

| Tier | Backbone | Params | FP32 weights | Notes |
|---|---|---|---|---|
| Micro | RepCNN τ=1, re-parameterised | 9,505 | ~37 KB | 8 RepConv blocks fused at export |
| Edge | BC-ResNet τ=4 | 245,873 | ~0.96 MB | INT8 ONNX is the shipping artefact |

## Quickstart

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # torch, onnx, onnxruntime, pytest

# Pipeline smoke test (procedural toy data — verifies the plumbing only,
# makes NO accuracy claim):
python -m wakeplus.train --config configs/wakeplus_micro.yaml --smoke --epochs 3
python -m pytest tests -q          # streaming parity, causality, RepCNN fusion, DET, pretrain

# Real training (Colab recommended — see notebooks/colab_train.ipynb):
pip install -e ".[colab,synth-kokoro]"
python -m wakeplus.synth --engine kokoro --plan-only \
    --n-positive 20000 --n-negative-per-confusable 1000 \
    --voices af_heart af_bella am_michael am_adam bf_emma bm_george
python -m wakeplus.synth --engine kokoro --device cuda   # resumable
python -m wakeplus.train --config configs/wakeplus_edge.yaml \
    --train-manifest data/synth/manifest.csv --val-manifest data/synth/manifest.csv \
    --out-dir runs/edge-v1

# Evaluate (DET + FRR @ 0.05/0.5/1/3 FA per hour on held-out real audio):
python -m wakeplus.eval --checkpoint runs/edge-v1/best.pt --config configs/wakeplus_edge.yaml \
    --positives data/validation/pos.csv --negatives data/validation/neg.csv

# Export + publish:
python -m wakeplus.export --checkpoint runs/edge-v1/best.pt --config configs/wakeplus_edge.yaml \
    --out-dir runs/edge-v1/export
python -m wakeplus.hf_publish --repo-id wakeplus/wakeplus-edge-v1 --folder runs/edge-v1/export --dry-run
```

## Inference

```python
from wakeplus.inference import WakePlusDetector
import soundfile as sf  # or wakeplus.data.read_wav16

detector = WakePlusDetector(model, logmel, threshold=0.5, context_frames=200)
for chunk in audio_stream_16k_chunks:      # any chunking — framing is chunk-invariant
    for event in detector.push(chunk):     # {"time_sec", "peak_prob", "frame"}
        wake_up()
```

Streaming framing is bit-identical to offline training features for any
chunking (tested). The ONNX shipping graph is **mel-in** (40 mels, 25 ms
window / 10 ms hop); hosts compute log-mel with the same `LogMel` code used
in training. (Dynamic-length wav-in ONNX export is currently blocked by the
PyTorch ONNX exporter rejecting Unfold/STFT — see RESEARCH.md.)

## Repository layout

```
configs/            phrase set + confusables, micro/edge tier configs
src/wakeplus/
  features.py       log-mel (offline == streaming, chunk-invariant)
  model.py          causal BC-ResNet + RepCNN (re-parameterisable) students
  augment.py        RIR / noise-mix / speed / EQ / SpecAugment
  data.py           wav I/O, manifests, datasets, smoke data
  synth.py          deterministic resumable TTS plan+generate (Kokoro/Piper, licence-guarded)
  confusables.py    phonetic near-miss generation/ranking
  train.py          focal + max-pool + hard-neg + neg-weight-ramp training
  pretrain.py       SpeechCommands pretrain transfer + teacher embeddings/distill helpers
  eval.py           DET curves, FRR@FA/h, per-phrase scorecard
  inference.py      MelStreamer + WakePlusDetector
  export.py         ONNX FP32/INT8 (verified vs PyTorch), ESPHome manifest
  hf_publish.py     HF Hub upload with generated model card
scripts/            benchmark.py (vs OpenWakeWord), export_tflite.py (experimental), notebook generator
notebooks/          colab_train.ipynb — resumable L4/A100 stage pipeline
docs/RESEARCH.md    literature synthesis, licence audit, deviations, roadmap
tests/              parity / causality / fusion / DET / pretrain / smoke-train
```

## Status — read this before publishing anything

This repository is the **training and release system**, verified end-to-end on
procedural smoke data (training runs, ONNX matches PyTorch to ~3e-8, INT8
export + ESPHome JSON + HF dry-run all execute). **No trained release weights
exist yet**: production training is the Colab run in
`notebooks/colab_train.ipynb` (synthetic Kokoro data → train → hard-negative
round → DET eval on held-out *real* crowd audio you collect → export →
publish). Do not publish the smoke checkpoint as a model release.
Likewise TFLite-Micro conversion (`scripts/export_tflite.py`) is explicitly
experimental until validated on an ESP32-S3.

## Licence

Apache-2.0 for code and (when trained through this pipeline) model weights.
Training-data licences are audited in docs/RESEARCH.md — notably Kokoro
(Apache-2.0) is the primary TTS; NC/research-only voices (F5-TTS,
XTTS outputs, Piper `lessac`, …) are denylisted in code.
