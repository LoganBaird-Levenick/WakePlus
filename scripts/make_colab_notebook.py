#!/usr/bin/env python3
"""Generate notebooks/colab_train.ipynb (run once; the notebook is the artefact)."""
import json
from pathlib import Path


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(True)}


cells = [
    md("""# WakePlus — Colab training (Pro: L4 default, A100 bursts)

Defaults (locked): phrase **"Hey WakePlus"**, both tiers (Edge ONNX + Micro TFLite-Micro), English v1, Apache-2.0 open weights on Hugging Face.

**How to use:** run top-to-bottom. Every stage is resumable and <~3 h:
checkpoints are pushed to a *private* HF repo after each stage, so a dead
session costs minutes, not the run. L4 is the default GPU (cheap compute
units, bf16); switch to A100 only for Stage 2b teacher extraction.

Stages: 1 synth data · 2a backbone pretrain (optional) · 2b teacher embeddings (optional, A100) ·
3 train · 4 hard-negative mining · 5 DET eval · 6 export + publish.
"""),
    code("""# --- Setup (idempotent) ---
!nvidia-smi -L || true
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
# Point this at your fork, e.g. https://github.com/<you>/WakePlus
REPO_URL = "https://github.com/YOUR-USERNAME/WakePlus.git"
import os
if not os.path.isdir("WakePlus"):
    !git clone {REPO_URL}
%cd WakePlus
!pip install -q -e ".[colab]"
"""),
    code("""# --- Config for this run ---
TIER = "edge"            # edge | micro
CONFIG = f"configs/wakeplus_{TIER}.yaml"
OUT = f"runs/{TIER}-v1"
HF_CHECKPOINT_REPO = "YOUR-USERNAME/wakeplus-checkpoints-private"  # private
import os
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
print(CONFIG, OUT)
"""),
    md("""## Stage 1 — synthetic positives + confusable negatives (resumable)

Kokoro-82M voices are Apache-2.0 (clean for an Apache-2.0 release). Piper
voices may be added only after checking each voice's MODEL_CARD licence —
`lessac` (research-only) is hard-denylisted in `wakeplus.synth`.
"""),
    code("""# Plan first (inspectable, deterministic), then generate. Re-running resumes.
!python -m wakeplus.synth --engine kokoro --plan-only \\
    --n-positive 20000 --n-negative-per-confusable 1000 \\
    --voices af_heart af_bella am_michael am_adam bf_emma bm_george
!head -3 data/synth/plan.jsonl && wc -l data/synth/plan.jsonl
"""),
    code("""# Generate (GPU). ~tens of thousands of 1-2 s clips; safe to re-run after a timeout.
!python -m wakeplus.synth --engine kokoro --device cuda \\
    --n-positive 20000 --n-negative-per-confusable 1000 \\
    --voices af_heart af_bella am_michael am_adam bf_emma bm_george
import csv
rows = list(csv.DictReader(open("data/synth/manifest.csv")))
print(len(rows), "clips;", sum(int(r["label"]) for r in rows), "positive")
"""),
    md("""## Stage 2a — backbone pretrain on Speech Commands (optional, recommended)

Multiclass pretraining transfers into wake-word fine-tuning
(`--init-backbone`). Skip if compute units are tight.
"""),
    code("""# Optional: download Speech Commands once, pretrain backbone, then continue.
# torchaudio is preinstalled on Colab. Uncomment to run.
# !python - <<'PY'
# import torchaudio
# from wakeplus.pretrain import MultiClassDataset, train_pretrain
# from wakeplus.model import build_model, build_logmel
# import yaml
# cfg = yaml.safe_load(open(CONFIG))
# lm = build_logmel(cfg)
# labels = ["yes","no","up","down","left","right","on","off","stop","go","_background_noise_","unknown"]
# items = []
# ds = torchaudio.datasets.SPEECHCOMMANDS(root="data/gcs", download=True)
# for wav, sr, utt, spk, _label in ds:
#     if _label in labels:
#         items.append(...)  # torchaudio yields tensors; write wavs here first
# PY
print("Stage 2a skipped by default — see wakeplus.pretrain.train_pretrain")
"""),
    md("""## Stage 3 — train the wake model

Focal loss on max-pooled logits + hard-negative mining + negative-weight
ramp + lexicographic checkpointing (FA/h first). Resume-safe.
"""),
    code("""INIT = ""  # e.g. "--init-backbone runs/pretrain.pt"
!python -m wakeplus.train --config {CONFIG} \\
    --train-manifest data/synth/manifest.csv \\
    --val-manifest data/synth/manifest.csv \\
    --out-dir {OUT} {INIT} --resume {OUT}/last.pt
ls -lh {OUT}
"""),
    code("""# Push checkpoint to the PRIVATE repo so a dead session loses nothing.
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(HF_CHECKPOINT_REPO, repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path=OUT, repo_id=HF_CHECKPOINT_REPO, repo_type="model")
print("checkpoint pushed")
"""),
    md("""## Stage 4 — hard-negative mining (the <0.5 FA/h lever)

Score long-form negative audio (Common Voice / LibriSpeech / DiPCo slices
you downloaded yourself) and keep the highest-scoring false alarms as an
oversampled training set for round 2 (`--train-manifest` = synth + mined).
Comparisons in the literature show mined hard negatives beat raw hours.
"""),
    code("""import glob, torch, yaml
from wakeplus.data import read_wav16, Clip, write_manifest
from wakeplus.eval import predict_probs, peak_prob
from wakeplus.export import load_checkpoint
from wakeplus.model import build_logmel

cfg = yaml.safe_load(open(CONFIG))
model, cfg, _ = load_checkpoint(f"{OUT}/best.pt", device="cuda", cfg=cfg)
model.reparameterize()
lm = build_logmel(cfg)

scored = []
for p in sorted(glob.glob("data/negatives/*.wav")):  # drop your negative shards here
    pk = peak_prob(predict_probs(model, lm, read_wav16(p), device="cuda"))
    scored.append((pk, p))
scored.sort(reverse=True)
mined = [Clip(p, 0, source="mined-false-positive") for pk, p in scored[:2000] if pk > 0.1]
write_manifest("data/mined_negatives.csv", mined)
print(f"mined {len(mined)} hard negatives; top peaks: {[round(s[0],3) for s in scored[:5]]}")
# Round 2: retrain with manifest = synth positives + confusables + mined, e.g.
# !cat data/synth/manifest.csv data/mined_negatives.csv > data/train_round2.csv
# !python -m wakeplus.train --config {CONFIG} --train-manifest data/train_round2.csv --out-dir {OUT}-r2
"""),
    md("""## Stage 5 — DET evaluation (frozen protocol; report all operating points)"""),
    code("""# Positives: held-out REAL crowd clips (disjoint speakers) -> pos.csv (label=1)
# Negatives: continuous hours (DiPCo/LibriSpeech-test) -> neg.csv (label=0)
!python -m wakeplus.eval --checkpoint {OUT}/best.pt --config {CONFIG} \\
    --positives data/validation/pos.csv --negatives data/validation/neg.csv \\
    --output {OUT}/metrics.json
"""),
    md("""## Stage 6 — export + publish open weights to Hugging Face"""),
    code("""!python -m wakeplus.export --checkpoint {OUT}/best.pt --config {CONFIG} \\
    --out-dir {OUT}/export --wav-in
ls -lh {OUT}/export && cat {OUT}/export/export_report.json
"""),
    code("""# Dry-run first (prints the upload plan), then publish publicly (Apache-2.0).
# copy metrics.json next to the export folder so the model card picks it up:
import shutil; shutil.copy(f"{OUT}/metrics.json", f"{OUT}/export/metrics.json")
!python -m wakeplus.hf_publish --repo-id wakeplus/wakeplus-{TIER}-v1 --folder {OUT}/export --dry-run
PUBLISH = False  # flip to True when the DET numbers + on-device checks pass
if PUBLISH:
    !python -m wakeplus.hf_publish --repo-id wakeplus/wakeplus-{TIER}-v1 --folder {OUT}/export
print("before claiming 'best': benchmark vs OpenWakeWord/Porcupine on identical audio")
print("  python scripts/benchmark.py --checkpoint ... --positives <crowd wav dir>")
print("  python scripts/export_tflite.py --onnx {OUT}/export/wakeplus_mel_int8.onnx  # Micro, validate on ESP32-S3")
"""),
]

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "colab_train.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out} ({len(cells)} cells)")
