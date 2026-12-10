"""Publish trained WakePlus artefacts to Hugging Face Hub (open weights).

Generates the model card from docs/MODEL_CARD.md, filling in measured
metrics when an eval ``metrics.json`` is present. ``--dry-run`` prints the
upload plan without touching the network (default in tests/CI).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL_CARD = """---
license: apache-2.0
language:
- en
tags:
- wake-word
- keyword-spotting
- onnx
- edge-ai
pipeline_tag: audio-classification
---

# WakePlus — "Hey WakePlus" wake-word model ({tier})

Streaming wake-word detector trained end-to-end on log-mel features with a
{backbone} student backbone ({params} params). See the WakePlus repository
RESEARCH.md for the design rationale vs OpenWakeWord / microWakeWord /
Porcupine and the full licence audit of training data.

## Intended use
Always-on, on-device detection of the phrase **"Hey WakePlus"** from a
16 kHz mono stream. Inference is local; audio never leaves the device.

## How to use
- Edge (Pi/phone/server): `wakeplus_wav_fp32.onnx` (wav in) or
  `wakeplus_mel_int8.onnx` (mel in, 40 mels, 25 ms window / 10 ms hop).
- Micro (ESP32-S3/ESPHome): TFLite-Micro streaming model + `hey_wakeplus.json`.
- Recommended threshold: {threshold} (calibrate per deployment; see metrics).

## Metrics (held-out, real speech)
{metrics_block}

## Limitations
English v1. Synthetic TTS speakers under-represent children, dysarthric and
whispered speech — expect higher false-reject rates there; see repo docs.
Training voices/datasets are licence-audited for Apache-2.0 redistribution;
the audit table is in the repository (docs/RESEARCH.md).

## Training
Google Colab (L4 default, A100 for teacher/distillation stages).
Compute and exact data provenance are recorded in the repository run cards.
"""


def render_model_card(tier="edge", backbone="bcresnet", params=0,
                      threshold=0.5, metrics: dict | None = None) -> str:
    if metrics and metrics.get("frr_at_far_per_hour"):
        lines = ["| FA/h target | FRR | threshold |", "|---|---|---|"]
        for far, m in metrics["frr_at_far_per_hour"].items():
            lines.append(f"| {far} | {m.get('frr')} | {m.get('threshold')} |")
        block = "\n".join(lines)
    else:
        block = "_No eval metrics attached to this upload yet — run wakeplus-eval and re-publish._"
    return MODEL_CARD.format(tier=tier, backbone=backbone, params=params,
                             threshold=threshold, metrics_block=block)


def publish(repo_id: str, folder: str | Path, *, private: bool = False,
            dry_run: bool = False) -> dict:
    folder = Path(folder)
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    plan = {"repo_id": repo_id, "private": private, "dry_run": dry_run,
            "files": [str(p.relative_to(folder)) for p in files]}
    if dry_run:
        return plan
    from huggingface_hub import HfApi
    metrics = None
    mp = folder / "metrics.json"
    if mp.exists():
        metrics = json.loads(mp.read_text())
    (folder / "README.md").write_text(render_model_card(metrics=metrics))
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model")
    plan["url"] = f"https://huggingface.co/{repo_id}"
    return plan


def main():
    ap = argparse.ArgumentParser(description="Publish WakePlus model to Hugging Face")
    ap.add_argument("--repo-id", default="wakeplus/wakeplus-edge-v1")
    ap.add_argument("--folder", default="runs/export")
    ap.add_argument("--private", action="store_true", help="checkpoint repo during training (default public release)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    print(json.dumps(publish(args.repo_id, args.folder, private=args.private,
                             dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
