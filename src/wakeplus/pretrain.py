"""Stage 2a/2b: backbone pretraining and teacher-distillation utilities.

2a (verified locally): multiclass pretraining of the shared backbone on a
labelled command corpus (e.g. Google Speech Commands classes, or phoneme
classes derived from LibriSpeech transcripts). The trained backbone is
initialised into wake-word training with ``wakeplus-train --init-backbone``.
This is the cheap, robust substitute for full ASR-CTC pretraining at Colab
scale; CTC-phoneme pretraining (MFA-KWS / DS-KWS) is the Phase-2 upgrade.

2b (Colab-only, lazy optional deps): extract pooled teacher embeddings
(WavLM-Base batched; Whisper-small per-clip) to ``.npy`` for distillation.
``DistillProjector`` + ``distill_loss`` are the tested building blocks for
the distillation fine-tune loop.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import pad_or_trim_to_frames, read_wav16
from .features import LogMel


class MultiClassDataset(Dataset):
    """(path, class_idx) clips -> (log-mel, class_idx)."""

    def __init__(self, items: list[tuple[str, int]], logmel: LogMel, frames: int = 100):
        self.items, self.logmel, self.frames = items, logmel, frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, y = self.items[idx]
        wav = pad_or_trim_to_frames(read_wav16(path), self.logmel, self.frames)
        with torch.no_grad():
            mel = self.logmel(torch.from_numpy(wav)[None, :])[0]
        return mel, torch.tensor(int(y))


def train_pretrain(model, loader, n_classes: int, *, epochs: int = 10,
                   lr: float = 1e-3, device: str = "cpu",
                   out: str | Path = "runs/pretrain.pt") -> dict:
    head = nn.Linear(model.feat_dim, n_classes).to(device)
    params = list(model.backbone.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    for epoch in range(epochs):
        model.backbone.train(); head.train()
        tot, nb = 0.0, 0
        for mel, y in loader:
            mel, y = mel.to(device), y.to(device)
            pooled = model.pooled_embedding(mel)
            loss = F.cross_entropy(head(pooled), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.item()); nb += 1
        print(f"pretrain epoch {epoch}: loss={tot / max(nb,1):.4f}")
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": model.backbone.state_dict(),
                "n_classes": n_classes, "feat_dim": model.feat_dim}, out)
    return {"path": str(out), "n_classes": n_classes}


def load_backbone_init(model, checkpoint: str | Path, device: str = "cpu") -> int:
    """Load backbone weights from a pretrain checkpoint into a wake model.
    Returns number of backbone tensors loaded."""
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(ck, dict) and "backbone" in ck:
        state = ck["backbone"]
    elif isinstance(ck, dict) and "model" in ck:
        state = {k[len("backbone."):]: v for k, v in ck["model"].items()
                 if k.startswith("backbone.")}
    else:
        state = ck
    missing = model.backbone.load_state_dict(state, strict=False)
    print(f"backbone init: {len(state)} tensors, missing={len(missing.missing_keys)} "
          f"unexpected={len(missing.unexpected_keys)}")
    return len(state)


class DistillProjector(nn.Module):
    def __init__(self, student_dim: int, teacher_dim: int):
        super().__init__()
        self.proj = nn.Linear(student_dim, teacher_dim)

    def forward(self, student_pooled: torch.Tensor) -> torch.Tensor:
        return self.proj(student_pooled)


def distill_loss(student_pooled: torch.Tensor, teacher_emb: torch.Tensor,
                 projector: DistillProjector) -> torch.Tensor:
    """Cosine-embedding loss between projected student and teacher vectors."""
    pred = F.normalize(projector(student_pooled), dim=-1)
    true = F.normalize(teacher_emb.float(), dim=-1)
    return (1.0 - (pred * true).sum(dim=-1)).mean()


# --------------------------------------------------------------------------
# Teacher embedding extraction (optional deps; exercised on Colab/A100 only)
# --------------------------------------------------------------------------

@torch.no_grad()
def extract_wavlm_embeddings(paths: list[str], model_id: str = "microsoft/wavlm-base",
                             device: str = "cuda", batch: int = 16) -> np.ndarray:
    """Pooled WavLM embeddings, masked mean over time. Requires transformers."""
    from transformers import AutoFeatureExtractor, AutoModel  # optional dep
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    outs = []
    for i in range(0, len(paths), batch):
        wavs = [read_wav16(p) for p in paths[i:i + batch]]
        batch_in = fe(wavs, sampling_rate=16000, padding=True, return_tensors="pt")
        mask = batch_in.pop("attention_mask", None)
        inp = {k: v.to(device) for k, v in batch_in.items()}
        if mask is not None:
            inp["attention_mask"] = mask.to(device)
        hidden = model(**inp).last_hidden_state  # (B,T,D)
        if mask is not None:
            m = mask.to(device).float().unsqueeze(-1)
            pooled = (hidden * m).sum(1) / m.sum(1).clamp_min(1.0)
        else:
            pooled = hidden.mean(1)
        outs.append(pooled.cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0, 768), dtype=np.float32)


@torch.no_grad()
def extract_whisper_embeddings(paths: list[str], model_id: str = "openai/whisper-small",
                               device: str = "cuda") -> np.ndarray:
    """Pooled Whisper-encoder embeddings, one clip at a time (exact padding).
    Requires transformers. Per-clip is slow but correct; batch on A100 if
    profiling demands it."""
    from transformers import WhisperFeatureExtractor, WhisperModel  # optional dep
    fe = WhisperFeatureExtractor.from_pretrained(model_id)
    model = WhisperModel.from_pretrained(model_id).to(device).eval()
    outs = []
    for p in paths:
        wav = read_wav16(p)
        inp = fe(wav, sampling_rate=16000, return_tensors="pt", truncation=False)
        feats = inp["input_features"].to(device)
        hidden = model.encoder(feats).last_hidden_state
        outs.append(hidden.mean(1).cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0, 768), dtype=np.float32)


def save_embeddings(emb: np.ndarray, path: str | Path, manifest_order: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    Path(str(path) + ".order.json").write_text(json.dumps(manifest_order))
