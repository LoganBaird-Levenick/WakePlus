"""Dataset plumbing: wav I/O (stdlib only), clip manifests, augmentation.

A training example is a fixed-length mel window whose wake phrase (if any)
ends near the end of the window — the alignment OpenWakeWord also uses, so
the per-frame head learns "phrase just ended" rather than "phrase anywhere".
``receptive_frames`` in the config sets the window (~1.6–2.0 s).
"""
from __future__ import annotations

import csv
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import augment_waveform, spec_augment
from .features import LogMel

SR = 16000


def read_wav16(path: str | Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got sampwidth={sw}")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        # linear-interpolation resample (adequate for augmentation-grade audio;
        # production data should be resampled properly upstream)
        idx = np.arange(0, len(audio), sr / SR)
        idx[-1] = min(idx[-1], len(audio) - 1)
        audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
    return audio


def write_wav16(path: str | Path, audio: np.ndarray, sr: int = SR) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


@dataclass
class Clip:
    path: str
    label: int            # 1 = wake phrase present, 0 = negative/confusable
    source: str = ""      # kokoro | piper-libritts-r | common-voice | ...
    speaker: str = ""
    text: str = ""


def load_manifest(csv_path: str | Path) -> list[Clip]:
    clips = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            clips.append(Clip(path=row["path"], label=int(row["label"]),
                              source=row.get("source", ""), speaker=row.get("speaker", ""),
                              text=row.get("text", "")))
    return clips


def write_manifest(csv_path: str | Path, clips: list[Clip]) -> None:
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "source", "speaker", "text"])
        w.writeheader()
        for c in clips:
            w.writerow({"path": c.path, "label": c.label, "source": c.source,
                        "speaker": c.speaker, "text": c.text})


def pad_or_trim_to_frames(wav: np.ndarray, logmel: LogMel, frames: int) -> np.ndarray:
    """Pad with silence at the *start* so phrase-end alignment is preserved
    when the clip is short; trim from the start when long."""
    need = ((frames - 1) * logmel.hop) + logmel.window
    if len(wav) < need:
        wav = np.concatenate([np.zeros(need - len(wav), dtype=np.float32), wav])
    elif len(wav) > need:
        wav = wav[-need:]
    return wav


class ManifestDataset(Dataset):
    """Manifest clips -> (log-mel, label). Augmentation per-example, seeded
    by (global seed, epoch-ish index) via a worker-safe Generator."""

    def __init__(self, clips: list[Clip], logmel: LogMel, frames: int,
                 augment_cfg: dict | None = None, seed: int = 17,
                 noise_pool: list[np.ndarray] | None = None,
                 rirs: list[np.ndarray] | None = None, training: bool = True):
        self.clips, self.logmel, self.frames = clips, logmel, frames
        self.cfg = augment_cfg or {}
        self.seed, self.training = seed, training
        self.noise_pool = noise_pool or []
        self.rirs = rirs or []
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Call before each training epoch so augmentation is reproducible
        per (seed, clip, epoch) regardless of worker count."""
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx: int):
        clip = self.clips[idx]
        rng = np.random.default_rng(self.seed * 1_000_003 + idx * 7919 + self.epoch * 104729)
        wav = read_wav16(clip.path)
        if self.training and self.cfg:
            noise = self.noise_pool[int(rng.integers(0, len(self.noise_pool)))] if self.noise_pool else None
            rir = self.rirs[int(rng.integers(0, len(self.rirs)))] if self.rirs else None
            wav = augment_waveform(
                wav, noise=noise, rir=rir, rng=rng,
                snr_range=tuple(self.cfg.get("snr_db", [-5, 20])),
                speed_range=tuple(self.cfg.get("speed", [0.9, 1.1])),
                gain_db_range=tuple(self.cfg.get("gain_db", [-12, 6])),
                apply_rir_prob=float(self.cfg.get("rir_prob", 0.5)),
                apply_noise_prob=float(self.cfg.get("noise_prob", 0.8)))
        wav = pad_or_trim_to_frames(wav, self.logmel, self.frames)
        with torch.no_grad():
            mel = self.logmel(torch.from_numpy(wav)[None, :])[0].numpy()
        if self.training and self.cfg.get("specaugment"):
            sa = self.cfg["specaugment"]
            mel = spec_augment(mel, rng, freq_mask=int(sa.get("freq_mask", 8)),
                               time_mask=int(sa.get("time_mask", 20)), p=float(sa.get("p", 0.5)))
        return torch.from_numpy(mel), torch.tensor(float(clip.label))


class ProceduralSmokeDataset(Dataset):
    """CI-only toy data: positives = rising 3-formant chirp motif,
    negatives = noise/other chirps. Verifies the *pipeline* end-to-end;
    says nothing about real wake-word accuracy. Never used for releases."""

    def __init__(self, n: int = 256, frames: int = 200, seed: int = 17, sr: int = SR):
        self.n, self.frames, self.seed, self.sr = n, frames, seed, sr
        self.logmel = LogMel()

    def __len__(self):
        return self.n

    def _clip(self, rng, label):
        sr = self.sr
        t = np.arange(int(0.9 * sr)) / sr
        if label == 1:
            f0 = rng.uniform(120, 220)
            x = (np.sin(2 * np.pi * (f0 + 300 * t) * t)
                 + 0.6 * np.sin(2 * np.pi * (2.2 * f0 + 500 * t) * t)
                 + 0.3 * np.sin(2 * np.pi * (3.5 * f0 + 200 * t) * t)).astype(np.float32)
            env = np.hanning(len(x))
            x = x * env * 0.5
        else:
            x = rng.normal(0, 0.08, len(t)).astype(np.float32)
            if rng.random() < 0.5:  # falling chirp confusable
                f0 = rng.uniform(600, 900)
                x = (x + 0.3 * np.sin(2 * np.pi * (f0 - 400 * t) * t) * np.hanning(len(x))).astype(np.float32)
        wav = pad_or_trim_to_frames(x, self.logmel, self.frames)
        mel = self.logmel(torch.from_numpy(wav)[None, :])[0].numpy()
        return torch.from_numpy(mel), torch.tensor(float(label))

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed + idx)
        return self._clip(rng, idx % 2)
