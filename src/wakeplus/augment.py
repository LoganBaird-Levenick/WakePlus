"""Waveform + spectrogram augmentation (no extra deps beyond numpy/scipy).

Waveform ops run before framing; SpecAugment runs on log-mel. All randomness
flows through a caller-supplied ``numpy.random.Generator`` so experiments are
reproducible per-seed and synthesis plans can be pre-generated (``synth.py``).
"""
from __future__ import annotations

import numpy as np


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float,
               rng: np.random.Generator) -> np.ndarray:
    """Mix ``noise`` (random crop) into ``clean`` at the requested SNR."""
    if len(noise) < len(clean):
        noise = np.tile(noise, int(np.ceil(len(clean) / max(len(noise), 1))))
    start = int(rng.integers(0, max(len(noise) - len(clean), 1)))
    seg = noise[start:start + len(clean)].astype(np.float64)
    p_clean = np.mean(clean.astype(np.float64) ** 2) + 1e-12
    p_noise = np.mean(seg ** 2) + 1e-12
    scale = np.sqrt(p_clean / (p_noise * (10 ** (snr_db / 10.0))))
    return (clean + seg * scale).astype(np.float32)


def convolve_rir(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """FFT convolution, trimmed to input length (simulated far-field)."""
    n = len(x) + len(rir) - 1
    n_fft = 1 << int(np.ceil(np.log2(max(n, 2))))
    y = np.fft.irfft(np.fft.rfft(x, n_fft) * np.fft.rfft(rir, n_fft), n_fft)
    return y[:len(x)].astype(np.float32)


def speed_perturb(x: np.ndarray, factor: float) -> np.ndarray:
    """Resample by linear interpolation: changes speed *and* pitch together."""
    if abs(factor - 1.0) < 1e-6:
        return x
    idx = np.arange(0, len(x), factor)
    idx[-1] = min(idx[-1], len(x) - 1)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def random_eq(x: np.ndarray, sr: int, rng: np.random.Generator,
              max_gain_db: float = 8.0, n_bands: int = 6) -> np.ndarray:
    """Smooth random spectral EQ — simulates mic/room frequency responses."""
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    edges = np.geomspace(max(freqs[1], 20.0), freqs[-1], n_bands + 1)
    gains_db = rng.uniform(-max_gain_db, max_gain_db, n_bands)
    gain = np.ones_like(freqs)
    for i in range(n_bands):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        gain[m] = 10 ** (gains_db[i] / 20.0)
    return np.fft.irfft(spec * gain, len(x)).astype(np.float32)


def soft_limit(x: np.ndarray, ceiling: float = 0.99) -> np.ndarray:
    return np.clip(x, -ceiling, ceiling).astype(np.float32)


def spec_augment(mel: np.ndarray, rng: np.random.Generator, freq_mask: int = 8,
                 time_mask: int = 20, p: float = 0.5) -> np.ndarray:
    """mel (n_mels, T): random frequency/time masks filled with per-clip mean."""
    out = np.array(mel, copy=True)
    if rng.random() > p:
        return out
    fill = float(out.mean())
    f0 = int(rng.integers(0, max(out.shape[0] - freq_mask, 1)))
    out[f0:f0 + freq_mask, :] = fill
    t0 = int(rng.integers(0, max(out.shape[1] - time_mask, 1)))
    out[:, t0:t0 + time_mask] = fill
    return out


def augment_waveform(x: np.ndarray, *, sr: int = 16000,
                     noise: np.ndarray | None = None, rir: np.ndarray | None = None,
                     rng: np.random.Generator,
                     snr_range: tuple[float, float] = (-5.0, 20.0),
                     speed_range: tuple[float, float] = (0.9, 1.1),
                     gain_db_range: tuple[float, float] = (-12.0, 6.0),
                     apply_rir_prob: float = 0.5, apply_noise_prob: float = 0.8,
                     apply_eq_prob: float = 0.5) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32)
    if rir is not None and rng.random() < apply_rir_prob:
        y = convolve_rir(y, rir)
    if noise is not None and rng.random() < apply_noise_prob:
        snr = float(rng.uniform(*snr_range))
        y = mix_at_snr(y, noise, snr, rng)
    if rng.random() < 0.7:
        y = speed_perturb(y, float(rng.uniform(*speed_range)))
    if rng.random() < apply_eq_prob:
        y = random_eq(y, sr, rng)
    gain = 10 ** (float(rng.uniform(*gain_db_range)) / 20.0)
    return soft_limit(y * gain)
