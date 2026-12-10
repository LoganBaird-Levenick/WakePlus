"""Log-mel features shared by training and streaming inference.

Framing is deliberately *manual* (no centre padding): frame ``i`` covers
samples ``[i*hop, i*hop+window)``. The offline path and the streaming path in
``inference.MelStreamer`` therefore produce identical frames for identical
audio, regardless of how the caller chunks the input — a parity property
that openWakeWord/microWakeWord-style pipelines are known to break.

Defaults follow the BC-ResNet / Google Speech Commands recipe:
25 ms window, 10 ms hop, 40 mel bins at 16 kHz.
"""
from __future__ import annotations

import numpy as np
import torch

SR = 16000


def mel_filterbank(sr: int = SR, n_fft: int = 512, n_mels: int = 40,
                     fmin: float = 20.0, fmax: float | None = None) -> torch.Tensor:
    """Slaney-style mel filterbank, shape (n_mels, n_fft//2 + 1)."""
    if fmax is None:
        fmax = sr / 2.0

    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    freqs = mel_to_hz(mels)
    fft_freqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = freqs[i], freqs[i + 1], freqs[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((fft_freqs - lo) / max(ce - lo, 1e-9),
                                           (hi - fft_freqs) / max(hi - ce, 1e-9)))
    return torch.from_numpy(fb)


class LogMel(torch.nn.Module):
    def __init__(self, n_mels: int = 40, n_fft: int = 512, window: int = 400,
                 hop: int = 160, sr: int = SR, pre_emphasis: float = 0.97,
                 log_eps: float = 1e-6):
        super().__init__()
        self.n_mels, self.n_fft, self.window, self.hop, self.sr = n_mels, n_fft, window, hop, sr
        self.pre_emphasis = pre_emphasis
        self.log_eps = log_eps
        self.register_buffer("mel_fb", mel_filterbank(sr, n_fft, n_mels))
        self.register_buffer("hann", torch.hann_window(window))

    def frame_waveform(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (..., N) -> frames (..., T, window). No padding."""
        if self.pre_emphasis:
            wav = torch.cat([wav[..., :1], wav[..., 1:] - self.pre_emphasis * wav[..., :-1]], dim=-1)
        return wav.unfold(-1, self.window, self.hop)

    def frames_to_logmel(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (..., T, window) -> log-mel (..., n_mels, T)."""
        frames = frames.to(torch.float32)
        spec = torch.fft.rfft(frames * self.hann, n=self.n_fft, dim=-1)
        power = spec.real ** 2 + spec.imag ** 2
        mel = torch.matmul(power, self.mel_fb.T)
        out = torch.log10(mel + self.log_eps)
        return out.transpose(-1, -2).contiguous()

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B, N) or (N,) -> (B, n_mels, T) or (n_mels, T)."""
        single = wav.dim() == 1
        if single:
            wav = wav[None, :]
        out = self.frames_to_logmel(self.frame_waveform(wav))
        return out[0] if single else out


def logmel_numpy(wav: np.ndarray, lm: LogMel, device: str = "cpu") -> np.ndarray:
    with torch.no_grad():
        x = torch.as_tensor(np.asarray(wav, dtype=np.float32), device=device)[None, :]
        return lm(x)[0].cpu().numpy()
