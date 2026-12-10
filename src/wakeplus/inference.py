"""Streaming detection: chunked audio in, wake events out.

``MelStreamer`` guarantees chunk-size-invariant framing: feeding the same
audio in one block or in arbitrary small chunks yields identical log-mel
frames (asserted in tests), including pre-emphasis continuity across frame
boundaries. Detection runs the (tiny) backbone over a trailing context
window each hop — exact streaming state (ring buffers in the style of
microWakeWord) is a TFLite-Micro export concern; for ONNX/PyTorch edges a
~2 s recompute per 10 ms hop is well inside budget and cannot drift from
training-time behaviour.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch

from .features import LogMel


class MelStreamer:
    """Incremental framing identical to ``LogMel`` on the whole waveform."""

    def __init__(self, logmel: LogMel):
        self.logmel = logmel
        self.buf = np.zeros(0, dtype=np.float32)  # samples from next frame start
        self.prev: float | None = None           # sample just before buf[0]

    def push(self, samples: np.ndarray) -> np.ndarray:
        """Append samples; return completed log-mel frames (n_mels, K)."""
        lm = self.logmel
        if len(samples):
            self.buf = np.concatenate([self.buf, np.asarray(samples, dtype=np.float32)])
        frames = []
        while len(self.buf) >= lm.window:
            frame = self.buf[:lm.window].copy()
            if lm.pre_emphasis:
                prev = np.empty_like(frame)
                prev[0] = frame[0] if self.prev is None else self.prev
                prev[1:] = frame[:-1]
                frame = frame - lm.pre_emphasis * prev
                frame[0] = self.buf[0] if self.prev is None else self.buf[0] - lm.pre_emphasis * self.prev
            frames.append(frame)
            # advance one hop; remember the sample preceding the next frame
            nxt = lm.hop
            self.prev = float(self.buf[nxt - 1]) if nxt >= 1 else self.prev
            self.buf = self.buf[nxt:]
        if not frames:
            return np.zeros((lm.n_mels, 0), dtype=np.float32)
        with torch.no_grad():
            mel = lm.frames_to_logmel(torch.from_numpy(np.stack(frames))).numpy()
        return mel


def smooth_probs(probs: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1 or len(probs) == 0:
        return np.asarray(probs, dtype=np.float32)
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(probs, kernel, mode="same").astype(np.float32)


def activations_from_probs(probs: np.ndarray, hop_sec: float, threshold: float = 0.5,
                           refractory_sec: float = 1.0, smoothing: int = 5) -> list[dict]:
    """Rising-edge events above threshold, refractory-suppressed."""
    p = smooth_probs(np.asarray(probs, dtype=np.float32), smoothing)
    events, last_t = [], -1e9
    above = p >= threshold
    for i in range(len(p)):
        t = i * hop_sec
        if above[i] and (i == 0 or not above[i - 1]) and (t - last_t) >= refractory_sec:
            events.append({"time_sec": float(t), "peak_prob": float(p[i]), "frame": int(i)})
            last_t = t
    return events


class WakePlusDetector:
    """PyTorch-backed streaming detector (the ONNX path is identical math)."""

    def __init__(self, model: torch.nn.Module, logmel: LogMel, context_frames: int = 200,
                 threshold: float = 0.5, smoothing: int = 5, refractory_sec: float = 1.0,
                 device: str = "cpu", vad_gate=None):
        self.model = model.to(device).eval()
        self.logmel = logmel.to(device)
        self.streamer = MelStreamer(logmel)
        self.context: deque[np.ndarray] = deque(maxlen=context_frames)
        self.threshold, self.smoothing = threshold, smoothing
        self.hop_sec = logmel.hop / logmel.sr
        self.refractory_sec = refractory_sec
        self.device = device
        self.vad_gate = vad_gate  # optional callable(mel (n_mels,T) tensor) -> bool
        self.frame_idx = 0
        self._last_event_frame = -10**9
        self._probs_tail: deque[float] = deque(maxlen=max(smoothing, 1))

    @torch.no_grad()
    def push(self, samples: np.ndarray) -> list[dict]:
        mel = self.streamer.push(samples)  # (n_mels, K)
        events = []
        for k in range(mel.shape[1]):
            self.context.append(mel[:, k])
            self.frame_idx += 1
            if len(self.context) < 16:  # warm-up: not enough context yet
                continue
            win = torch.from_numpy(np.stack(self.context, axis=1))[None, :, :].to(self.device)
            if self.vad_gate is not None and not self.vad_gate(win[0]):
                prob = 0.0
            else:
                prob = float(torch.sigmoid(self.model(win)[0, -1]).item())
            self._probs_tail.append(prob)
            if len(self._probs_tail) == self.smoothing:
                sm = float(np.mean(self._probs_tail))
                refractory_frames = int(self.refractory_sec / max(self.hop_sec, 1e-9))
                if sm >= self.threshold and (self.frame_idx - self._last_event_frame) >= refractory_frames:
                    events.append({"time_sec": self.frame_idx * self.hop_sec,
                                   "peak_prob": sm, "frame": self.frame_idx})
                    self._last_event_frame = self.frame_idx
        return events
