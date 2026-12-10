import numpy as np
import torch

from wakeplus.features import LogMel
from wakeplus.inference import MelStreamer


def test_offline_vs_streaming_parity():
    rng = np.random.default_rng(0)
    wav = rng.normal(0, 0.1, 16000 * 2).astype(np.float32)
    lm = LogMel()
    offline = lm(torch.from_numpy(wav)[None, :])[0].numpy()  # (mels, T)

    streamer = MelStreamer(LogMel())
    chunks = []
    pos = 0
    for size in [1, 7, 399, 160, 5000, 13, 8000, 17]:
        chunks.append(wav[pos:pos + size]); pos += size
    chunks.append(wav[pos:])
    streamed = np.concatenate([streamer.push(c) for c in chunks if len(c)], axis=1)
    assert streamed.shape == offline.shape, (streamed.shape, offline.shape)
    assert np.allclose(streamed, offline, atol=1e-5), np.abs(streamed - offline).max()


def test_logmel_shape():
    lm = LogMel()
    out = lm(torch.zeros(2, 16000))
    assert out.shape == (2, 40, 98)  # floor((16000-400)/160)+1
