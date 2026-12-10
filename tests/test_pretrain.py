import numpy as np
import torch
from torch.utils.data import DataLoader

from wakeplus.data import write_wav16
from wakeplus.features import LogMel
from wakeplus.model import WakePlusModel
from wakeplus.pretrain import (DistillProjector, MultiClassDataset, distill_loss,
                               load_backbone_init, train_pretrain)


def _make_clips(tmp_path, per_class=6):
    items = []
    sr = 16000
    t = np.arange(sr) / sr
    for cls, f0 in enumerate([200.0, 500.0, 900.0]):
        for i in range(per_class):
            wav = (0.4 * np.sin(2 * np.pi * (f0 + 20 * i) * t)).astype(np.float32)
            p = tmp_path / f"c{cls}_{i}.wav"
            write_wav16(p, wav)
            items.append((str(p), cls))
    return items


def test_pretrain_and_backbone_init(tmp_path):
    items = _make_clips(tmp_path)
    loader = DataLoader(MultiClassDataset(items, LogMel(), frames=100), batch_size=6, shuffle=True)
    model = WakePlusModel(backbone="bcresnet", tau=1)
    out = train_pretrain(model, loader, 3, epochs=2, out=str(tmp_path / "pre.pt"))
    assert (tmp_path / "pre.pt").exists()
    fresh = WakePlusModel(backbone="bcresnet", tau=1)
    assert load_backbone_init(fresh, str(tmp_path / "pre.pt")) > 0


def test_distill_loss_finite():
    proj = DistillProjector(48, 768)
    loss = distill_loss(torch.randn(4, 48), torch.randn(4, 768), proj)
    assert torch.isfinite(loss) and 0.0 <= float(loss) <= 2.0
