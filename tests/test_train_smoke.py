import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from wakeplus.data import ProceduralSmokeDataset
from wakeplus.model import WakePlusModel
from wakeplus.train import train


def test_train_one_epoch(tmp_path):
    """Pipeline smoke only (procedural toy data) — not an accuracy claim."""
    torch.manual_seed(0)
    ds = ProceduralSmokeDataset(n=64, frames=100)
    idx = np.random.default_rng(0).permutation(len(ds))
    tr = DataLoader(Subset(ds, idx[:48]), batch_size=16, shuffle=True)
    va = DataLoader(Subset(ds, idx[48:]), batch_size=16)
    model = WakePlusModel(backbone="bcresnet", tau=1)
    cfg = {"model": {"backbone": "bcresnet", "tau": 1},
           "train": {"lr": 1e-3, "focal_gamma": 2.0, "hard_topk_negatives": 0,
                     "max_negative_weight": 10, "frame_aux_weight": 0.25}}
    out = train(model, tr, va, cfg, tmp_path, device="cpu", epochs=2)
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "history.jsonl").exists()
    ck = torch.load(tmp_path / "best.pt", weights_only=False)
    assert "model" in ck
