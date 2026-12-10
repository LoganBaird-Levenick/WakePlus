import torch

from wakeplus.model import WakePlusModel


def _model(backbone, tau=1):
    m = WakePlusModel(backbone=backbone, tau=tau)
    m.eval()
    return m


def test_bcresnet_shape_and_causality():
    torch.manual_seed(0)
    m = _model("bcresnet")
    mel = torch.randn(2, 40, 120)
    with torch.no_grad():
        out = m(mel)
    assert out.shape == (2, 120)
    mel2 = mel.clone()
    mel2[:, :, 80:] = torch.randn(2, 40, 40) * 5
    with torch.no_grad():
        out2 = m(mel2)
    # causal: perturbing the future must not change earlier logits
    assert torch.allclose(out[:, :80], out2[:, :80], atol=1e-5)


def test_repcnn_shape_causality_and_reparameterize_equivalence():
    torch.manual_seed(0)
    m = _model("repcnn")
    mel = torch.randn(2, 40, 120)
    with torch.no_grad():
        before = m(mel)
        mel2 = mel.clone(); mel2[:, :, 80:] = 10.0
        after = m(mel2)
    assert before.shape == (2, 120)
    assert torch.allclose(before[:, :80], after[:, :80], atol=1e-5)
    n = m.reparameterize()
    assert n > 0
    with torch.no_grad():
        fused = m(mel)
    assert torch.allclose(before, fused, atol=1e-4), (before - fused).abs().max()


def test_tier_param_ordering():
    micro = WakePlusModel(backbone="repcnn", tau=1)
    edge = WakePlusModel(backbone="bcresnet", tau=4)
    assert 0 < micro.num_params() < edge.num_params()
    print(f"micro(repcnn,tau1)={micro.num_params()} edge(bcresnet,tau4)={edge.num_params()}")
