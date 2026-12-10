"""WakePlus streaming student networks.

Two backbones behind one interface: ``forward(mel) -> logits`` where
``mel`` is (B, n_mels, T) and ``logits`` is (B, T_out) (one score per time
step, causal — step t never sees frames > t).

- ``bcresnet``: WakePlus variant of Qualcomm BC-ResNet (broadcasted residual
  learning + SubSpectralNorm), width-scaled by ``tau``.
- ``repcnn``: RepCNN (Interspeech 2024) — multi-branch RepConvBlocks during
  training, algebraically re-parameterised to a single branch for inference
  via :meth:`WakePlusModel.reparameterize`. Matches BC-ResNet accuracy at
  ~15k params in the paper, at 10x lower latency / half the peak memory.

Both are trained end-to-end on log-mel (unlike OpenWakeWord's small head on
a frozen Google embedding), with a per-frame wake head so a single trained
backbone serves streaming detection directly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import LogMel


def _causal_pad_time(x: torch.Tensor, left: int) -> torch.Tensor:
    """Pad the last dim on the left only (no future leakage)."""
    if left <= 0:
        return x
    return F.pad(x, (left, 0))


def ssn(x: torch.Tensor, n_groups: int = 4, eps: float = 1e-5) -> torch.Tensor:
    """Streaming-causal SubSpectral Normalization.

    BC-ResNet's SSN normalises each sub-band over the whole utterance,
    which leaks future frames into earlier outputs — incompatible with a
    causal streaming detector. This variant normalises each sub-band
    *per frame* (over channels x sub-band frequencies at time t), keeping
    the per-sub-band gain-robustness motivation while making every output
    frame depend only on frames <= t (verified by causality tests).
    """
    chunks = torch.chunk(x, n_groups, dim=2)
    outs = []
    for c in chunks:
        mu = c.mean(dim=(1, 2), keepdim=True)
        var = c.var(dim=(1, 2), keepdim=True, unbiased=False)
        outs.append((c - mu) / torch.sqrt(var + eps))
    return torch.cat(outs, dim=2)


class BCResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int = 1,
                 freq_stride: int = 1, p_drop: float = 0.1):
        super().__init__()
        self.transition = c_in != c_out or freq_stride != 1
        self.freq_stride = freq_stride
        # f2: frequency depthwise conv (3x1), stride only in frequency
        self.f2 = nn.Conv2d(c_in, c_in, kernel_size=(3, 1), stride=(freq_stride, 1),
                            padding=(1, 0), groups=c_in, bias=False)
        # f1: temporal depthwise conv on frequency-pooled features
        self.f1_dw = nn.Conv1d(c_in, c_in, kernel_size=3, dilation=dilation,
                               groups=c_in, bias=False)
        self.f1_bn = nn.BatchNorm1d(c_in)
        self.f1_pw = nn.Conv1d(c_in, c_out, kernel_size=1, bias=False)
        self.p_drop = p_drop
        if self.transition:
            self.skip = nn.Conv2d(c_in, c_out, kernel_size=1,
                                  stride=(freq_stride, 1), bias=False)
            self.skip_bn = nn.BatchNorm2d(c_out)
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y2 = ssn(self.f2(x))                                   # (B,C,F',T)
        t = y2.mean(dim=2)                                     # (B,C,T)
        t = _causal_pad_time(t, 2 * self.dilation)
        t = self.f1_dw(t)
        t = F.silu(self.f1_bn(t))
        t = self.f1_pw(t)
        if self.p_drop:
            t = F.dropout(t, p=self.p_drop, training=self.training)
        t = t.unsqueeze(2).expand(-1, -1, y2.shape[2], -1)     # broadcast over F'
        if self.transition:
            # No identity shortcut in transition blocks (BC-ResNet paper);
            # the strided 1x1 skip replaces it, plus the broadcast path.
            y = self.skip_bn(self.skip(x)) + t
        else:
            y = x + y2 + t
        return F.silu(y)


class BCResNetBackbone(nn.Module):
    def __init__(self, tau: int = 4, p_drop: float = 0.1, feat_dim: int = 48):
        super().__init__()
        c = [16 * tau, 24 * tau, 32 * tau, 40 * tau]
        self.stem = nn.Conv2d(1, c[0], kernel_size=(5, 3), stride=(2, 1), bias=False)
        self.stem_bn = nn.BatchNorm2d(c[0])
        stages = []
        blocks = [2, 2, 4, 4]
        dilations = [1, 2, 4, 8]
        cin = c[0]
        for si, (cout, nb, dil) in enumerate(zip(c, blocks, dilations)):
            for bi in range(nb):
                stride = 2 if (bi == 0 and si in (1, 2)) else 1
                stages.append(BCResBlock(cin, cout, dilation=dil,
                                         freq_stride=stride, p_drop=p_drop))
                cin = cout
        self.stages = nn.Sequential(*stages)
        self.final_dw = nn.Conv2d(c[-1], c[-1], kernel_size=(5, 5), groups=c[-1], bias=False)
        self.final_pw = nn.Conv2d(c[-1], feat_dim, kernel_size=1, bias=False)
        self.final_bn = nn.BatchNorm2d(feat_dim)
        self.feat_dim = feat_dim

    def forward_features(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.unsqueeze(1)                                   # (B,1,F,T)
        x = F.pad(x, (2, 0, 2, 2))                             # causal time, freq pad
        x = F.silu(self.stem_bn(self.stem(x)))
        x = self.stages(x)                                     # (B,C,5,T) for 40 mels
        f = x.shape[2]
        x = F.pad(x, (4, 0, 0, 0))
        # kernel 5 over freq: valid only if f>=5; pad freq if smaller input
        if f < 5:
            x = F.pad(x, (0, 0, 0, 5 - f))
        x = self.final_dw(x)                                   # (B,C,1,T)
        x = F.silu(self.final_bn(self.final_pw(x)))
        return x[:, :, 0, :]                                   # (B,feat,T)


class RepConv1d(nn.Module):
    """Depthwise RepConv: parallel depthwise branches in training,
    one fused depthwise conv after ``reparameterize()`` (eval mode)."""

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.channels, self.kernel = channels, kernel
        self.pad = kernel - 1  # causal left pad for odd kernels
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(channels, channels, kernel, groups=channels, bias=False),
                          nn.BatchNorm1d(channels))
            for _ in range(2)
        ])
        self.branch1x1 = nn.Sequential(
            nn.Conv1d(channels, channels, 1, groups=channels, bias=False),
            nn.BatchNorm1d(channels))
        self.fused = nn.Conv1d(channels, channels, kernel, groups=channels, bias=True)
        self.reparameterized = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.reparameterized:
            return F.silu(self.fused(_causal_pad_time(x, self.pad)))
        out = sum(b(_causal_pad_time(x, self.pad if b[0].kernel_size[0] == self.kernel else 0))
                  for b in self.branches)
        out = out + self.branch1x1(x)
        return F.silu(out)

    @torch.no_grad()
    def reparameterize(self) -> None:
        if self.reparameterized:
            return
        fused_w = torch.zeros_like(self.fused.weight)
        fused_b = torch.zeros_like(self.fused.bias)

        def fuse(seq: nn.Sequential, k: int) -> tuple[torch.Tensor, torch.Tensor]:
            conv, bn = seq[0], seq[1]
            w = conv.weight.clone()
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w = w * scale.view(-1, 1, 1)
            b = bn.bias - bn.running_mean * scale
            if k < self.kernel:  # causal-align 1x1 kernel: last tap = current frame
                w = F.pad(w, (self.kernel - k, 0))
            return w, b

        for seq in list(self.branches) + [self.branch1x1]:
            w, b = fuse(seq, seq[0].kernel_size[0])
            fused_w += w
            fused_b += b
        self.fused.weight.copy_(fused_w)
        self.fused.bias.copy_(fused_b)
        self.reparameterized = True


class RepBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, cap: float = 8.0):
        super().__init__()
        self.dw = RepConv1d(channels, kernel)
        self.pw = nn.Conv1d(channels, channels, 1, bias=False)
        self.pw_bn = nn.BatchNorm1d(channels)
        self.cap = cap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # bounded activations (RepCNN clip) in both training and fused paths,
        # so re-parameterisation is output-equivalent by construction
        y = torch.clamp(self.dw(x), -self.cap, self.cap)
        y = F.silu(self.pw_bn(self.pw(y)))
        return x + y


class RepCNNBackbone(nn.Module):
    def __init__(self, tau: int = 1, p_drop: float = 0.1, feat_dim: int = 48):
        super().__init__()
        c0 = 16 * tau
        self.stem = nn.Conv2d(1, c0, kernel_size=(5, 3), stride=(2, 1), bias=False)
        self.stem_bn = nn.BatchNorm2d(c0)
        self.down1 = nn.Conv2d(c0, c0, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), bias=False)
        self.down2 = nn.Conv2d(c0, c0, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), bias=False)
        blocks = []
        for k in (5, 7, 11, 13):
            for _ in range(2):
                blocks.append(RepBlock(c0, k))
        self.blocks = nn.Sequential(*blocks)
        self.proj = nn.Conv1d(c0, feat_dim, 1, bias=False)
        self.proj_bn = nn.BatchNorm1d(feat_dim)
        self.feat_dim = feat_dim

    def forward_features(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.unsqueeze(1)
        x = F.pad(x, (2, 0, 2, 2))
        x = F.silu(self.stem_bn(self.stem(x)))                 # F: 40->20
        x = F.silu(self.down1(x))                              # 20->10
        x = F.silu(self.down2(x))                              # 10->5
        x = x.mean(dim=2)                                      # (B,C,T)
        if self.training:
            x = F.dropout(x, p=0.0)  # dropout lives in RepBlock-free path; kept explicit
        x = self.blocks(x)
        return F.silu(self.proj_bn(self.proj(x)))

    @torch.no_grad()
    def reparameterize(self) -> None:
        for m in self.modules():
            if isinstance(m, RepConv1d):
                m.reparameterize()


class WakePlusModel(nn.Module):
    """Mel-in streaming wake detector. Output: per-frame logits (B, T)."""

    def __init__(self, backbone: str = "bcresnet", tau: int = 4, n_mels: int = 40,
                 p_drop: float = 0.1, feat_dim: int = 48):
        super().__init__()
        self.backbone_name = backbone
        self.tau = tau
        self.n_mels = n_mels
        self.backbone = (BCResNetBackbone(tau, p_drop, feat_dim) if backbone == "bcresnet"
                         else RepCNNBackbone(tau, p_drop, feat_dim))
        self.head = nn.Conv1d(feat_dim, 1, 1)
        self.feat_dim = feat_dim

    def forward_features(self, mel: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_features(mel)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(mel)
        return self.head(feats).squeeze(1)                     # (B,T)

    @torch.no_grad()
    def reparameterize(self) -> int:
        """Fuse RepConv branches (RepCNN only). Returns fused block count."""
        n = sum(isinstance(m, RepConv1d) for m in self.modules())
        if hasattr(self.backbone, "reparameterize"):
            self.backbone.reparameterize()
        return n

    def pooled_embedding(self, mel: torch.Tensor) -> torch.Tensor:
        """Mean-pooled frame features — distillation/pretraining target space."""
        return self.forward_features(mel).mean(dim=-1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class WakePlusWaveModel(nn.Module):
    """Wav-in wrapper (log-mel + backbone) for ONNX export to Edge targets."""

    def __init__(self, model: WakePlusModel, logmel: LogMel):
        super().__init__()
        self.logmel = logmel
        self.model = model

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.model(self.logmel(wav))


def build_model(cfg: dict) -> WakePlusModel:
    m = cfg.get("model", cfg)
    return WakePlusModel(
        backbone=m.get("backbone", "bcresnet"),
        tau=int(m.get("tau", 4)),
        n_mels=int(m.get("n_mels", 40)),
        p_drop=float(m.get("dropout", 0.1)),
    )


def build_logmel(cfg: dict) -> LogMel:
    m = cfg.get("model", cfg)
    return LogMel(
        n_mels=int(m.get("n_mels", 40)),
        n_fft=int(m.get("n_fft", 512)),
        window=int(m.get("window_samples", 400)),
        hop=int(m.get("hop_samples", 160)),
        sr=int(cfg.get("features", {}).get("sample_rate", 16000)),
        pre_emphasis=float(m.get("pre_emphasis", 0.97)),
    )
