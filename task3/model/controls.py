"""Parameter-matched simple fusion controls and sensitivity wrappers.

Implements the baseline controls evaluated in Section "Experiments" ->
"Experimental Settings", "Main Result", and "Robustness Overview" (Table 2:
`Concat-conv`, `Spatial gating`, `Rel. attn.`), plus the scalar sensitivity
wrapper evaluated in "Ablation Studies and Analysis". Legacy `Full_rebuttal_*`
class names are preserved strictly for `strict=True` checkpoint compatibility.
"""
import math
import torch
from torch import nn
from .model import ExperimentalFusionModel, Full_lattice_calibrated_fusion_model


class ConcatConvBlock(nn.Module):
    """Concat-conv control fusion block (`Section "Experiments" -> "Robustness Overview"`, Table 2).

    Hidden widths `{8: 10, 16: 20, 32: 40}` parameter-match the active fusion parameter
    budget of `LatticeFusionBlock`.
    """

    def __init__(self, channels):
        super().__init__()
        # Hidden widths chosen to match LatticeFusionBlock active fusion parameter count (~130K total).
        hidden = {8: 10, 16: 20, 32: 40}[channels]
        self.net = nn.Sequential(nn.Conv2d(2*channels, hidden, 3, padding=1),
                                 nn.ReLU(), nn.Conv2d(hidden, channels, 1))
        self.maps = {}

    def forward(self, ir, evt):
        """Concatenate aligned IR/event features and project back to `channels`."""
        return self.net(torch.cat((ir, evt), 1))


class SpatialGateBlock(nn.Module):
    """Spatial gating control block (`Section "Experiments" -> "Robustness Overview"`, Table 2).

    Hidden widths `{8: 11, 16: 21, 32: 40}` parameter-match `LatticeFusionBlock`; uses a
    2-channel spatial softmax gate to convex-combine `ir` and `evt` features before a 1x1 projection.
    """

    def __init__(self, channels):
        super().__init__()
        # Hidden widths chosen to match LatticeFusionBlock active fusion parameter count.
        hidden = {8: 11, 16: 21, 32: 40}[channels]
        self.gate = nn.Sequential(nn.Conv2d(2*channels, hidden, 3, padding=1),
                                  nn.ReLU(), nn.Conv2d(hidden, 2, 1))
        self.out = nn.Conv2d(channels, channels, 1)
        self.maps = {}

    def forward(self, ir, evt):
        """Predict normalized 2-modality spatial weights and mix aligned features."""
        w = self.gate(torch.cat((ir, evt), 1)).softmax(1)
        self.maps = {'reliability_ir': w[:, :1], 'reliability_evt': w[:, 1:]}
        return self.out(w[:, :1]*ir + w[:, 1:]*evt)


class ReliabilityAttentionBlock(nn.Module):
    """Reliability-weighted attention control (`Section "Experiments" -> "Robustness Overview"`, Table 2).

    Per-pixel two-modality scaled QK attention whose logits are shifted by log learned confidence
    before softmax normalization (hidden width `channels + 1` to match `LatticeFusionBlock`).
    """

    def __init__(self, channels):
        super().__init__()
        self.confidence = nn.Sequential(nn.Conv2d(2*channels, channels+1, 3, padding=1),
                                       nn.ReLU(), nn.Conv2d(channels+1, 2, 1), nn.Sigmoid())
        self.query = nn.Conv2d(2*channels, channels, 1)
        self.key = nn.Conv2d(channels, channels, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        self.scale = math.sqrt(channels)
        self.maps = {}

    def forward(self, ir, evt):
        """Compute log-confidence-biased attention weights and fuse `ir`/`evt` values."""
        pair = torch.cat((ir, evt), 1)
        r = self.confidence(pair)
        q = self.query(pair)
        logits = torch.cat(((q*self.key(ir)).sum(1, keepdim=True),
                            (q*self.key(evt)).sum(1, keepdim=True)), 1)/self.scale
        w = (logits + r.clamp_min(1e-6).log()).softmax(1)
        self.maps = {'reliability_ir': r[:, :1], 'reliability_evt': r[:, 1:],
                     'attention_ir': w[:, :1], 'attention_evt': w[:, 1:]}
        return self.out(w[:, :1]*self.value(ir) + w[:, 1:]*self.value(evt))


class _ControlModel(ExperimentalFusionModel):
    """Shared multi-scale Task 3 wrapper for control fusion blocks, decoding via `D_fuse` (Eq. (20))."""

    def _fuse_features(self, output):
        """Run control blocks across S=3 aligned scales, collect diagnostic maps, and decode Eq. (20)."""
        features, maps = [], {}
        for level, block in enumerate(self.experimental_fusion_blocks):
            features.append(block(output['evif_feat_inf'][level], output['evif_feat_vis'][level]))
            for k, v in block.maps.items():
                maps.setdefault(k, []).append(v)
            block.maps = {}
        # Eq. (20): Shared Multi-Scale Fusion Decoder D_fuse.
        output['fused_img'] = self.fusion_dec(features)
        output.update(maps)
        return output


class Full_rebuttal_concat_model(_ControlModel):
    """Task 3 `Concat-conv` control model (Table 2; legacy name kept for checkpoint loading)."""

    fusion_block_cls = ConcatConvBlock


class Full_rebuttal_spatial_gate_model(_ControlModel):
    """Task 3 `Spatial gate` control model (Table 2; legacy name kept for checkpoint loading)."""

    fusion_block_cls = SpatialGateBlock


class Full_rebuttal_attention_model(_ControlModel):
    """Task 3 `Rel. attn.` control model (Table 2; legacy name kept for checkpoint loading)."""

    fusion_block_cls = ReliabilityAttentionBlock


class Full_rebuttal_lace_sensitivity_model(Full_lattice_calibrated_fusion_model):
    """LACE dev-set sensitivity wrapper (`Section "Experiments" -> "Ablation Studies and Analysis"`).

    Overrides Soft Meet/Join smoothing `tau` in Eqs. (10)-(11) (`tau in {1e-4, 1e-3, 1e-2}`)
    and Joint Spatial Gating floor `rho` in Eq. (9) (`rho in {0.5, 0.7, 0.9}`).
    Legacy class name kept for checkpoint compatibility.
    """

    def __init__(self, unet_kwargs, tau=1e-3, reliability_floor=.7):
        super().__init__(unet_kwargs)
        if tau <= 0 or not 0 <= reliability_floor <= 1:
            raise ValueError('Invalid sensitivity scalar')
        for block in self.experimental_fusion_blocks:
            block.tau = tau
            block.reliability_floor = reliability_floor
