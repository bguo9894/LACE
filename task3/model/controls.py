"""Parameter-matched simple fusion controls and sensitivity wrappers."""
import math
import torch
from torch import nn
from .model import ExperimentalFusionModel, Full_lattice_calibrated_fusion_model


class ConcatConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = {8: 10, 16: 20, 32: 40}[channels]
        self.net = nn.Sequential(nn.Conv2d(2*channels, hidden, 3, padding=1),
                                 nn.ReLU(), nn.Conv2d(hidden, channels, 1))
        self.maps = {}

    def forward(self, ir, evt):
        return self.net(torch.cat((ir, evt), 1))


class SpatialGateBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = {8: 11, 16: 21, 32: 40}[channels]
        self.gate = nn.Sequential(nn.Conv2d(2*channels, hidden, 3, padding=1),
                                  nn.ReLU(), nn.Conv2d(hidden, 2, 1))
        self.out = nn.Conv2d(channels, channels, 1)
        self.maps = {}

    def forward(self, ir, evt):
        w = self.gate(torch.cat((ir, evt), 1)).softmax(1)
        self.maps = {'reliability_ir': w[:, :1], 'reliability_evt': w[:, 1:]}
        return self.out(w[:, :1]*ir + w[:, 1:]*evt)


class ReliabilityAttentionBlock(nn.Module):
    """Per-pixel two-modality QK attention, with learned confidence as a prior."""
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
    def _fuse_features(self, output):
        features, maps = [], {}
        for level, block in enumerate(self.experimental_fusion_blocks):
            features.append(block(output['evif_feat_inf'][level], output['evif_feat_vis'][level]))
            for k, v in block.maps.items():
                maps.setdefault(k, []).append(v)
            block.maps = {}
        output['fused_img'] = self.fusion_dec(features)
        output.update(maps)
        return output


class Full_rebuttal_concat_model(_ControlModel):
    fusion_block_cls = ConcatConvBlock


class Full_rebuttal_spatial_gate_model(_ControlModel):
    fusion_block_cls = SpatialGateBlock


class Full_rebuttal_attention_model(_ControlModel):
    fusion_block_cls = ReliabilityAttentionBlock


class Full_rebuttal_lace_sensitivity_model(Full_lattice_calibrated_fusion_model):
    def __init__(self, unet_kwargs, tau=1e-3, reliability_floor=.7):
        super().__init__(unet_kwargs)
        if tau <= 0 or not 0 <= reliability_floor <= 1:
            raise ValueError('Invalid sensitivity scalar')
        for block in self.experimental_fusion_blocks:
            block.tau = tau
            block.reliability_floor = reliability_floor
