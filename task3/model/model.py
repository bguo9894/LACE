import numpy as np
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
# local modules

from .model_util import CropParameters, recursive_clone
from .base.base_model import BaseModel

from .unet import UNetFlow, WNet, UNetFlowNoRecur, UNetRecurrent, UNet, UNetFlow_encoder_backward, UNetFlow_encoder_forward, UNetFlowNoRecur_vis, CorrFeatSplittingModules, DConvModules, TempCrossAttnModules, LSTMEncoder, CTCA_stages
from .submodules import ResidualBlock, ConvGRU, ConvLayer
from utils.color_utils import merge_channels_into_color_image

from .legacy import FireNet_legacy
from .ref_EFNet_arch import EFNet
from .evif_arch import ConvEncoder, ConvDecoder, DepthwiseSeparableConv, FusionTransformers, MI_Minimization_reg, MI_Maximization_reg

class LatticeFusionBlock(nn.Module):
    """Scale-specific LACE Fusion Block and consistency regularizer.

    Implements Section "Methodology" -> "LACE Fusion Block", Eqs. (6)-(19), and
    Section "Methodology" -> "Lattice-Inspired Consistency Regularization", Eqs. (21)-(27).
    """

    def __init__(
            self,
            channels,
            tau=1e-3,
            use_reliability=True,
            use_meet=True,
            use_join=True,
            reliability_floor=0.0,
            reliability_bias=0.0,
            meet_weight=1.0,
            join_weight=1.0):
        super().__init__()
        self.tau = tau
        self.use_reliability = use_reliability
        self.use_meet = use_meet
        self.use_join = use_join
        self.reliability_floor = reliability_floor
        self.meet_weight = meet_weight
        self.join_weight = join_weight
        # Eq. (6): 1x1 convolutions before sigmoid for Bounded Evidence Projection E_m^s.
        self.inf_evidence = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.vis_evidence = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        # Eqs. (7)-(8): Two-layer Joint Spatial Gating head (3x3 + ReLU -> 1x1 + Sigmoid).
        self.reliability = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 2, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        # Eq. (8): Initialize output gate logits bias b_{r,1x1}^s (2.0 in proposed LACE).
        nn.init.constant_(self.reliability[2].bias, reliability_bias)
        # Eq. (19): Scale-level branch merge M_s([J_tilde^s; C_tilde^s]).
        self.merge = nn.Sequential(
            DepthwiseSeparableConv(2 * channels, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        )

    def soft_meet(self, x, y):
        """Shifted Soft Meet operator (x /\\_tau y); Section "Methodology" -> "LACE Fusion Block", Eq. (10).

        Symmetric by construction (Eq. (12)), bounded inwardly within min(x, y) + tau/2
        (Eq. (13)), and exactly idempotent (x /\\_tau x = x, Eq. (14)).
        """
        return 0.5 * (x + y - torch.sqrt((x - y) ** 2 + self.tau ** 2) + self.tau)

    def soft_join(self, x, y):
        """Shifted Soft Join operator (x \\/_tau y); Section "Methodology" -> "LACE Fusion Block", Eq. (11).

        Symmetric by construction (Eq. (12)), bounded inwardly within [max(x, y) - tau/2, max(x, y)]
        (Eq. (13)), and exactly idempotent (x \\/_tau x = x, Eq. (14)).
        """
        return 0.5 * (x + y + torch.sqrt((x - y) ** 2 + self.tau ** 2) - self.tau)

    def lattice_regularization(self, inf_e, vis_e, inf_r, vis_r, common, joined):
        """Per-scale lattice consistency loss L_lat^s; Section "Methodology" -> "Lattice-Inspired Consistency Regularization", Eqs. (21)-(27).

        Note: By Eq. (14), `idempotency` is identically zero with zero optimization gradient
        and is kept inline for compatibility; active penalties are absorption (Eq. (24) over Pi
        in Eq. (23)), boundedness (Eq. (25)), and partial-order consistency (Eq. (26)).
        """
        # Eq. (14): Read-only idempotency check (zero value and zero gradient by construction).
        inf_self_meet = self.soft_meet(inf_e, inf_e)
        vis_self_meet = self.soft_meet(vis_e, vis_e)
        inf_self_join = self.soft_join(inf_e, inf_e)
        vis_self_join = self.soft_join(vis_e, vis_e)

        idempotency = (
            F.l1_loss(inf_self_meet, inf_e) +
            F.l1_loss(vis_self_meet, vis_e) +
            F.l1_loss(inf_self_join, inf_e) +
            F.l1_loss(vis_self_join, vis_e)
        )
        # Eq. (24): Absorption residual L_abs^s evaluated in both modality orders Pi (Eq. (23), d_1 in Eq. (21)).
        absorption = (
            F.l1_loss(self.soft_meet(inf_e, self.soft_join(inf_e, vis_e)), inf_e) +
            F.l1_loss(self.soft_join(inf_e, self.soft_meet(inf_e, vis_e)), inf_e) +
            F.l1_loss(self.soft_meet(vis_e, self.soft_join(vis_e, inf_e)), vis_e) +
            F.l1_loss(self.soft_join(vis_e, self.soft_meet(vis_e, inf_e)), vis_e)
        )
        # Eq. (25): Boundedness residual L_bnd^s using positive hinge average r(.) (Eq. (22)).
        boundedness = (
            F.relu(common - inf_e).mean() +
            F.relu(common - vis_e).mean() +
            F.relu(inf_r - joined).mean() +
            F.relu(vis_r - joined).mean()
        )
        # Eq. (26): Partial-order consistency L_ord^s = r(C^s - J^s).
        partial_order = F.relu(common - joined).mean()
        # Eq. (27): Sum to per-scale L_lat^s = L_abs^s + L_bnd^s + L_ord^s.
        return idempotency + absorption + boundedness + partial_order

    def forward(self, inf_feat, vis_feat):
        """Forward pass of one scale-specific LACE Fusion Block (Eqs. (6)-(19), (27))."""
        # Eq. (6): Bounded Evidence Projection E_m^s in (0, 1).
        inf_e = torch.sigmoid(self.inf_evidence(inf_feat))
        vis_e = torch.sigmoid(self.vis_evidence(vis_feat))
        # Eqs. (7)-(8): Joint Spatial Gating raw responses Q_ir^s, Q_vis^s.
        rel = self.reliability(torch.cat((inf_feat, vis_feat), dim=1))
        rel_inf = rel[:, 0:1, :, :]
        rel_vis = rel[:, 1:2, :, :]
        # Eq. (9): Apply floor rho so R_m^s = rho + (1 - rho) * Q_m^s.
        if self.reliability_floor > 0.0:
            rel_inf = self.reliability_floor + (1.0 - self.reliability_floor) * rel_inf
            rel_vis = self.reliability_floor + (1.0 - self.reliability_floor) * rel_vis
        # Section "Experiments" -> "Ablation Studies and Analysis" (Table 3, w/o Rel.): fix R_m^s = 1.
        if not self.use_reliability:
            rel_inf = torch.ones_like(rel_inf)
            rel_vis = torch.ones_like(rel_vis)

        # Eq. (15): Gated modality evidence E_bar_m^s = E_m^s * R_m^s.
        inf_r = inf_e * rel_inf
        vis_r = vis_e * rel_vis
        # Eq. (16): Soft Meet (Common Evidence) C^s.
        common = self.soft_meet(inf_e, vis_e) * self.soft_meet(rel_inf, rel_vis)
        # Eq. (17): Soft Join (Reliable Union Evidence) J^s.
        joined = self.soft_join(inf_r, vis_r)
        # Compute L_lat^s before optional branch zeroing in w/o C and w/o J ablations (Table 3).
        lattice_loss = self.lattice_regularization(
            inf_e, vis_e, inf_r, vis_r, common, joined
        )
        # Section "Experiments" -> "Ablation Studies and Analysis" (Table 3, w/o C / w/o J).
        if not self.use_meet:
            common = torch.zeros_like(common)
        if not self.use_join:
            joined = torch.zeros_like(joined)
        # Eq. (18): Branch scaling C_tilde^s = lambda_C * C^s, J_tilde^s = lambda_J * J^s (default 1.0).
        common = self.meet_weight * common
        joined = self.join_weight * joined
        # Eq. (19): Scale fusion M_s([J_tilde^s; C_tilde^s]).
        fused = self.merge(torch.cat((joined, common), dim=1))

        diagnostics = {
            'meet': common,
            'join': joined,
            'evidence_inf': inf_e,
            'evidence_vis': vis_e,
            'reliability_inf': rel_inf,
            'reliability_vis': rel_vis
        }
        return fused, lattice_loss, diagnostics

def copy_states(states):
    """
    LSTM states: [(torch.tensor, torch.tensor), ...]
    GRU states: [torch.tensor, ...]
    """
    if states[0] is None:
        return copy.deepcopy(states)
    return recursive_clone(states)


class ColorNet(BaseModel):
    """
    Split the input events into RGBW channels and feed them to an existing
    recurrent model with states.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.channels = {'R': [slice(0, None, 2), slice(0, None, 2)],
                         'G': [slice(0, None, 2), slice(1, None, 2)],
                         'B': [slice(1, None, 2), slice(1, None, 2)],
                         'W': [slice(1, None, 2), slice(0, None, 2)],
                         'grayscale': [slice(None), slice(None)]}
        self.prev_states = {k: self.model.states for k in self.channels}

    def reset_states(self):
        self.model.reset_states()

    @property
    def num_encoders(self):
        return self.model.num_encoders

    def forward(self, event_tensor):
        """
        :param event_tensor: N x num_bins x H x W
        :return: output dict with RGB image taking values in [0, 1], and
                 displacement within event_tensor.
        """
        height, width = event_tensor.shape[-2:]
        crop_halfres = CropParameters(int(width / 2), int(height / 2), self.model.num_encoders)
        crop_fullres = CropParameters(width, height, self.model.num_encoders)
        color_events = {}
        reconstructions_for_each_channel = {}
        for channel, s in self.channels.items():
            color_events = event_tensor[:, :, s[0], s[1]]
            if channel == 'grayscale':
                color_events = crop_fullres.pad(color_events)
            else:
                color_events = crop_halfres.pad(color_events)
            self.model.states = self.prev_states[channel]
            img = self.model(color_events)['image']
            self.prev_states[channel] = self.model.states
            if channel == 'grayscale':
                img = crop_fullres.crop(img)
            else:
                img = crop_halfres.crop(img)
            img = img[0, 0, ...].cpu().numpy()
            img = np.clip(img * 255, 0, 255).astype(np.uint8)
            reconstructions_for_each_channel[channel] = img
        image_bgr = merge_channels_into_color_image(reconstructions_for_each_channel)  # H x W x 3
        return {'image': image_bgr}


class WFlowNet(BaseModel):
    """
    Recurrent, UNet-like architecture where each encoder is followed by a ConvLSTM or ConvGRU.
    """
    def __init__(self, unet_kwargs):
        super().__init__()
        self.num_bins = unet_kwargs['num_bins']  # legacy
        self.num_encoders = unet_kwargs['num_encoders']  # legacy
        self.wnet = WNet(unet_kwargs)

    def reset_states(self):
        self.wnet.states = [None] * self.wnet.num_encoders

    @property
    def states(self):
        return copy_states(self.wnet.states)

    @states.setter
    def states(self, states):
        self.wnet.states = states

    def forward(self, event_tensor):
        """
        :param event_tensor: N x num_bins x H x W
        :return: output dict with image taking values in [0,1], and
                 displacement within event_tensor.
        """
        output_dict = self.wnet.forward(event_tensor)
        return output_dict


class FlowNet(BaseModel):
    """
    Recurrent, UNet-like architecture where each encoder is followed by a ConvLSTM or ConvGRU.
    """
    def __init__(self, unet_kwargs):
        super().__init__()
        ks_bak = unet_kwargs['kernel_size']
        unet_kwargs['kernel_size'] = 5
        self.num_bins = unet_kwargs['num_bins']  # legacy
        self.num_encoders = unet_kwargs['num_encoders']  # legacy
        self.unetflow = UNetFlow(unet_kwargs)
        unet_kwargs['kernel_size'] = ks_bak

    @property
    def states(self):
        return copy_states(self.unetflow.states)

    @states.setter
    def states(self, states):
        self.unetflow.states = states

    def reset_states(self):
        self.unetflow.states = [None] * self.unetflow.num_encoders

    def forward(self, event_tensor, state1, state2, state3):
        """
        :param event_tensor: N x num_bins x H x W
        :return: output dict with image taking values in [0,1], and
                 displacement within event_tensor.
        """
        output_dict = self.unetflow.forward(event_tensor,state1, state2, state3)
        return output_dict


class FlowNetNoRecur(BaseModel):
    """
    UNet-like architecture without recurrent units
    """
    def __init__(self, unet_kwargs):
        super().__init__()
        self.num_bins = unet_kwargs['num_bins']  # legacy
        self.num_encoders = unet_kwargs['num_encoders']  # legacy
        self.unetflow = UNetFlowNoRecur(unet_kwargs)

    def reset_states(self):
        pass

    def forward(self, event_tensor):
        """
        :param event_tensor: N x num_bins x H x W
        :return: output dict with image taking values in [0,1], and
                 displacement within event_tensor.
        """
        output_dict = self.unetflow.forward(event_tensor)
        return output_dict


class E2VIDRecurrent(BaseModel):
    """
    Compatible with E2VID_lightweight
    Recurrent, UNet-like architecture where each encoder is followed by a ConvLSTM or ConvGRU.
    """
    def __init__(self, unet_kwargs):
        super().__init__()
        self.num_bins = unet_kwargs['num_bins']  # legacy
        self.num_encoders = unet_kwargs['num_encoders']  # legacy
        self.unetrecurrent = UNetRecurrent(unet_kwargs)

    @property
    def states(self):
        return copy_states(self.unetrecurrent.states)

    @states.setter
    def states(self, states):
        self.unetrecurrent.states = states

    def reset_states(self):
        self.unetrecurrent.states = [None] * self.unetrecurrent.num_encoders

    def forward(self, event_tensor):
        """
        :param event_tensor: N x num_bins x H x W
        :return: output dict with image taking values in [0,1], and
                 displacement within event_tensor.
        """
        output_dict = self.unetrecurrent.forward(event_tensor)
        return output_dict


class EVFlowNet(BaseModel):
    """
    Model from the paper: "EV-FlowNet: Self-Supervised Optical Flow for Event-based Cameras", Zhu et al. 2018.
    Pytorch adaptation of https://github.com/daniilidis-group/EV-FlowNet/blob/master/src/model.py (may differ slightly)
    """
    def __init__(self, unet_kwargs):
        super().__init__()
        # put 'hardcoded' EVFlowNet parameters here
        EVFlowNet_kwargs = {
            'base_num_channels': 32, # written as '64' in EVFlowNet tf code
            'num_encoders': 4,
            'num_residual_blocks': 2,  # transition
            'num_output_channels': 2,  # (x, y) displacement
            'skip_type': 'concat',
            'norm': None,
            'use_upsample_conv': True,
            'kernel_size': 3,
            'channel_multiplier': 2
            }
        unet_kwargs.update(EVFlowNet_kwargs)

        self.num_bins = unet_kwargs['num_bins']  # legacy
        self.num_encoders = unet_kwargs['num_encoders']  # legacy
        self.unet = UNet(unet_kwargs)

    def reset_states(self):
        pass

    def forward(self, event_tensor):
        """
        :param event_tensor: N x num_bins x H x W
        :return: output dict with N x 2 X H X W (x, y) displacement within event_tensor.
        """
        flow = self.unet.forward(event_tensor)
        # to make compatible with our training/inference code that expects an image, make a dummy image.
        return {'flow': flow, 'image': 0 * flow[..., 0:1, :, :]}


class FireNet(BaseModel):
    """
    Refactored version of model from the paper: "Fast Image Reconstruction with an Event Camera", Scheerlinck et. al., 2019.
    The model is essentially a lighter version of E2VID, which runs faster (~2-3x faster) and has considerably less parameters (~200x less).
    However, the reconstructions are not as high quality as E2VID: they suffer from smearing artefacts, and initialization takes longer.
    """
    def __init__(self, num_bins=5, base_num_channels=16, kernel_size=3, unet_kwargs={}):
        super().__init__()
        if unet_kwargs:  # legacy compatibility - modern config should not have unet_kwargs
            num_bins = unet_kwargs.get('num_bins', num_bins)
            base_num_channels = unet_kwargs.get('base_num_channels', base_num_channels)
            kernel_size = unet_kwargs.get('kernel_size', kernel_size)
        self.num_bins = num_bins
        padding = kernel_size // 2
        self.head = ConvLayer(self.num_bins, base_num_channels, kernel_size, padding=padding)
        self.G1 = ConvGRU(base_num_channels, base_num_channels, kernel_size)
        self.R1 = ResidualBlock(base_num_channels, base_num_channels)
        self.G2 = ConvGRU(base_num_channels, base_num_channels, kernel_size)
        self.R2 = ResidualBlock(base_num_channels, base_num_channels)
        self.pred = ConvLayer(base_num_channels, out_channels=1, kernel_size=1, activation=None)
        self.num_encoders = 0  # needed by image_reconstructor.py
        self.num_recurrent_units = 2
        self.reset_states()

    @property
    def states(self):
        return copy_states(self._states)

    @states.setter
    def states(self, states):
        self._states = states

    def reset_states(self):
        self._states = [None] * self.num_recurrent_units

    def forward(self, x):
        """
        :param x: N x num_input_channels x H x W event tensor
        :return: N x num_output_channels x H x W image
        """
        x = self.head(x)
        x = self.G1(x, self._states[0])
        self._states[0] = x
        x = self.R1(x)
        x = self.G2(x, self._states[1])
        self._states[1] = x
        x = self.R2(x)
        return {'image': self.pred(x)}


class FlowNet_deblur_evt(BaseModel):
    """
    Recurrent, UNet-like architecture where each encoder is followed by a ConvLSTM or ConvGRU.
    just have encoders, it have two encoders (forward and backward)
    forming a bi-directional event representation
    """
    def __init__(self, unet_kwargs):
        super().__init__()
        self.num_bins = unet_kwargs['num_bins']  # legacy
        self.num_encoders = unet_kwargs['num_encoders']  # legacy
        num_bins_bak = unet_kwargs['num_bins']
        unet_kwargs['num_bins'] = 2 # each time takes 2 bins as input
        self.evt_encoder_backward = UNetFlow_encoder_backward(unet_kwargs)
        self.evt_encoder_forward  = UNetFlow_encoder_forward(unet_kwargs)
        unet_kwargs['num_bins'] = num_bins_bak

    @property
    def states(self):
        return (copy_states(self.evt_encoder_backward.states), copy_states(self.evt_encoder_forward.states))

    @states.setter
    def states(self, states_b, states_f):
        self.evt_encoder_backward.states = states_b
        self.evt_encoder_forward.states = states_f

    def reset_states(self):
        self.evt_encoder_backward.states = [None] * self.evt_encoder_backward.num_encoders
        self.evt_encoder_forward.states = [None] * self.evt_encoder_forward.num_encoders

    def forward(self, event_tensor):
        """
        :param event_tensor: N x num_bins x H x W
        num_bins are 2*K channels that has
        [T0_pos, T1_pos, T2_pos, ...TK_pos, T0_neg, ...TK_neg}
        each time we take [Ti_pos, Ti_neg] as input
        perform a backward prop first
        then perform a forward prop
        :return: output dict with evt features"""
        nc = event_tensor.shape[1]
        nt = nc // 2
        pos_evt_tensor = event_tensor[:,0:nt,:,:]
        neg_evt_tensor = event_tensor[:,nt:,:,:]
        
        # performing backward prop first
        backward_feat = [None] * nt
        for i in range(nt-1, -1, -1):
            pos_bin = pos_evt_tensor[:,i:i+1,:,:]
            neg_bin = neg_evt_tensor[:,i:i+1,:,:]
            evt_input = torch.cat((pos_bin,neg_bin),1)
            output_dict = self.evt_encoder_backward.forward(evt_input)
            backward_feat[i] = output_dict['evt_feat']

        forward_feat = [None] * nt
        for i in range(0, nt, 1):
            pos_bin = pos_evt_tensor[:,i:i+1,:,:]
            neg_bin = neg_evt_tensor[:,i:i+1,:,:]
            evt_input = torch.cat((pos_bin,neg_bin),1)
            output_dict = self.evt_encoder_forward.forward(evt_input, backward_feat[i])
            forward_feat[i] = output_dict['evt_feat']


        # take the last timestamp's forward feat as output
        output_dict = {'evt_feat':forward_feat[-1]}

        return output_dict

class FlowNet_deblur_vis(BaseModel):
    """
    UNet-like architecture without recurrent units
    """
    def __init__(self, unet_kwargs):
        super().__init__()
        self.num_bins = 1 # just take one channel blur infrared input
        self.num_encoders = unet_kwargs['num_encoders']  # legacy
        num_bins_bak = unet_kwargs['num_bins']
        unet_kwargs['num_bins'] = 1 # each time takes 1 bins as input
        self.unetflow = UNetFlowNoRecur_vis(unet_kwargs)
        unet_kwargs['num_bins'] = num_bins_bak

    def reset_states(self):
        pass

    def forward(self, blur, evt_rec_feats, evt_deblur_feats):
        """
        :param event_tensor: N x num_bins x H x W
        :return: output dict with image taking values in [0,1], and
                 displacement within event_tensor.
        """
        output_dict = self.unetflow.forward(blur, evt_rec_feats, evt_deblur_feats)
        return output_dict


class Full_fusion_model(BaseModel):
    """
    UNet-like architecture without recurrent units
    """
    def __init__(self, unet_kwargs):
        super().__init__()
        self.efnet = EFNet(**unet_kwargs['EFNet_args'])
        del unet_kwargs['EFNet_args']
        self.num_bins = unet_kwargs['num_bins']  # legacy
        self.num_encoders = unet_kwargs['num_encoders']  # legacy
        # since evt rec net uses sum, not concat
        skip_type_bak = unet_kwargs['skip_type']
        unet_kwargs['skip_type'] = 'sum'
        self.model_evt_rec = FlowNet(unet_kwargs)
        unet_kwargs['skip_type'] = skip_type_bak

        self.forward_rnn_encoder     = LSTMEncoder(self.model_evt_rec,self.efnet)
        self.backward_rnn_encoder    = LSTMEncoder(self.model_evt_rec,self.efnet)
        self.CTCA_evt_rec_evt_deblur = CTCA_stages(self.model_evt_rec,self.efnet)

        self.fusion_enc_vis = ConvEncoder(input_nc=1)
        self.fusion_enc_inf = ConvEncoder(input_nc=1)
        self.fusion_dec     = ConvDecoder(output_nc=1)
        self.align_dws_conv_inf = nn.ModuleList()

        for i in range(self.fusion_enc_inf.num_blocks+1):
            pretask_nc = self.forward_rnn_encoder.efnet_num_channels[i]
            encoder_nc = self.fusion_enc_inf.channels[i]
            total_nc = pretask_nc + encoder_nc 
            self.align_dws_conv_inf.append(DepthwiseSeparableConv(total_nc, self.fusion_enc_inf.channels[i]))
        
        self.align_dws_conv_vis = nn.ModuleList()
        for i in range(self.fusion_enc_vis.num_blocks+1):
            pretask_nc = self.model_evt_rec.unetflow.encoder_input_sizes[i]
            encoder_nc = self.fusion_enc_vis.channels[i]
            total_nc = pretask_nc + encoder_nc 
            self.align_dws_conv_vis.append(DepthwiseSeparableConv(total_nc, self.fusion_enc_vis.channels[i]))

        self.fusion_transformers = nn.ModuleList()
        window_sizes = [8, 4, 2]
        for i in range(self.fusion_enc_vis.num_blocks+1):
            dim = self.fusion_enc_vis.channels[i]
            self.fusion_transformers.append(FusionTransformers(dim, img_size=256, patch_size=16, embed_dim=dim, window_size=window_sizes[i])) 
        
        self.mi_minimizers = nn.ModuleList()
        input_sizes = [128, 64, 32]
        latent_sizes = [6, 6, 6]
        for i in range(self.fusion_enc_vis.num_blocks+1):
            dim = self.fusion_enc_vis.channels[i]
            self.mi_minimizers.append(MI_Minimization_reg(dim, dim, latent_sizes[i], input_size=input_sizes[i]))

        self.mi_maximizers_inf = nn.ModuleList()
        self.mi_maximizers_vis = nn.ModuleList()
        input_sizes = [256, 128, 64]
        latent_sizes = [256,128,64]
        for i in range(self.fusion_enc_vis.num_blocks+1):
            if i > 0:
                continue
            dim = self.fusion_enc_vis.channels[i]
            sobel = False
            self.mi_maximizers_inf.append(MI_Maximization_reg(dim, dim, latent_sizes[i], input_size=input_sizes[i], sobel=sobel))
            self.mi_maximizers_vis.append(MI_Maximization_reg(dim, dim, latent_sizes[i], input_size=input_sizes[i], sobel=sobel))


    def reset_states(self):
        self.model_evt_rec.reset_states()
        pass

    def fusion_trainable_modules(self):
        return [
            self.fusion_enc_vis,
            self.fusion_enc_inf,
            self.fusion_dec,
            self.align_dws_conv_inf,
            self.align_dws_conv_vis,
            self.fusion_transformers,
            self.mi_minimizers,
            self.mi_maximizers_inf,
            self.mi_maximizers_vis,
        ]

    def _extract_evif_features(self, blur, deblur_evt_bin, rec_history_evt_bins, rec_prev_history_evt_bins):
        """
        Shared task-3 pre-task path for ablation models.
        Keeps event reconstruction and IR deblurring fixed, then returns aligned
        fusion features at the same boundary used by baseline MI fusion.
        """
        with torch.no_grad():
            states_1 = None
            states_2 = None
            states_3 = None
            all_time_evt_rec_feats = []

            for i in range(rec_prev_history_evt_bins.shape[1]):
                input_bin = rec_prev_history_evt_bins[:, i, :, :, :]
                output_dict = self.model_evt_rec.forward(input_bin, states_1, states_2, states_3)
                states_1 = output_dict['state1']
                states_2 = output_dict['state2']
                states_3 = output_dict['state3']

            evt_rec_feats_i = [f.detach() for f in output_dict['evt_feat']]
            all_time_evt_rec_feats.append(evt_rec_feats_i)

            evt_rec_mid_T_rec_res = None
            evt_rec_mid_T_dec_feat = None
            for i in range(rec_history_evt_bins.shape[1]):
                input_bin = rec_history_evt_bins[:, i, :, :, :]
                output_dict = self.model_evt_rec.forward(input_bin, states_1, states_2, states_3)
                evt_rec_feats_i = output_dict['evt_feat']
                states_1 = output_dict['state1']
                states_2 = output_dict['state2']
                states_3 = output_dict['state3']
                all_time_evt_rec_feats.append([f.detach() for f in evt_rec_feats_i])
                if i == ((rec_history_evt_bins.shape[1] // 2) - 1):
                    evt_rec_mid_T_rec_res = output_dict['image']
                    evt_rec_mid_T_dec_feat = output_dict['decoder_feats']

            stage_T_feats = []
            for i in range(len(all_time_evt_rec_feats[0])):
                stage_i_T_feats = []
                for j in range(len(all_time_evt_rec_feats)):
                    stage_i_T_feats.append(all_time_evt_rec_feats[j][i])
                stage_T_feats.append(torch.stack(stage_i_T_feats, 1))

            RNN_f = []
            for i in range(len(stage_T_feats)):
                fwd_RNN_f = self.forward_rnn_encoder(stage_T_feats[i], i)
                bwd_RNN_f = self.backward_rnn_encoder(stage_T_feats[i], i, reverse=True)
                RNN_f.append(torch.cat((fwd_RNN_f, bwd_RNN_f), 1))

            ef_evt_f = self.efnet.forward_evt(deblur_evt_bin)
            merged_evt_feats = []
            for i in range(len(stage_T_feats)):
                merged_evt_feats.append(self.CTCA_evt_rec_evt_deblur(RNN_f[i], ef_evt_f[i], i))

            if blur.shape[1] == 1:
                blur = torch.cat((blur, blur, blur), 1)

            ef_f = self.efnet.forward_before_enc(blur, merged_evt_feats)
            for i in range(self.forward_rnn_encoder.num_stages):
                ef_f = self.efnet.forward_enc_stage(ef_f, i)

            [out_1, out_2, inf_dec_feats] = self.efnet.forward_rest(ef_f)
            output_dict = {
                'sharp_inf_img': out_2,
                'inf_dec_feats': inf_dec_feats,
                'evt_rec_img': evt_rec_mid_T_rec_res,
                'evt_rec_dec_feats': evt_rec_mid_T_dec_feat
            }

        img_inf = output_dict['sharp_inf_img']
        img_vis = output_dict['evt_rec_img']
        pre_task_feat_inf = output_dict['inf_dec_feats']
        pre_task_feat_vis = output_dict['evt_rec_dec_feats']

        if img_inf.shape[1] == 3:
            img_inf = torch.mean(img_inf, 1, keepdim=True)
            output_dict['sharp_inf_img'] = img_inf
        fusion_enc_feat_inf = self.fusion_enc_inf.get_resblock_features(img_inf)

        if img_vis.shape[1] == 3:
            img_vis = torch.mean(img_vis, 1, keepdim=True)
            output_dict['evt_rec_img'] = img_vis
        fusion_enc_feat_vis = self.fusion_enc_vis.get_resblock_features(img_vis)

        cat_feat_inf = []
        cat_feat_vis = []
        for i in range(len(fusion_enc_feat_inf)):
            cat_feat_inf.append(torch.cat((pre_task_feat_inf[len(fusion_enc_feat_inf) - 1 - i], fusion_enc_feat_inf[i]), 1))
            cat_feat_vis.append(torch.cat((pre_task_feat_vis[len(fusion_enc_feat_inf) - 1 - i], fusion_enc_feat_vis[i]), 1))

        evif_feat_inf = []
        evif_feat_vis = []
        for i in range(len(cat_feat_inf)):
            evif_feat_inf.append(self.align_dws_conv_inf[i](cat_feat_inf[i]))
            evif_feat_vis.append(self.align_dws_conv_vis[i](cat_feat_vis[i]))

        output_dict['evif_feat_inf'] = evif_feat_inf
        output_dict['evif_feat_vis'] = evif_feat_vis
        output_dict['fusion_enc_feat_inf'] = fusion_enc_feat_inf
        output_dict['fusion_enc_feat_vis'] = fusion_enc_feat_vis
        return output_dict

    
    def forward(self, blur, deblur_evt_bin, rec_history_evt_bins, rec_prev_history_evt_bins):
        """
        blur: blurry infrared
        deblur_evt_bin: evt voxel corresponding to the exposure time of the blurry infrared
        rec_history_evt_bins: several (set to 6 in dataset) event voxels corresponding to the current exposure  windows, shape [N, K, C, H, W], K is history size
        rec_prev_history_evt_bins: several (set to 20 in dataset) history event voxels corresponding to the history reconstruction windows, shape [N, K, C, H, W], K is history size
        """
        # self.reset_states() # this is run in trainer.py
        # first we calculate recurrent event rec features
        with torch.no_grad():
            states_1 = None 
            states_2 = None 
            states_3 = None 
            all_time_evt_rec_feats = [] # a list of T small lists, each list contains K feats
            # we shall first do few rounds of warm up using the prev evt voxel
            for i in range(rec_prev_history_evt_bins.shape[1]):
                input_bin = rec_prev_history_evt_bins[:,i,:,:,:]
                output_dict = self.model_evt_rec.forward(input_bin, states_1, states_2, states_3)
                states_1 = output_dict['state1']
                states_2 = output_dict['state2']
                states_3 = output_dict['state3']
            # we need the last feat in prev_history
            evt_rec_feats_i = output_dict['evt_feat']
            evt_rec_feats_i = [f.detach() for f in evt_rec_feats_i]
            all_time_evt_rec_feats.append(evt_rec_feats_i)
            # then we get the evt rec features corresponding to the blurry frame's exposure window
            evt_rec_mid_T_rec_res = None
            evt_rec_mid_T_feat = None
            for i in range(rec_history_evt_bins.shape[1]):
                input_bin = rec_history_evt_bins[:,i,:,:,:]
                output_dict = self.model_evt_rec.forward(input_bin, states_1, states_2, states_3)
                # get evt rec feature
                evt_rec_feats_i = output_dict['evt_feat']
                states_1 = output_dict['state1']
                states_2 = output_dict['state2']
                states_3 = output_dict['state3']
                # we just not update evt rec net
                evt_rec_feats_i = [f.detach() for f in evt_rec_feats_i]
                all_time_evt_rec_feats.append(evt_rec_feats_i)
                # save reconstructed vis image corresponding to the mid time of the blurry infrared image
                if i ==( (rec_history_evt_bins.shape[1] // 2) - 1):
                    evt_rec_mid_T_rec_res = output_dict['image']
                    evt_rec_mid_T_dec_feat = output_dict['decoder_feats']

            stage_T_feats = [] # a list of K stage feats, each shape [N, T, C, H, W]
            for i in range(len(all_time_evt_rec_feats[0])):
                stage_i_T_feats = []
                for j in range(len(all_time_evt_rec_feats)):
                    stage_i_T_feats.append(all_time_evt_rec_feats[j][i])
                stage_i_T_feats = torch.stack(stage_i_T_feats,1)
                stage_T_feats.append(stage_i_T_feats)



            # next process stage_T_feats with two RNNs
            RNN_f = []
            for i in range(len(stage_T_feats)):
                fwd_RNN_f = self.forward_rnn_encoder(stage_T_feats[i], i)
                bwd_RNN_f = self.backward_rnn_encoder(stage_T_feats[i], i, reverse=True)
                stage_RNN_f = torch.cat((fwd_RNN_f, bwd_RNN_f), 1)
                RNN_f.append(stage_RNN_f)

            # next get efnet event features
            ef_evt_f = self.efnet.forward_evt(deblur_evt_bin)

            # next fuse RNN_f with ef_evt_f
            merged_evt_feats = []
            for i in range(len(stage_T_feats)):
                fused = self.CTCA_evt_rec_evt_deblur(RNN_f[i], ef_evt_f[i], i)
                merged_evt_feats.append(fused)

            # next we run rest stage of efnet

            # first run prestage of efnet
            if blur.shape[1] == 1:
                blur = torch.cat((blur,blur,blur),1)

            ef_f = self.efnet.forward_before_enc(blur, merged_evt_feats)

            # then merge stage feats
            for i in range(self.forward_rnn_encoder.num_stages):
                # get efnet feat
                ef_f = self.efnet.forward_enc_stage(ef_f, i)

            # forward the rest part of efnet 
            [out_1, out_2, inf_dec_feats] = self.efnet.forward_rest(ef_f)
            # next get deblur result
            output_dict = {'sharp_inf_img': out_2, 'inf_dec_feats': inf_dec_feats, 'evt_rec_img': evt_rec_mid_T_rec_res, 'evt_rec_dec_feats': evt_rec_mid_T_dec_feat}

        # Now we have finished the first two tasks, start fusion

        # prepare everything 
        img_inf = output_dict['sharp_inf_img']
        img_vis = output_dict['evt_rec_img']
        pre_task_feat_inf = output_dict['inf_dec_feats']
        pre_task_feat_vis = output_dict['evt_rec_dec_feats']
        # go through encodrs
        if img_inf.shape[1] == 3:
            img_inf = torch.mean(img_inf, 1, keepdim=True)
            output_dict['sharp_inf_img'] = img_inf
        fusion_enc_feat_inf = self.fusion_enc_inf.get_resblock_features(img_inf)

        if img_vis.shape[1] == 3:
            img_vis = torch.mean(img_vis, 1, keepdim=True)
            output_dict['evt_rec_img'] = img_vis
        fusion_enc_feat_vis = self.fusion_enc_vis.get_resblock_features(img_vis)

        # cat pre task feature with fusion enc feature
        cat_feat_inf = []
        cat_feat_vis = []
        for i in range(len(fusion_enc_feat_inf)):
            cat_feat_inf.append(torch.cat((pre_task_feat_inf[len(fusion_enc_feat_inf)-1-i],fusion_enc_feat_inf[i]),1))
            cat_feat_vis.append(torch.cat((pre_task_feat_vis[len(fusion_enc_feat_inf)-1-i],fusion_enc_feat_vis[i]),1))

        # align channel_num with depth-wise separable conv
        evif_feat_inf = []
        evif_feat_vis = []
        for i in range(len(cat_feat_inf)):
            evif_feat_inf.append(self.align_dws_conv_inf[i](cat_feat_inf[i]))
        for i in range(len(cat_feat_vis)):
            evif_feat_vis.append(self.align_dws_conv_vis[i](cat_feat_vis[i]))


        # use transformer layers to fuse the features
        f_inf_filtered = []
        f_vis_filtered = []
        
        for i in range(len(self.fusion_transformers)):
            transformers = self.fusion_transformers[i]
            f_inf, f_vis = transformers(evif_feat_inf[i], evif_feat_vis[i])
            f_inf_filtered.append(f_inf)
            f_vis_filtered.append(f_vis)


        # calculate MI minimization loss
        mi_loss = 0
        inf_feat_attn = []
        vis_feat_attn = []
        for i in range(len(self.mi_minimizers)):
            mi_minimizer = self.mi_minimizers[i]
            mi_out_dict = mi_minimizer(f_inf_filtered[i], f_vis_filtered[i])
            mi_loss += mi_out_dict['latent_loss']
            inf_feat_attn.append(mi_out_dict['inf_feat_attn'])
            vis_feat_attn.append(mi_out_dict['vis_feat_attn'])
        output_dict['mi_minimization_loss'] = mi_loss

        f_fused = []
        for i in range(len(self.fusion_transformers)):
            transformers = self.fusion_transformers[i]
            f_1 = f_inf_filtered[i] * inf_feat_attn[i]
            f_2 = f_vis_filtered[i] * vis_feat_attn[i]
            f = transformers.fuse(f_1, f_2)      
            f_fused.append(f)

        # get fused image
        fused_img = self.fusion_dec(f_fused)

        output_dict['fused_img'] = fused_img

        fusion_enc_feat_inf_fus = self.fusion_enc_inf.get_resblock_features(fused_img)
        fusion_enc_feat_vis_fus = self.fusion_enc_vis.get_resblock_features(fused_img)

        # calculate MI maximization InfoNCE loss
        ma_loss = 0
        for i in range(len(self.mi_maximizers_inf)):
            ma_loss_i = 0
            idx = i
            mi_maximizer_inf = self.mi_maximizers_inf[i]
            ma_out_dict_inf = mi_maximizer_inf(fusion_enc_feat_inf[idx], fusion_enc_feat_inf_fus[idx])
            ma_loss_inf = ma_out_dict_inf['latent_loss']
            ma_dist_inf = ma_out_dict_inf['dist']
            mi_maximizer_vis = self.mi_maximizers_vis[i]
            ma_out_dict_vis = mi_maximizer_vis(fusion_enc_feat_vis[idx], fusion_enc_feat_vis_fus[idx])
            ma_loss_vis = ma_out_dict_vis['latent_loss']
            ma_dist_vis = ma_out_dict_vis['dist']
            mask = ma_dist_inf < ma_dist_vis
            mask = mask.squeeze().float()
            ma_loss_i = (mask * ma_loss_vis + (1-mask) * ma_loss_inf).sum()
            ma_loss_i = ma_loss_i / float(ma_loss_inf.shape[0])
            ma_loss = ma_loss + ma_loss_i

        output_dict['mi_maximization_loss'] = ma_loss

        return output_dict






class ExperimentalFusionModel(Full_fusion_model):
    """Base wrapper replacing EVIF's final transformer/MI fusion stage.

    Reuses EVIF's frozen Event Reconstruction (Eq. (3)), frozen Event-Guided IR Deblurring
    (Eq. (4)), and trainable Cross-Task Feature Alignment (Eq. (5)) over S=3 scales (8, 16, 32
    channels), then applies a per-scale `fusion_block_cls` and decodes via Eq. (20) to
    implement Eq. (2) (`Section "Methodology"`).
    """

    fusion_block_cls = None

    def __init__(self, unet_kwargs):
        super().__init__(unet_kwargs)
        self.experimental_fusion_blocks = nn.ModuleList()
        for dim in self.fusion_enc_vis.channels:
            self.experimental_fusion_blocks.append(self.fusion_block_cls(dim))

    def fusion_trainable_modules(self):
        """Return only trainable Task 3 modules (`Section "Methodology" -> "Training Objective"`)."""
        return [
            self.fusion_enc_vis,
            self.fusion_enc_inf,
            self.fusion_dec,
            self.align_dws_conv_inf,
            self.align_dws_conv_vis,
            self.experimental_fusion_blocks,
        ]

    def _fuse_features(self, output_dict):
        """Fuse three aligned feature scales and decode `I_fuse` via `D_fuse` (Eq. (20))."""
        f_fused = []
        for i, block in enumerate(self.experimental_fusion_blocks):
            f_fused.append(block(output_dict['evif_feat_inf'][i], output_dict['evif_feat_vis'][i]))
        output_dict['fused_img'] = self.fusion_dec(f_fused)
        return output_dict

    def forward(self, blur, deblur_evt_bin, rec_history_evt_bins, rec_prev_history_evt_bins):
        """Full Task 3 forward mapping (Eq. (2)) with frozen upstream extraction + custom fusion."""
        output_dict = self._extract_evif_features(blur, deblur_evt_bin, rec_history_evt_bins, rec_prev_history_evt_bins)
        return self._fuse_features(output_dict)


class Full_lattice_fusion_model(ExperimentalFusionModel):
    """LACE fusion model replacing EVIF's MI fusion with multi-scale `LatticeFusionBlock`.

    Applies `LatticeFusionBlock` across all S=3 aligned scales (`Section "Methodology" ->
    "LACE Fusion Block"`, Eqs. (6)-(19)), aggregates `L_lat` (Eq. (27)), and decodes via
    `Multi-Scale Fusion Decoder` (Eq. (20)).
    """
    fusion_block_cls = LatticeFusionBlock

    def _fuse_features(self, output_dict):
        """Run multi-scale LACE blocks, decode `I_fuse` (Eq. (20)), average `L_lat` (Eq. (27)), and export maps."""
        f_fused = []
        meet_feats = []
        join_feats = []
        evidence_inf = []
        evidence_vis = []
        reliability_inf = []
        reliability_vis = []
        lattice_loss = output_dict['sharp_inf_img'].new_tensor(0.0)

        for i, block in enumerate(self.experimental_fusion_blocks):
            fused, block_loss, diagnostics = block(output_dict['evif_feat_inf'][i], output_dict['evif_feat_vis'][i])
            f_fused.append(fused)
            lattice_loss = lattice_loss + block_loss
            meet_feats.append(diagnostics['meet'])
            join_feats.append(diagnostics['join'])
            evidence_inf.append(diagnostics['evidence_inf'])
            evidence_vis.append(diagnostics['evidence_vis'])
            reliability_inf.append(diagnostics['reliability_inf'])
            reliability_vis.append(diagnostics['reliability_vis'])

        # Eq. (20): Single-channel fusion decoder output I_fuse (no internal sigmoid or clipping).
        output_dict['fused_img'] = self.fusion_dec(f_fused)
        # Eq. (27): Scale-averaged active lattice consistency loss L_lat = (1/S) * sum_s L_lat^s.
        output_dict['lattice_loss'] = lattice_loss / float(len(self.experimental_fusion_blocks))
        # Expose per-scale spatial diagnostics (C^s, J^s, E_m^s, R_m^s) for corruption/gate audits.
        output_dict['meet_feats'] = meet_feats
        output_dict['join_feats'] = join_feats
        output_dict['evidence_ir'] = evidence_inf
        output_dict['evidence_evt'] = evidence_vis
        output_dict['reliability_ir'] = reliability_inf
        output_dict['reliability_evt'] = reliability_vis
        return output_dict


class Full_lattice_calibrated_fusion_model(Full_lattice_fusion_model):
    """Proposed Calibrated LACE model (`Section "Methodology" -> "LACE Fusion Block"`, Eqs. (8)-(11)).

    Configures `reliability_floor` rho=0.70 (Eq. (9)), `reliability_bias` b_{r,1x1}^s=2.0 (Eq. (8)),
    and `tau=1e-3` (Eqs. (10)-(11)). Used with `lattice_regularization_loss` weight 0.001 (Eq. (30))
    in Main Result, Robustness Overview, and Table 3 (`LACE`).
    """
    def __init__(self, unet_kwargs):
        super(Full_lattice_fusion_model, self).__init__(unet_kwargs)
        self.experimental_fusion_blocks = nn.ModuleList()
        for dim in self.fusion_enc_vis.channels:
            self.experimental_fusion_blocks.append(
                LatticeFusionBlock(dim, reliability_floor=0.7, reliability_bias=2.0)
            )


class Full_lattice_calibrated_no_reliability_fusion_model(Full_lattice_fusion_model):
    """Calibrated LACE ablation (`w/o Rel.`, Tables 2-3; `Section "Experiments" -> "Ablation Studies and Analysis"`).

    Fixes spatial gates to R_m^s = 1 via `use_reliability=False` while keeping `tau=1e-3` and
    `reliability_bias=2.0` unchanged from the proposed LACE configuration.
    """
    def __init__(self, unet_kwargs):
        super(Full_lattice_fusion_model, self).__init__(unet_kwargs)
        self.experimental_fusion_blocks = nn.ModuleList()
        for dim in self.fusion_enc_vis.channels:
            self.experimental_fusion_blocks.append(
                LatticeFusionBlock(
                    dim,
                    use_reliability=False,
                    reliability_floor=0.7,
                    reliability_bias=2.0,
                )
            )


class Full_lattice_calibrated_no_meet_fusion_model(Full_lattice_fusion_model):
    """Calibrated LACE ablation (`w/o C`, Table 3; `Section "Experiments" -> "Ablation Studies and Analysis"`).

    Zeros the Common Evidence branch C^s after L_lat computation via `use_meet=False` while
    retaining `reliability_floor=0.7` and `reliability_bias=2.0`.
    """
    def __init__(self, unet_kwargs):
        super(Full_lattice_fusion_model, self).__init__(unet_kwargs)
        self.experimental_fusion_blocks = nn.ModuleList()
        for dim in self.fusion_enc_vis.channels:
            self.experimental_fusion_blocks.append(
                LatticeFusionBlock(
                    dim,
                    use_meet=False,
                    reliability_floor=0.7,
                    reliability_bias=2.0,
                )
            )


class Full_lattice_calibrated_no_join_fusion_model(Full_lattice_fusion_model):
    """Calibrated LACE ablation (`w/o J`, Table 3; `Section "Experiments" -> "Ablation Studies and Analysis"`).

    Zeros the Reliable Union Evidence branch J^s after L_lat computation via `use_join=False` while
    retaining `reliability_floor=0.7` and `reliability_bias=2.0`.
    """
    def __init__(self, unet_kwargs):
        super(Full_lattice_fusion_model, self).__init__(unet_kwargs)
        self.experimental_fusion_blocks = nn.ModuleList()
        for dim in self.fusion_enc_vis.channels:
            self.experimental_fusion_blocks.append(
                LatticeFusionBlock(
                    dim,
                    use_join=False,
                    reliability_floor=0.7,
                    reliability_bias=2.0,
                )
            )


# Lazy lookup avoids a circular import when tools import model.controls directly.
def __getattr__(name):
    if name in {'Full_rebuttal_concat_model', 'Full_rebuttal_spatial_gate_model',
                'Full_rebuttal_attention_model', 'Full_rebuttal_lace_sensitivity_model'}:
        from . import controls
        return getattr(controls, name)
    raise AttributeError(name)
