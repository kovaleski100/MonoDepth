# SPDX-License-Identifier: Apache-2.0
"""ZoeDepth metric-bins decoder on top of the shared DPT (Depth Anything NYU pipeline).

Depth Anything V1/V2 fine-tune metric depth on NYUv2 with the ZoeDepth pipeline
(Depth-Anything ``metric_depth/zoedepth/models/zoedepth/zoedepth_v1.py``): a DPT
predicts relative depth, and a metric head turns DPT features into a per-pixel
distribution over adaptive depth bins. This module reproduces that forward pass
with the DPT already used by the comparison (same module names as the Depth
Anything DPT), so every backbone gets the identical decoder:

    DPT fusion        layer4_rn -> bottleneck; refinenet4..1 -> x_blocks
    relative depth    output_conv2 with a final ReLU (as the Depth Anything DPT)
    seed bins         SeedBinRegressorUnnormed on the bottleneck   ('softplus')
    attractors        AttractorLayerUnnormed on refinenet4..1 (16, 8, 4, 1)
    output            ConditionalLogBinomial(out_conv ⊕ relative depth) · bin centers

Hyper-parameters are those of ``config_zoedepth.json``. The ZoeDepth layers are
vendored verbatim in ``pixel_depth/third_party/zoedepth`` (MIT).
"""
import torch
from torch import nn
from torch.nn import functional as F

from ..third_party.zoedepth.attractor import AttractorLayerUnnormed
from ..third_party.zoedepth.dist_layers import ConditionalLogBinomial
from ..third_party.zoedepth.localbins_layers import Projector, SeedBinRegressorUnnormed

ZOEDEPTH_CONFIG = dict(n_bins=64, bin_embedding_dim=128, n_attractors=(16, 8, 4, 1), attractor_alpha=1000,
                       attractor_gamma=2, attractor_kind='mean', attractor_type='inv', min_temp=0.0212,
                       max_temp=50., min_depth=1e-3, max_depth=10.)
N_MIDAS_OUT = 32   # channels of the DPT out_conv activation (head_features_2)


class ZoeDepthHead(nn.Module):
    """Same call signature and output as the DPT head: {'depth': [B,S,H,W]} in meters."""

    def __init__(self, dpt, features, n_bins=64, bin_embedding_dim=128, n_attractors=(16, 8, 4, 1),
                 attractor_alpha=1000, attractor_gamma=2, attractor_kind='mean', attractor_type='inv',
                 min_temp=0.0212, max_temp=50., min_depth=1e-3, max_depth=10.):
        super().__init__()
        if dpt.has_conf or dpt.use_sky_head or len(dpt.scratch.output_conv2) != 3:
            raise ValueError('ZoeDepthHead needs a single-output DPT without sky head or LayerNorm')
        self.dpt = dpt
        # Every module created by ZoeDepth itself lives under `bins` (its own lr group).
        self.bins = nn.Module()
        self.bins.conv2 = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0)
        self.bins.seed_bin_regressor = SeedBinRegressorUnnormed(features, n_bins=n_bins, min_depth=min_depth,
                                                                max_depth=max_depth)
        self.bins.seed_projector = Projector(features, bin_embedding_dim)
        self.bins.projectors = nn.ModuleList([Projector(features, bin_embedding_dim) for _ in range(4)])
        self.bins.attractors = nn.ModuleList([
            AttractorLayerUnnormed(bin_embedding_dim, n_bins, n_attractors=n_attractors[i], min_depth=min_depth,
                                   max_depth=max_depth, alpha=attractor_alpha, gamma=attractor_gamma,
                                   kind=attractor_kind, attractor_type=attractor_type)
            for i in range(4)])
        self.bins.conditional_log_binomial = ConditionalLogBinomial(
            N_MIDAS_OUT+1, bin_embedding_dim, n_classes=n_bins, min_temp=min_temp, max_temp=max_temp)

    @property
    def patch_size(self):
        return self.dpt.patch_size

    @patch_size.setter
    def patch_size(self, value):
        self.dpt.patch_size = value

    def forward(self, feats, H, W, patch_start_idx=0, **kwargs):
        dpt, scratch = self.dpt, self.dpt.scratch
        b, s, n, c = feats[0][0].shape
        tokens = [feat[0].reshape(b*s, n, c) for feat in feats]
        ph, pw = H // dpt.patch_size, W // dpt.patch_size
        stages = []
        for stage, take in enumerate(dpt.intermediate_layer_idx):
            x = dpt.norm(tokens[take][:, patch_start_idx:])
            x = x.permute(0, 2, 1).contiguous().reshape(b*s, c, ph, pw)
            stages.append(dpt.resize_layers[stage](dpt.projects[stage](x)))
        l1, l2, l3, l4 = (getattr(scratch, f'layer{i}_rn')(x) for i, x in enumerate(stages, 1))
        r4 = scratch.refinenet4(l4, size=l3.shape[2:])
        r3 = scratch.refinenet3(r4, l3, size=l2.shape[2:])
        r2 = scratch.refinenet2(r3, l2, size=l1.shape[2:])
        r1 = scratch.refinenet1(r2, l1)
        fused = scratch.output_conv1(r1)
        fused = F.interpolate(fused, (ph*dpt.patch_size, pw*dpt.patch_size), mode='bilinear', align_corners=True)
        conv_in, relu, conv_out = scratch.output_conv2
        last = relu(conv_in(fused))                   # ZoeDepth 'out_conv' features
        relative = F.relu(conv_out(last))             # Depth Anything relative depth (ReLU)

        # ZoeDepth.forward (zoedepth_v1.py), bin_centers_type='softplus'.
        bins = self.bins
        x = bins.conv2(l4)
        _, b_prev = bins.seed_bin_regressor(x)
        prev_embedding = bins.seed_projector(x)
        for projector, attractor, block in zip(bins.projectors, bins.attractors, (r4, r3, r2, r1)):
            embedding = projector(block)
            b_value, b_centers = attractor(embedding, b_prev, prev_embedding, interpolate=True)
            b_prev, prev_embedding = b_value.clone(), embedding.clone()
        relative = F.interpolate(relative, size=last.shape[2:], mode='bilinear', align_corners=True)
        last = torch.cat([last, relative], dim=1)
        embedding = F.interpolate(embedding, last.shape[-2:], mode='bilinear', align_corners=True)
        probabilities = bins.conditional_log_binomial(last, embedding)
        b_centers = F.interpolate(b_centers, probabilities.shape[-2:], mode='bilinear', align_corners=True)
        depth = torch.sum(probabilities*b_centers, dim=1)
        return {'depth': depth.view(b, s, *depth.shape[1:])}
