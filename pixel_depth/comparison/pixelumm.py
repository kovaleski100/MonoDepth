# SPDX-License-Identifier: Apache-2.0
"""Image-only UND transfer from NVIDIA PixelUMM into the depth adaptation.

No language/generation heads, text prompts, camera token or video path are used.
The pretrained image projection, all UND blocks and final RMSNorm are transferred.
"""
import torch
from torch.utils.checkpoint import checkpoint
from ..model.backbone import PixelDepthBackbone


class PixelUMMDepthBackbone(PixelDepthBackbone):
    def __init__(self, cfg):
        super().__init__(cfg)
        # The official image UND path has no learned camera token.
        del self.camera_token

    def forward(self, images, cam_token=None, export_feat_layers=()):
        if cam_token is not None:
            raise ValueError('PixelUMM image UND transfer does not accept camera conditioning')
        b, s, c, h, w = images.shape
        p = self.cfg.patch_size
        if h % p or w % p:
            raise ValueError('Expected padded image dimensions')
        gh, gw = h // p, w // p
        # NYUDataset emits ImageNet-normalized RGB. PixelUMM was pretrained on
        # raw RGB mapped to [-1,1], so restore its expected normalization here.
        mean = images.new_tensor([.485, .456, .406]).view(1, 1, 3, 1, 1)
        std = images.new_tensor([.229, .224, .225]).view(1, 1, 3, 1, 1)
        pixels = 2 * (images * std + mean) - 1
        patches = pixels.reshape(b, s, c, gh, p, gw, p)
        patches = patches.permute(0, 1, 3, 5, 4, 6, 2).reshape(b*s, gh*gw, -1)
        x = self.patch_embed(patches.to(self.patch_embed.weight.dtype))
        rows = torch.arange(gh, device=x.device).repeat_interleave(gw)
        cols = torch.arange(gw, device=x.device).repeat(gh)
        positions = torch.stack((rows, cols), dim=-1)
        exports = tuple(export_feat_layers)
        if len(set(exports)) != len(exports) or any(i < 0 or i >= len(self.layers) for i in exports):
            raise ValueError('Invalid or repeated export feature indices')
        outputs, auxiliary = {}, {}
        for i, layer in enumerate(self.layers):
            if self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, positions, use_reentrant=False)
            else:
                x = layer(x, positions)
            if i in self.cfg.out_layers or i in exports:
                normalized = self.norm(x).reshape(b, s, gh*gw, -1)
                if i in self.cfg.out_layers:
                    # DPT depth-only ignores this placeholder class token.
                    outputs[i] = (normalized, normalized.mean(dim=2))
                if i in exports:
                    auxiliary[i] = normalized
        return tuple(outputs[i] for i in self.cfg.out_layers), auxiliary


def pixelumm_key_map(backbone):
    """Exact name mapping, validated against the official released source."""
    mapping = {}
    for key in backbone.state_dict():
        if key.startswith('patch_embed.'):
            original = 'pixel_patch_embed.proj.' + key.split('.', 1)[1]
        elif key.startswith('layers.'):
            parts = key.split('.')
            if parts[2] in ('gate_proj', 'up_proj', 'down_proj'):
                parts.insert(2, 'mlp')
            original = 'language_model.model.' + '.'.join(parts)
        elif key == 'norm.weight':
            original = 'language_model.model.norm.weight'
        else:
            raise ValueError(f'No official PixelUMM UND mapping for {key}')
        mapping[key] = original
    return mapping
