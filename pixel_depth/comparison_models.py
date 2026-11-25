# SPDX-License-Identifier: Apache-2.0
from dataclasses import asdict, replace
from pathlib import Path
import sys
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .config import PixelDepthConfig
from .model import PixelDepth
from .da3_encoder.vision_transformer import DinoVisionTransformer


SIZES = {
    'tiny': dict(hidden_size=32, intermediate_size=64, num_layers=4, num_attention_heads=4,
                 num_key_value_heads=2, head_dim=8, out_layers=(0, 1, 2, 3),
                 decoder_features=16, decoder_channels=(16, 24, 32, 48)),
    'small': dict(hidden_size=384, intermediate_size=1536, num_layers=12, num_attention_heads=6,
                  num_key_value_heads=3, head_dim=64, out_layers=(5, 7, 9, 11),
                  decoder_features=64, decoder_channels=(48, 96, 192, 384)),
    'large': dict(hidden_size=1024, intermediate_size=4096, num_layers=24, num_attention_heads=16,
                  num_key_value_heads=8, head_dim=64, out_layers=(4, 11, 17, 23),
                  decoder_features=256, decoder_channels=(256, 512, 1024, 1024)),
}


class DA3MonoBackbone(nn.Module):
    """Unmodified DA3 ViT computations in a monocular, scratch-training adapter.

    Large reproduces DA3-Mono-Large's encoder settings. Small/tiny are scaled
    monocular ablations, not official released checkpoints. No pretrained weights.
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = DinoVisionTransformer(
            img_size=518, patch_size=cfg.patch_size, embed_dim=cfg.hidden_size,
            depth=cfg.num_layers, num_heads=cfg.num_attention_heads, mlp_ratio=4,
            alt_start=-1, qknorm_start=-1, rope_start=-1, cat_token=False,
        )
        if cfg.gradient_checkpointing:
            for block in self.encoder.blocks:
                original = block.forward
                # Capture each bound method; checkpoint only when gradients are enabled.
                def wrapped(x, *args, _fn=original, **kwargs):
                    if self.training and torch.is_grad_enabled():
                        return checkpoint(_fn, x, *args, use_reentrant=False, **kwargs)
                    return _fn(x, *args, **kwargs)
                block.forward = wrapped

    def forward(self, images, cam_token=None, export_feat_layers=()):
        if cam_token is not None:
            raise ValueError('This controlled monocular baseline does not accept camera conditioning')
        layers = tuple(export_feat_layers or ())
        feats, aux = self.encoder.get_intermediate_layers(images, self.cfg.out_layers, export_feat_layers=layers)
        return feats, dict(zip(sorted(layers), aux))


ARCHITECTURES = ('dinov2', 'pixel_depth', 'dinov3', 'da3')
DEFAULT_ARCHITECTURES = ('dinov2', 'pixel_depth', 'dinov3')
LABELS = {'dinov2': 'DINOv2', 'dinov3': 'DINOv3', 'pixel_depth': 'Pixel-Depth', 'da3': 'DA3 monocular'}


def vendor_import(name):
    # Import only the backbone code; no training dependencies or network requests.
    directory = Path(__file__).resolve().parent / '_vendor' / name
    if not (directory / name).is_dir():
        directory = Path(__file__).resolve().parents[1] / 'vendor' / name
    if not (directory / name).is_dir():
        raise FileNotFoundError(f'Missing vendored {name} source: {directory}')
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


def checkpoint_blocks(encoder, enabled):
    if not enabled:
        return
    for block in encoder.blocks:
        original = block.forward
        def wrapped(*args, _fn=original, **kwargs):
            if encoder.training and torch.is_grad_enabled():
                return checkpoint(_fn, *args, use_reentrant=False, **kwargs)
            return _fn(*args, **kwargs)
        block.forward = wrapped


class DinoBackbone(nn.Module):
    """Official DINO encoders adapted to the existing [B,S,N,C] DPT contract."""
    def __init__(self, cfg, architecture, size):
        super().__init__()
        self.cfg = cfg
        vendor_import(architecture)
        if architecture == 'dinov3':
            from dinov3.hub import backbones
            if size == 'tiny':
                from dinov3.models.vision_transformer import DinoVisionTransformer as ViT
                self.encoder = ViT(patch_size=16, embed_dim=cfg.hidden_size,
                    depth=cfg.num_layers, num_heads=cfg.num_attention_heads,
                    layerscale_init=1e-5, n_storage_tokens=4, mask_k_bias=True,
                    pos_embed_rope_dtype='fp32', pos_embed_rope_rescale_coords=2,
                    norm_layer='layernormbf16')
                self.encoder.init_weights()
            else:
                entry = {'small': 'dinov3_vits16', 'large': 'dinov3_vitl16'}[size]
                self.encoder = getattr(backbones, entry)(pretrained=False)
        else:
            from dinov2.hub import backbones
            if size == 'tiny':
                from dinov2.models.vision_transformer import DinoVisionTransformer as ViT
                self.encoder = ViT(img_size=518, patch_size=14, embed_dim=cfg.hidden_size,
                    depth=cfg.num_layers, num_heads=cfg.num_attention_heads,
                    init_values=1., block_chunks=0)
            else:
                entry = {'small': 'dinov2_vits14', 'large': 'dinov2_vitl14'}[size]
                self.encoder = getattr(backbones, entry)(pretrained=False)
        checkpoint_blocks(self.encoder, cfg.gradient_checkpointing)

    def forward(self, images, cam_token=None, export_feat_layers=()):
        if cam_token is not None:
            raise ValueError('DINO comparison encoders do not accept camera conditioning')
        b, s, c, h, w = images.shape
        exports = tuple(export_feat_layers)
        if len(set(exports)) != len(exports) or any(i < 0 or i >= self.cfg.num_layers for i in exports):
            raise ValueError('Invalid or repeated export feature indices')
        layers = sorted(set(self.cfg.out_layers) | set(exports))
        features = self.encoder.get_intermediate_layers(images.reshape(b*s, c, h, w),
                    n=layers, return_class_token=True)
        mapped = {i: (patch.reshape(b, s, -1, self.cfg.hidden_size),
                       cls.reshape(b, s, self.cfg.hidden_size))
                  for i, (patch, cls) in zip(layers, features)}
        return tuple(mapped[i] for i in self.cfg.out_layers), {i: mapped[i][0] for i in exports}


def comparison_config(size, gradient_checkpointing=False, architecture='pixel_depth', pixel_preset='matched'):
    values = dict(SIZES[size])
    patch = 16 if architecture == 'dinov3' else 14
    if architecture == 'pixel_depth' and pixel_preset == 'pixelumm_8b':
        # Qwen3-8B UND dimensions, image patch embedder and SenseNova spatial RoPE.
        values.update(hidden_size=4096, intermediate_size=12288, num_layers=36,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                      out_layers=(8, 17, 26, 35), decoder_features=256,
                      decoder_channels=(256, 512, 1024, 1024))
        patch = 16
    return PixelDepthConfig(**values, patch_size=patch, alt_start=-1,
                cat_local_global=False, predict_cameras=False, depth_confidence=False,
                predict_rays=False, gradient_checkpointing=gradient_checkpointing)


def build_comparison_model(architecture, size='small', gradient_checkpointing=False,
                           pixel_preset='matched', backbone_dtype=None):
    if architecture not in ARCHITECTURES:
        raise ValueError(f'Unknown architecture: {architecture}')
    cfg = comparison_config(size, gradient_checkpointing, architecture, pixel_preset)
    # Construct the common-size DPT before replacing the backbone. With an equal
    # seed, matched models get bit-identical head weights even with patch 14/16.
    initial_cfg = replace(cfg, patch_size=14) if architecture == 'dinov3' else cfg
    from .backbone import PixelDepthBackbone
    from .pixelumm_transfer import PixelUMMDepthBackbone
    cls = PixelUMMDepthBackbone if architecture == 'pixel_depth' and pixel_preset == 'pixelumm_8b' else PixelDepthBackbone
    model = PixelDepth(initial_cfg, backbone_cls=cls, backbone_dtype=backbone_dtype)
    if architecture in ('dinov2', 'dinov3'):
        model.backbone = DinoBackbone(cfg, architecture, size)
    elif architecture == 'da3':
        model.backbone = DA3MonoBackbone(cfg)
    model.config = cfg
    model.head.patch_size = cfg.patch_size
    return model, asdict(cfg)


INITIALIZATIONS = ('scratch', 'finetune', 'probe')
RUN_SUFFIX = {'scratch': '', 'finetune': '-finetune', 'probe': '-probe'}


def run_name(architecture, initialization, seed):
    """Directory name of one comparison run (shared by training and visuals)."""
    return f'{architecture}{RUN_SUFFIX[initialization]}-seed{seed}'


def signature_adaptation(signature):
    """Backbone adaptation of a run; legacy signatures predate the explicit field."""
    return signature.get('adaptation', 'lora' if signature.get('lora_rank', 0) else 'full')


def load_comparison_checkpoint(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('format') != 'pixel-depth-comparison-v1':
        raise ValueError('Expected a comparison checkpoint')
    signature = saved['signature']
    adaptation = signature_adaptation(signature)
    bf16 = signature.get('base_dtype') == 'bfloat16' or bool(signature.get('lora_rank', 0))
    model, _ = build_comparison_model(signature['architecture'], signature['size'],
            pixel_preset=signature.get('pixel_preset', 'matched'),
            backbone_dtype=torch.bfloat16 if bf16 else None)
    if adaptation == 'lora':
        from .lora import configure_lora
        configure_lora(model, signature['lora_rank'], signature['lora_alpha'])
    elif adaptation == 'frozen':
        from .lora import freeze_backbone
        freeze_backbone(model, torch.bfloat16 if bf16 else None)
    # Fully self-contained: original pretraining files are not needed at inference.
    from .lora import restore_state
    restore_state(model, saved, path)
    return model.to(device).eval()
