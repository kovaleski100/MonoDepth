# SPDX-License-Identifier: Apache-2.0
"""Low-rank adaptation of the image UND backbone, with FP32 trainable weights."""
import math
import torch
from torch import nn
from torch.nn import functional as F

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if rank <= 0 or alpha <= 0: raise ValueError('LoRA rank/alpha must be positive')
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        original = self.base(x.to(self.base.weight.dtype))
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B)
        return original + delta.to(original.dtype) * self.scale


def configure_lora(model, rank=8, alpha=16., base_dtype=torch.bfloat16):
    """Install AFTER loading original backbone weights, BEFORE creating optimizer."""
    if any(isinstance(m, LoRALinear) for m in model.backbone.modules()):
        raise ValueError('LoRA is already configured')
    model.backbone.requires_grad_(False)
    model.backbone.to(dtype=base_dtype)
    count = 0
    for parent in list(model.backbone.modules()):
        for name, module in list(parent.named_children()):
            if name in TARGETS and isinstance(module, nn.Linear):
                setattr(parent, name, LoRALinear(module, rank, alpha))
                count += 1
    if not count: raise ValueError('No compatible UND projection layers found')
    model.head.to(dtype=torch.float32).requires_grad_(True)
    return {'rank': rank, 'alpha': alpha, 'targets': list(TARGETS), 'adapted_linears': count,
        'base_dtype': str(base_dtype), 'decoder_dtype': 'torch.float32',
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'frozen_parameters': sum(p.numel() for p in model.parameters() if not p.requires_grad)}


def freeze_backbone(model, base_dtype=None):
    """Decoder-only adaptation: the whole backbone is frozen, the DPT head trains in FP32."""
    model.backbone.requires_grad_(False)
    if base_dtype is not None:
        model.backbone.to(dtype=base_dtype)
    model.head.to(dtype=torch.float32).requires_grad_(True)
    return {'base_dtype': str(base_dtype) if base_dtype is not None else 'torch.float32',
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'frozen_parameters': sum(p.numel() for p in model.parameters() if not p.requires_grad)}


def adaptation_state(model):
    frozen = {name for name,p in model.named_parameters() if not p.requires_grad}
    return {name:value for name,value in model.state_dict().items() if name not in frozen}


def frozen_state(model):
    frozen = {name for name,p in model.named_parameters() if not p.requires_grad}
    return {name:value for name,value in model.state_dict().items() if name in frozen}


FROZEN_BASE_DIR = 'frozen-bases'


def frozen_base_key(signature):
    """Identity of the frozen tensors: identical across seeds and learning rates.

    Seeds only change trainable tensors (LoRA/decoder), so all seeds of one
    pretrained source and adaptation share a single immutable file.
    """
    import hashlib, json
    if signature.get('initialization', 'scratch') == 'scratch':
        raise ValueError('Scratch runs train the whole backbone; they have no shared frozen base')
    fields = {key: signature.get(key) for key in ('architecture', 'size', 'pixel_preset', 'base_dtype')}
    fields['adaptation'] = signature.get('adaptation')
    fields['pretrained_sha256'] = (signature.get('pretrained') or {}).get('sha256')
    if not fields['pretrained_sha256']:
        raise ValueError('A shared frozen base requires a hashed pretrained source')
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    return digest, fields


def frozen_base_path(runs_root, signature):
    from pathlib import Path
    digest, _ = frozen_base_key(signature)
    return Path(runs_root)/FROZEN_BASE_DIR/f"{signature['architecture']}-{digest[:16]}.pt"


def restore_state(model, saved, checkpoint_path):
    """Adapters and buffers plus the immutable frozen-backbone companion.

    v2 bases live once per source in ``<runs>/frozen-bases`` and are referenced
    relative to the run directory, so the whole ``runs`` tree stays portable.
    v1 bases (one copy inside each run directory) are still accepted.
    """
    from pathlib import Path
    state = saved['model']
    if saved.get('frozen_base'):
        path = Path(checkpoint_path).resolve()
        reference = Path(saved['frozen_base'])
        if reference.is_absolute(): raise ValueError('Frozen backbone reference must be relative')
        base_path = (path.parent/reference).resolve()
        if base_path.parent != path.parent and base_path.parent != path.parent.parent/FROZEN_BASE_DIR:
            raise ValueError('Frozen backbone reference escapes its runs directory')
        if not base_path.is_file():
            raise FileNotFoundError(f'Missing frozen backbone {base_path}; move the whole runs directory, not one run')
        base = torch.load(base_path, map_location='cpu', weights_only=True)
        if base.get('format') == 'pixel-depth-frozen-base-v1':
            # Source paths may change when the entire run directory is moved.
            expected=dict(saved['signature']); actual=dict(base['signature'])
            for item in (expected,actual):
                if item.get('pretrained'): item['pretrained']={k:v for k,v in item['pretrained'].items() if k!='path'}
            if expected != actual: raise ValueError('Frozen backbone/checkpoint signatures differ')
        elif base.get('format') == 'pixel-depth-frozen-base-v2':
            if base['key'] != saved.get('frozen_base_key') or base['key'] != frozen_base_key(saved['signature'])[0]:
                raise ValueError('Frozen backbone/checkpoint keys differ')
        else:
            raise ValueError('Invalid frozen backbone file')
        if set(base['model']) & set(state): raise ValueError('Overlapping frozen/adaptation tensors')
        state = {**base['model'], **state}
    model.load_state_dict(state,strict=True)
