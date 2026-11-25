# SPDX-License-Identifier: Apache-2.0
"""Allocation-free model accounting and explicit optimizer selection."""
import torch
from .comparison_models import build_comparison_model


def make_optimizer(parameters, name, lr, weight_decay):
    if name == 'adamw':
        # Avoid foreach intermediates as large as the entire parameter set.
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, foreach=False)
    if name == 'adafactor':
        if not hasattr(torch.optim, 'Adafactor'):
            raise RuntimeError('This PyTorch build lacks torch.optim.Adafactor; install a supported PyTorch build')
        return torch.optim.Adafactor(parameters, lr=lr, weight_decay=weight_decay, foreach=False)
    raise ValueError(f'Unknown optimizer: {name}')


def model_resources(architecture, size='small', pixel_preset='matched', optimizer='adamw', lora_rank=0, lora_alpha=16.,
                    adaptation=None):
    """Lower-bound memory/disk accounting on the meta device (no weight storage).

    ``adaptation`` is 'full', 'lora' or 'frozen'; by default LoRA is used for
    pixel_depth when ``lora_rank`` > 0 (legacy behaviour of the 8B scripts).
    Frozen tensors are stored once per pretrained source (``frozen_base_bytes``);
    ``checkpoint_peak_bytes_estimated`` counts one run's own files only.
    """
    if adaptation is None:
        adaptation = 'lora' if lora_rank and architecture == 'pixel_depth' else 'full'
    if adaptation not in ('full', 'lora', 'frozen'):
        raise ValueError(f'Unknown adaptation: {adaptation}')
    if adaptation == 'lora' and not (lora_rank and architecture == 'pixel_depth'):
        raise ValueError('LoRA accounting requires pixel_depth and lora_rank > 0')
    # Full 8B shapes, including the decoder, without allocating real weight storage.
    with torch.device('meta'):
        model, _ = build_comparison_model(architecture, size, pixel_preset=pixel_preset)
    large_frozen = architecture == 'pixel_depth' and pixel_preset == 'pixelumm_8b'
    if adaptation == 'lora':
        from .lora import configure_lora
        configure_lora(model, lora_rank, lora_alpha)
    elif adaptation == 'frozen':
        from .lora import freeze_backbone
        freeze_backbone(model, torch.bfloat16 if large_frozen else None)
    all_tensors = list(model.parameters())
    tensors = [p for p in all_tensors if p.requires_grad]
    parameters = sum(p.numel() for p in all_tensors)
    trainable = sum(p.numel() for p in tensors)
    if optimizer == 'adamw':
        state_elements = 2*trainable
    elif optimizer == 'adafactor':
        state_elements = sum(p.numel() if p.ndim < 2 else
            (p.numel()//p.shape[-1] + p.numel()//p.shape[-2]) for p in tensors)
    else:
        raise ValueError(f'Unknown optimizer: {optimizer}')
    weights = sum(p.numel()*p.element_size() for p in all_tensors)
    gradients = sum(p.numel()*p.element_size() for p in tensors)
    state = 4*state_elements
    return {'parameters': parameters, 'optimizer': optimizer, 'adaptation': adaptation,
        'parameter_bytes_fp32': weights, 'gradient_bytes_fp32': gradients,
        'parameter_bytes_actual': weights, 'gradient_bytes_actual': gradients,
        'trainable_parameters': trainable, 'frozen_parameters': parameters-trainable,
        'optimizer_state_bytes_estimated': state,
        'training_bytes_lower_bound': weights+gradients+state,
        'frozen_base_bytes': weights-gradients,
        # Trainable tensors in best + last (with optimizer state), plus one temporary atomic last.
        'checkpoint_peak_bytes_estimated': gradients + 2*(gradients+state),
        'excludes': ['activations', 'CUDA workspaces', 'optimizer temporaries', 'allocator overhead'],
        'note': 'Lower bound only; a real-device smoke test is still required.'}
