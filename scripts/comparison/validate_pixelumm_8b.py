#!/usr/bin/env python3
"""One real PixelUMM UND step, with optional LoRA for a local 24 GB GPU.

Loads the official PixelUMM 8B weights, runs a single forward/backward/optimizer
step on a random image and writes a JSON report with loss, gradient norm and
peak CUDA memory. Used by `treinar_local.sh validar` and on the cluster before
starting the full experiment. Not a benchmark.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from pixel_depth.comparison.backbones import build_comparison_model
from pixel_depth.losses import depth_loss
from pixel_depth.comparison.pretrained import apply_pretrained
from pixel_depth.comparison.resources import make_optimizer, model_resources

PIXELUMM_SOURCE = 'nvidia/PixelUMM@4bb3ce9a112e7e1c7d375b1c5bd64f54d259ecc8/S8-F22-R05'
SAFETY_MARGIN_BYTES = 4 * 1024**3


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--lora-rank', type=int, default=0)
    parser.add_argument('--lora-alpha', type=float, default=16.)
    parser.add_argument('--optimizer', choices=('adamw', 'adafactor'), default='adamw',
                        help='Must match the training run')
    args = parser.parse_args()
    if args.lora_rank < 0 or args.lora_alpha <= 0:
        parser.error('Invalid LoRA rank/alpha')
    if not torch.cuda.is_available():
        parser.error('An allocated CUDA GPU is required')
    if not torch.cuda.is_bf16_supported():
        parser.error('bf16 CUDA support is required')
    return parser, args


def main():
    parser, args = parse_args()

    # Refuse to start if the weights + gradients + optimizer state cannot fit.
    expected = model_resources('pixel_depth', pixel_preset='pixelumm_8b', optimizer=args.optimizer,
                               lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    available, total = torch.cuda.mem_get_info()
    if available < expected['training_bytes_lower_bound'] + SAFETY_MARGIN_BYTES:
        parser.error('Insufficient free GPU memory for the 8B validation step')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error('Output report already exists; use another path')

    report = {
        'status': 'running',
        'scientific_benchmark': False,
        'optimizer_steps': 0,
        'gpu': torch.cuda.get_device_name(0),
        'torch': str(torch.__version__),
        'gpu_total_bytes': total,
        'initial_gpu_free_bytes': available,
        'resources': expected,
        'source': PIXELUMM_SOURCE,
    }
    started = time.perf_counter()
    try:
        # Build the 8B model and load the official UND weights.
        torch.manual_seed(42)
        model, _ = build_comparison_model(
            'pixel_depth', 'small', True, pixel_preset='pixelumm_8b',
            backbone_dtype=torch.bfloat16 if args.lora_rank else None)
        source = dict(scope='pixelumm_und', path=str(args.checkpoint), source=PIXELUMM_SOURCE,
                      pretraining_data='official PixelUMM Stage 2 corpus')
        report['transfer'] = apply_pretrained(model, 'pixel_depth', source)
        if args.lora_rank:
            from pixel_depth.comparison.lora import configure_lora
            report['lora'] = configure_lora(model, args.lora_rank, args.lora_alpha)
        model.to('cuda').train()
        gc.collect()

        # One optimizer step on a random 224x294 image with constant depth 2 m.
        trainable = (parameter for parameter in model.parameters() if parameter.requires_grad)
        optimizer = make_optimizer(trainable, args.optimizer, 1e-4, .01)
        image = torch.randn(1, 3, 224, 294, device='cuda')
        target = torch.ones(1, 1, 224, 294, device='cuda') * 2
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = model(image)
            loss = depth_loss(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()

        report.update(
            status='passed',
            optimizer_steps=1,
            loss=float(loss.detach()),
            gradient_norm_before_clip=float(norm),
            output_shape=list(prediction['depth'].shape),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - started
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
