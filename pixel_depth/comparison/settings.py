# SPDX-License-Identifier: Apache-2.0
"""Options and plan of the backbone comparison (used by train.py).

    parse_args     command-line options of train.py and their validation
    run_setup      what trains in one run and with which learning rates
    run_signature  everything that defines a run (checked by --resume)
    build_plan     checks the pretrained manifest, estimates memory and prints the plan
"""
import argparse
import json
from pathlib import Path
import sys

import torch

from .backbones import ARCHITECTURES, DEFAULT_ARCHITECTURES, INITIALIZATIONS
from .pretrained import read_manifest
from .resources import model_resources
from .run_files import code_version


# v2: per-group learning rates, per-step warmup+cosine schedule, scratch never uses LoRA.
PROTOCOL = 'nyuv2-monocular-scratch-v2'
TRANSFER_PROTOCOL = 'nyuv2-monocular-finetune-v2'
PROBE_PROTOCOL = 'nyuv2-monocular-probe-v1'
PROTOCOLS = {'scratch': PROTOCOL, 'finetune': TRANSFER_PROTOCOL, 'probe': PROBE_PROTOCOL}

ADAPTATION_NAMES = {'full': 'full', 'lora': 'lora_and_decoder', 'frozen': 'decoder_only'}

# --backbone: the simple choice of what train.py trains. 'pixelumm' is the
# pixel_depth architecture (UND backbone; PixelUMM 8B in finetune/probe).
BACKBONES = {'dinov2': ['dinov2'], 'dinov3': ['dinov3'], 'pixelumm': ['pixel_depth'], 'dav2': ['dav2'],
             'todos': list(DEFAULT_ARCHITECTURES)}

# Training recipe options and their defaults (the v2 protocol). Only values that
# differ from these enter the run signature, so existing run folders still resume.
RECIPE_DEFAULTS = {'augment': False, 'loss': 'silog', 'silog_lambda': .5, 'silog_sqrt': False,
                   'silog_batch': False, 'train_target': 'input', 'lr_schedule': 'cosine', 'clip_grad': 1.,
                   'decoder': 'dpt', 'evaluation': 'v2', 'validate_every': 1., 'train_data': 'labeled'}
TRAIN_DATA = {'labeled': 'NYUv2 labeled MAT, official train scenes minus the validation scenes',
              'sync': 'NYUv2 raw frames of the BTS/ZoeDepth sync list, minus validation and test scenes'}
SCHEDULES = {'cosine': 'per-step linear warmup then cosine to zero',
             'onecycle': 'per-step OneCycle (div_factor 1, pct_start 0.7, final_div_factor 1e4, '
                         'momentum 0.85-0.95), as in ZoeDepth'}


def recipe(args):
    """The recipe options of `args` (defaults for options an older caller lacks)."""
    return {key: getattr(args, key, default) for key, default in RECIPE_DEFAULTS.items()}


def amp_dtype(name, device):
    """torch dtype for --amp (None = FP32)."""
    if name == 'off':
        return None
    if device.type != 'cuda':
        raise ValueError('--amp requires CUDA; use --amp off for CPU')
    if name == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('GPU does not support bf16; use --amp fp16 or --amp off')
    return torch.bfloat16 if name == 'bf16' else torch.float16


def run_setup(args, architecture, initialization):
    """Pixel preset, backbone adaptation and per-group learning rates of one run.

    scratch: every parameter trains from random init at ``--lr`` (Pixel-Depth uses
    ``--scratch-pixel-preset``; LoRA never applies, a frozen random backbone is not
    a scratch baseline). finetune: pretrained backbone; DINO/DA3 update all weights
    at ``--finetune-lr``, Pixel-Depth uses LoRA at ``--lora-lr`` when
    ``--lora-rank`` > 0. probe: pretrained backbone frozen for every model. The new
    DPT decoder always uses ``--head-lr`` (default ``--lr``), as in scratch.
    """
    if initialization not in INITIALIZATIONS:
        raise ValueError('Unknown initialization')
    if architecture == 'dav2' and initialization == 'scratch':
        raise ValueError('dav2 is defined by its pretrained weights; scratch would be dinov2 scratch')
    pixel = architecture == 'pixel_depth'
    if initialization == 'scratch':
        preset = getattr(args, 'scratch_pixel_preset', 'matched') if pixel else 'matched'
        adaptation = 'full'
        lr = {'head': args.lr, 'backbone': args.lr}
    else:
        preset = getattr(args, 'pixel_depth_preset', 'matched') if pixel else 'matched'
        lr = {'head': getattr(args, 'head_lr', None) or args.lr}
        if initialization == 'probe':
            adaptation = 'frozen'
        elif pixel and getattr(args, 'lora_rank', 0) > 0:
            adaptation = 'lora'
            lr['lora'] = getattr(args, 'lora_lr', 1e-4)
        else:
            adaptation = 'full'
            lr['backbone'] = getattr(args, 'finetune_lr', 1e-5)
        if architecture == 'dav2':
            # Pretrained DPT: ZoeDepth/Depth Anything train it at lr/50 like the encoder
            # (midas_lr_factor = encoder_lr_factor = 50), i.e. --finetune-lr.
            lr['dpt'] = getattr(args, 'finetune_lr', 1e-5)
    if getattr(args, 'decoder', 'dpt') == 'zoedepth':
        # ZoeDepth's own modules (seed bins, attractors, log-binomial) train at the base lr.
        lr['bins'] = getattr(args, 'bins_lr', None) or lr['head']
    large = pixel and preset == 'pixelumm_8b'
    base_dtype ='bfloat16' if adaptation == 'lora' or (adaptation == 'frozen' and large) else None
    return {'pixel_preset': preset, 'adaptation': adaptation, 'lr': lr, 'base_dtype': base_dtype}


def run_signature(args, architecture, seed, split, initialization='scratch', source=None):
    """Everything that defines one run. --resume refuses to continue a run whose
    signature changed (the pretrained file path is excluded, so weights can move)."""
    setup = run_setup(args, architecture, initialization)
    options = recipe(args)
    result = {'protocol': PROTOCOLS[initialization], 'architecture': architecture, 'size': args.size,
            'initialization': initialization, 'seed': seed, 'split': split,
            'image_size': [args.height, args.width], 'epochs': args.epochs,
            'batch_size': args.batch_size, 'accumulate': args.accumulate,
            'lr': setup['lr'], 'warmup_epochs': getattr(args, 'warmup_epochs', 0.),
            'schedule': SCHEDULES[options['lr_schedule']],
            'weight_decay': args.weight_decay, 'amp': args.amp,
            'optimizer': getattr(args, 'optimizer', 'adamw'), 'adaptation': setup['adaptation'],
            'gradient_checkpointing': args.gradient_checkpointing}
    result.update({key: value for key, value in options.items()
                   if key != 'lr_schedule' and value != RECIPE_DEFAULTS[key]})
    if architecture == 'pixel_depth' and setup['pixel_preset'] != 'matched':
        result['pixel_preset'] = setup['pixel_preset']
    if setup['adaptation'] == 'lora':
        result.update(lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    if setup['base_dtype']:
        result['base_dtype'] = setup['base_dtype']
    if setup['adaptation'] != 'full':
        result['checkpoint_storage'] = 'shared_frozen_base'
    if initialization != 'scratch':
        result['pretrained'] = {k: v for k, v in source.items() if k != 'path'}
    if options['train_data'] == 'sync':
        # Which frames were used (count + hash of the list), not the 20k paths themselves.
        result['sync_train'] = getattr(args, 'sync_info', None)
    return result


def parse_args(argv=None, description=None):
    """Parse and validate the options of train.py. Returns (parser, args)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--work-dir', required=True, help='Dataset cache and experiment results directory')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--backbone', choices=tuple(BACKBONES), default=None,
                       help='Backbone to train: dinov2, dinov3, pixelumm or todos (the three; default)')
    which.add_argument('--models', nargs='+', choices=ARCHITECTURES,
                       help='Advanced: explicit architecture list (e.g. the legacy da3 protocol)')
    parser.add_argument('--initializations', nargs='+', choices=INITIALIZATIONS, default=['scratch', 'finetune'],
                        help='scratch; finetune (pretrained, native adaptation); probe (pretrained backbone frozen, decoder only)')
    parser.add_argument('--pretrained-manifest', help='JSON sources keyed by architecture; required for finetune/probe')
    parser.add_argument('--pixel-depth-preset', choices=('matched', 'pixelumm_8b'), default='matched',
                        help='Pixel-Depth backbone for finetune/probe')
    parser.add_argument('--scratch-pixel-preset', choices=('matched', 'pixelumm_8b'), default='matched',
                        help='Pixel-Depth backbone for scratch; trained in full, never with LoRA')
    parser.add_argument('--lora-rank', type=int, default=0, help='Pixel UND LoRA rank for finetune; 0 = full fine-tuning')
    parser.add_argument('--lora-alpha', type=float, default=16.)
    parser.add_argument('--optimizer', choices=('adamw', 'adafactor'), default='adamw')
    parser.add_argument('--lr', type=float, default=1e-4, help='Scratch learning rate (all parameters)')
    parser.add_argument('--head-lr', type=float, help='New DPT decoder in finetune/probe; default --lr')
    parser.add_argument('--finetune-lr', type=float, default=1e-5, help='Pretrained backbone in full fine-tuning')
    parser.add_argument('--lora-lr', type=float, default=1e-4, help='LoRA adapters')
    parser.add_argument('--warmup-epochs', type=float, default=1., help='Linear warmup before cosine decay')
    parser.add_argument('--lr-schedule', choices=tuple(SCHEDULES), default=RECIPE_DEFAULTS['lr_schedule'],
                        help='cosine: warmup + cosine (v2); onecycle: ZoeDepth OneCycle (ignores --warmup-epochs)')
    parser.add_argument('--clip-grad', type=float, default=RECIPE_DEFAULTS['clip_grad'],
                        help='Max gradient norm per optimizer step (ZoeDepth: 0.1)')
    parser.add_argument('--loss', choices=('silog', 'berhu', 'berhu_rmse'), default=RECIPE_DEFAULTS['loss'],
                        help='silog: log-depth scale-invariant (depth_loss); berhu / berhu_rmse: adaptive BerHu in meters')
    parser.add_argument('--silog-lambda', type=float, default=RECIPE_DEFAULTS['silog_lambda'],
                        help='Scale-invariant weight of the SILog loss (ZoeDepth/BTS: 0.85)')
    parser.add_argument('--silog-sqrt', action='store_true',
                        help='SILog as 10*sqrt(...), the ZoeDepth/BTS form')
    parser.add_argument('--augment', action='store_true',
                        help='ZoeDepth NYU augmentation: rotation ±1°, horizontal flip, gamma/brightness/color')
    parser.add_argument('--silog-batch', action='store_true',
                        help='SILog over all valid pixels of the batch (ZoeDepth) instead of per image')
    parser.add_argument('--train-target', choices=('input', 'full'), default=RECIPE_DEFAULTS['train_target'],
                        help='input: target resized to the input (v2); full: loss at the 480x640 ground truth '
                             'on the upsampled prediction (ZoeDepth)')
    parser.add_argument('--decoder', choices=('dpt', 'zoedepth'), default=RECIPE_DEFAULTS['decoder'],
                        help='dpt: DPT with exp output (v2); zoedepth: DPT + ZoeDepth metric-bins head')
    parser.add_argument('--bins-lr', type=float, help='ZoeDepth metric-bins modules; default the decoder lr')
    parser.add_argument('--evaluation', choices=('v2', 'zoedepth'), default=RECIPE_DEFAULTS['evaluation'],
                        help='zoedepth: flip test-time averaging and align_corners=True upsampling')
    parser.add_argument('--validate-every', type=float, default=RECIPE_DEFAULTS['validate_every'],
                        help='Validation interval in epochs, e.g. 0.25 (ZoeDepth); the best one becomes best.pt')
    parser.add_argument('--train-data', choices=tuple(TRAIN_DATA), default=RECIPE_DEFAULTS['train_data'],
                        help='labeled: the 725 labeled images (v2); sync: the ~24k raw frames of the ZoeDepth/BTS '
                             'list, without validation/test scenes. Validation and test are the labeled sets for both')
    parser.add_argument('--sync-dir', help='BTS sync.zip (read without extracting) or the folder with its scenes '
                             '(kitchen_0028b/rgb_00045.jpg, ...)')
    parser.add_argument('--size', choices=('small', 'large', 'tiny'), default='small')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--accumulate', type=int, default=4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--height', type=int, default=224)
    parser.add_argument('--width', type=int, default=294)
    parser.add_argument('--weight-decay', type=float, default=.01)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--val-fraction', type=float, default=.1)
    parser.add_argument('--amp', choices=('off', 'bf16', 'fp16'), default='off')
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--visual-samples', type=int, default=8, help='Fixed test examples per seed; 0 disables PNG/HTML export')
    parser.add_argument('--preview-samples', type=int, default=4,
                        help='Fixed validation examples in the training preview saved every 5%% of the epochs; 0 disables')
    parser.add_argument('--visuals-only', action='store_true', help='Export existing best checkpoints without training')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--offline', action='store_true', help='Require local dataset files and never attempt network downloads')
    parser.add_argument('--labeled-mat', help='Existing official NYUv2 labeled MAT; skip its download')
    parser.add_argument('--splits-mat', help='Existing official splits MAT; skip its download')
    args = parser.parse_args(argv)
    if args.models is None:
        args.models = list(BACKBONES[args.backbone or 'todos'])

    for name in ('epochs', 'batch_size', 'accumulate', 'height', 'width'):
        if getattr(args, name) <= 0:
            parser.error(f'{name} must be positive')
    if len(set(args.models)) != len(args.models) or len(set(args.initializations)) != len(args.initializations):
        parser.error('Models and initializations must be distinct')
    if args.lora_rank < 0 or args.lora_alpha <= 0:
        parser.error('LoRA rank must be >=0 and alpha positive')
    if args.lora_rank and ('pixel_depth' not in args.models or 'finetune' not in args.initializations):
        # Not an error, so one launcher (treinar_local.sh) serves every --backbone choice.
        print('Note: --lora-rank is unused; it applies only to pixelumm (pixel_depth) fine-tuning', file=sys.stderr)
    if min(args.lr, args.finetune_lr, args.lora_lr, args.head_lr or args.lr) <= 0 or args.warmup_epochs < 0:
        parser.error('Learning rates must be positive and warmup-epochs nonnegative')
    if not 0 <= args.silog_lambda <= 1 or args.clip_grad <= 0 or not 0 < args.validate_every <= 1:
        parser.error('silog-lambda must be in [0,1], clip-grad positive and validate-every in (0,1]')
    if args.loss != 'silog' and (args.silog_sqrt or args.silog_batch or args.silog_lambda != RECIPE_DEFAULTS['silog_lambda']):
        parser.error('--silog-lambda/--silog-sqrt/--silog-batch apply only to --loss silog')
    if args.bins_lr is not None and (args.decoder != 'zoedepth' or args.bins_lr <= 0):
        parser.error('--bins-lr must be positive and requires --decoder zoedepth')
    if 'dav2' in args.models and 'scratch' in args.initializations:
        parser.error('dav2 (Depth Anything V2 weights) runs only as finetune/probe; '
                     'use --initializations finetune (scratch would just be dinov2 scratch)')
    if args.train_data == 'sync' and not args.sync_dir and not (args.visuals_only or args.dry_run):
        parser.error('--train-data sync requires --sync-dir (see scripts/data/baixar_nyu_sync.sh)')
    if args.workers < 0 or args.weight_decay < 0 or not 0 < args.val_fraction < 1:
        parser.error('Invalid workers/weight-decay/val-fraction')
    if args.visual_samples < 0 or args.preview_samples < 0:
        parser.error('visual-samples and preview-samples must be nonnegative')
    if args.visuals_only and args.prepare_only:
        parser.error('visuals-only and prepare-only cannot be combined')
    if args.visuals_only and args.visual_samples == 0:
        parser.error('visuals-only requires visual-samples > 0')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be distinct')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; install the matching PyTorch build or use --device cpu')
    amp_dtype(args.amp, device)
    return parser, args


def build_plan(parser, args):
    """Validate pretrained sources, estimate resources and print the plan.

    Returns (plan, declared_sources). Nothing is written to disk here.
    """
    pretrained_modes = [m for m in args.initializations if m != 'scratch']
    training_run = not args.visuals_only and not args.prepare_only
    declared, warnings = {}, []
    if pretrained_modes and training_run and not args.pretrained_manifest:
        if not args.dry_run:
            parser.error('--pretrained-manifest is required for finetune/probe; use --initializations scratch for scratch only')
        warnings.append('No --pretrained-manifest: finetune/probe cannot run without one')
    if pretrained_modes and training_run and args.pretrained_manifest:
        # Validated before --dry-run returns and before any download or training.
        declared = read_manifest(args.pretrained_manifest, verify_hash=False)
        missing = set(args.models) - set(declared)
        if missing:
            parser.error(f'Missing pretrained sources: {sorted(missing)}')
        absent = [name for name in args.models if not Path(declared[name]['path']).exists()]
        if absent and not args.dry_run:
            parser.error(f'Pretrained weights not found for {absent}; check the manifest paths')
        if 'pixel_depth' in args.models and declared['pixel_depth']['scope'] == 'pixelumm_und' and args.pixel_depth_preset != 'pixelumm_8b':
            parser.error('Official PixelUMM UND requires --pixel-depth-preset pixelumm_8b; Small weights are incompatible')
    runs_plan = {}
    for initialization in args.initializations:
        for arch in args.models:
            setup = run_setup(args, arch, initialization)
            patch = 16 if arch == 'dinov3' or (arch == 'pixel_depth' and setup['pixel_preset'] == 'pixelumm_8b') else 14
            resource = model_resources(arch, args.size, setup['pixel_preset'], args.optimizer,
                                       args.lora_rank, args.lora_alpha, setup['adaptation'])
            runs_plan[f'{arch}/{initialization}'] = {**setup, 'patch_size': patch, 'resources': resource}
            if args.height % patch or args.width % patch:
                warnings.append(f'{arch}/{initialization}: {args.height}x{args.width} is not a multiple of patch {patch}; '
                                'the input is replicate-padded (use multiples of 112, e.g. 336x448, to avoid padding for all models)')
            if args.optimizer == 'adafactor' and setup['adaptation'] != 'full':
                warnings.append(f'{arch}/{initialization}: Adafactor scales steps by parameter RMS; zero-initialized LoRA B '
                                'and decoder biases barely move at small lr. Prefer --optimizer adamw')
    plan = {'protocols': PROTOCOLS, 'dataset': 'NYUv2 labeled, official train/test + scene holdout',
            'train_data': TRAIN_DATA[args.train_data],
            'models': args.models, 'size': args.size, 'optimizer': args.optimizer,
            'initializations': args.initializations, 'pretrained_manifest': args.pretrained_manifest,
            'pixel_depth_preset': {'scratch': args.scratch_pixel_preset, 'pretrained': args.pixel_depth_preset},
            'lora': {'rank': args.lora_rank, 'alpha': args.lora_alpha},
            'warmup_epochs': args.warmup_epochs, 'recipe': recipe(args), 'runs': runs_plan,
            'image_size': [args.height, args.width], 'effective_batch': args.batch_size*args.accumulate,
            'epochs': args.epochs, 'seeds': args.seeds, 'device': args.device,
            'visual_samples': args.visual_samples, 'visuals_only': args.visuals_only, 'offline': args.offline,
            'evaluation': 'original-resolution NYU crop; per-image mean; raw and median-aligned; best raw val AbsRel',
            'not_official_reproduction': 'Controlled backbone ablation; no large-scale teacher/student pretraining',
            'code_version': code_version(), 'warnings': warnings}
    print(json.dumps(plan, indent=2), flush=True)
    for warning in warnings:
        print(f'WARNING: {warning}', file=sys.stderr, flush=True)
    return plan, declared


def check_gpu_memory(parser, args, plan):
    """Refuse to start when weights + gradients + optimizer state cannot fit on the GPU."""
    device = torch.device(args.device)
    if device.type != 'cuda' or args.visuals_only or args.prepare_only:
        return
    available, _ = torch.cuda.mem_get_info(device)
    for name, run in plan['runs'].items():
        needed = run['resources']['training_bytes_lower_bound']
        if needed >= available:
            parser.error(f'{name}: weights + gradients + {args.optimizer} state need at least '
                f'{needed/1024**3:.1f} GiB before activations, but only {available/1024**3:.1f} GiB CUDA memory is free. '
                'For PixelUMM 8B use --lora-rank or the probe initialization.')


def check_disk_space(args, plan, root, labeled_bytes):
    """Per-run trainable checkpoints for every seed, plus each frozen base once."""
    import shutil
    runs_plan = plan['runs']
    checkpoint_budget = 64*1024**2 if args.visuals_only else (
        sum(r['resources']['checkpoint_peak_bytes_estimated'] for r in runs_plan.values()) * len(args.seeds)
        + sum(r['resources']['frozen_base_bytes'] for r in runs_plan.values()) + 512*1024**2)
    dataset_budget = 0 if args.labeled_mat or (root/'downloads/nyu_depth_v2_labeled.mat').exists() else labeled_bytes
    if shutil.disk_usage(root).free < checkpoint_budget + dataset_budget:
        raise OSError(f'Need approximately {(checkpoint_budget+dataset_budget)/1024**3:.1f} GiB free in {root}; select a larger disk')
