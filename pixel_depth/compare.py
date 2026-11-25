# SPDX-License-Identifier: Apache-2.0
"""Compare depth backbones with scratch training and pretrained fine-tuning."""
import argparse
import csv
import functools
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .comparison_models import (build_comparison_model, ARCHITECTURES, DEFAULT_ARCHITECTURES, LABELS,
                                INITIALIZATIONS, run_name)
from .lora import (configure_lora, freeze_backbone, frozen_state, adaptation_state, restore_state,
                   frozen_base_key, frozen_base_path)
from .pretraining import read_manifest, apply_pretrained
from .resources import make_optimizer, model_resources
from .losses import depth_loss, image_depth_metrics
from .nyu import LABELED_URL, SPLITS_URL, LABELED_BYTES, NYUDataset, download, prepare_split


# v2: per-group learning rates, per-step warmup+cosine schedule, scratch never uses LoRA.
PROTOCOL = 'nyuv2-monocular-scratch-v2'
TRANSFER_PROTOCOL = 'nyuv2-monocular-finetune-v2'
PROBE_PROTOCOL = 'nyuv2-monocular-probe-v1'
PROTOCOLS = {'scratch': PROTOCOL, 'finetune': TRANSFER_PROTOCOL, 'probe': PROBE_PROTOCOL}


def atomic_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader(dataset, args, epoch=None, seed=0):
    generator = torch.Generator().manual_seed(seed + (epoch or 0))
    return DataLoader(dataset, batch_size=args.batch_size if epoch is not None else 1,
                      shuffle=epoch is not None, generator=generator,
                      num_workers=args.workers, pin_memory=args.device.startswith('cuda'),
                      persistent_workers=False)


@torch.no_grad()
def evaluate(model, dataset, args, device, amp_dtype=None):
    model.eval()
    sums = {}
    count = 0
    for batch in loader(dataset, args):
        image = batch['image'].to(device)
        with torch.autocast(device.type, enabled=amp_dtype is not None, dtype=amp_dtype):
            prediction = model(image)['depth']
        target = batch['depth'].to(device)
        mask = batch['valid'].to(device)
        prediction = F.interpolate(prediction.float(), target.shape[-2:], mode='bilinear', align_corners=False)
        for p, t, valid in zip(prediction, target, mask):
            p, t = p[valid], t[valid]
            if not len(p):
                continue
            if not torch.isfinite(p).all():
                raise FloatingPointError('Nonfinite evaluation prediction')
            # Raw metrics and independently median-aligned metrics are both reported.
            for name, value in image_depth_metrics(p, t).items():
                sums[name] = sums.get(name, 0.) + value
            count += 1
    if not count:
        raise ValueError('Empty evaluation set')
    return {**{key: value/count for key, value in sums.items()}, 'images': count}


def _amp(args, device):
    if args.amp == 'off':
        return None
    if device.type != 'cuda':
        raise ValueError('--amp requires CUDA; use --amp off for CPU')
    if args.amp == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('GPU does not support bf16; use --amp fp16 or --amp off')
    return torch.bfloat16 if args.amp == 'bf16' else torch.float16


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
    large = pixel and preset == 'pixelumm_8b'
    base_dtype = 'bfloat16' if adaptation == 'lora' or (adaptation == 'frozen' and large) else None
    return {'pixel_preset': preset, 'adaptation': adaptation, 'lr': lr, 'base_dtype': base_dtype}


def parameter_groups(model, lr):
    """Trainable parameters split into decoder ('head'), 'backbone' and 'lora' groups."""
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if '.lora_A' in name or '.lora_B' in name:
            kind = 'lora'
        elif name.startswith('backbone.'):
            kind = 'backbone'
        else:
            kind = 'head'
        groups.setdefault(kind, []).append(parameter)
    if set(groups) - set(lr):
        raise ValueError(f'No learning rate for parameter groups {sorted(set(groups) - set(lr))}')
    return [{'params': parameters, 'lr': lr[kind], 'name': kind} for kind, parameters in groups.items()]


def warmup_cosine(warmup, total):
    """Per-optimizer-step factor: linear warmup, then cosine decay to zero."""
    def factor(step):
        if step < warmup:
            return (step+1)/(warmup+1)
        return .5*(1+math.cos(math.pi*min((step-warmup)/max(1, total-warmup), 1.)))
    return factor


@functools.lru_cache(maxsize=1)
def code_version():
    """Git commit of the running code; a dirty tree also records what differs."""
    root = Path(__file__).resolve().parents[1]
    def git(*command):
        return subprocess.run(['git', *command], cwd=root, capture_output=True, timeout=120, check=True).stdout
    try:
        commit = git('rev-parse', 'HEAD').decode().strip()
        code = ('pixel_depth', 'scripts', 'configs', 'tests', 'pyproject.toml')
        modified = git('diff', 'HEAD', '--', *code)
        untracked = sorted(git('ls-files', '--others', '--exclude-standard', '--', *code).decode().splitlines())
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'note': 'not a git checkout or git unavailable'}
    return {'commit': commit, 'dirty': bool(modified or untracked),
            'diff_sha256': hashlib.sha256(modified).hexdigest() if modified else None,
            'untracked_files': untracked}


def _signature(args, architecture, seed, split, initialization='scratch', source=None):
    setup = run_setup(args, architecture, initialization)
    result = {'protocol': PROTOCOLS[initialization], 'architecture': architecture, 'size': args.size,
            'initialization': initialization, 'seed': seed, 'split': split,
            'image_size': [args.height, args.width], 'epochs': args.epochs,
            'batch_size': args.batch_size, 'accumulate': args.accumulate,
            'lr': setup['lr'], 'warmup_epochs': getattr(args, 'warmup_epochs', 0.),
            'schedule': 'per-step linear warmup then cosine to zero',
            'weight_decay': args.weight_decay, 'amp': args.amp,
            'optimizer': getattr(args, 'optimizer', 'adamw'), 'adaptation': setup['adaptation'],
            'gradient_checkpointing': args.gradient_checkpointing}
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
    return result


ADAPTATION_NAMES = {'full': 'full', 'lora': 'lora_and_decoder', 'frozen': 'decoder_only'}


def train_one(args, architecture, seed, split, labeled, root, initialization='scratch', source=None):
    setup = run_setup(args, architecture, initialization)
    if initialization != 'scratch' and source is None:
        raise ValueError(f'Missing pretrained source for {architecture}; refusing scratch fallback')
    device = torch.device(args.device)
    amp_dtype = _amp(args, device)
    optimizer_name = getattr(args, 'optimizer', 'adamw')
    root = Path(root)
    output = root/run_name(architecture, initialization, seed)
    output.mkdir(parents=True, exist_ok=True)
    signature = _signature(args, architecture, seed, split, initialization, source)
    last, best = output/'last.pt', output/'best.pt'
    previous = None
    if (output/'run.json').exists():
        previous = json.loads((output/'run.json').read_text())
        if previous['signature'] != signature:
            raise ValueError(f'Configuration differs from existing run {output}; use a new --work-dir')
        if not args.resume:
            raise FileExistsError(f'Existing run {output}; use --resume or a new --work-dir')
    elif any(output.iterdir()):
        raise ValueError(f'Unexpected files in {output}; use a new --work-dir')
    # A finished run returns before any (possibly multi-GB) weights are read.
    if (output/'test.json').exists() and args.resume:
        print(f'Already evaluated: {output}', flush=True)
        return json.loads((output/'test.json').read_text())
    if args.resume and not last.exists() and best.exists():
        raise ValueError('Missing last.pt; cannot resume optimizer from best.pt')
    resuming = bool(args.resume and last.exists())
    adaptation = setup['adaptation']
    frozen = adaptation != 'full'
    base_dtype = torch.bfloat16 if setup['base_dtype'] else None
    base_path = frozen_base_path(root, signature) if frozen else None
    if resuming and frozen and not base_path.exists():
        raise FileNotFoundError(f'Frozen backbone companion is missing: {base_path}')
    seed_all(seed)
    model, config = build_comparison_model(architecture, args.size, args.gradient_checkpointing,
            pixel_preset=setup['pixel_preset'], backbone_dtype=base_dtype)
    if initialization == 'scratch':
        transfer = None
    elif resuming:
        # last.pt (+ the shared frozen base) holds every tensor: skip the source.
        transfer = previous.get('pretrained_transfer')
    else:
        transfer = apply_pretrained(model, architecture, source)
    adapter = None
    if adaptation == 'lora':
        adapter = configure_lora(model, args.lora_rank, args.lora_alpha)
    elif adaptation == 'frozen':
        adapter = freeze_backbone(model, base_dtype)
    model.to(device)
    parameters = sum(p.numel() for p in model.parameters())
    metadata = {'signature': signature, 'model_config': config, 'parameters': parameters,
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'torch': str(torch.__version__), 'device': str(device),
                'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                'code_version': code_version(),
                'head': 'shared DPT design; identical initial weights for matched sizes and seed',
                'source_provenance': json.loads((Path(__file__).resolve().parent/'BACKBONE_PROVENANCE.json').read_text()),
                'pretrained_transfer': transfer, 'adaptation': adapter,
                'lora': adapter if adaptation == 'lora' else None,
                'pretrained_path': source.get('path') if source else None,
                'baseline_note': 'Official DINO backbones; legacy DA3 is a separate monocular ablation; PixelUMM UND transfer is a depth adaptation' }
    (output/'run.json').write_text(json.dumps(metadata, indent=2)+'\n')
    resource = model_resources(architecture, args.size, setup['pixel_preset'], optimizer_name,
                               getattr(args, 'lora_rank', 0), getattr(args, 'lora_alpha', 16.), adaptation)
    needed = resource['checkpoint_peak_bytes_estimated']
    if frozen and not base_path.exists():
        needed += resource['frozen_base_bytes']
    free = shutil.disk_usage(output).free
    if free < needed + 512*1024**2:
        raise OSError(f'Need approximately {needed/1024**3:.1f} GiB for checkpoints in {output}')
    checkpoint_extra = {}
    if frozen:
        key, fields = frozen_base_key(signature)
        if not base_path.exists():
            base_path.parent.mkdir(parents=True, exist_ok=True)
            print(f'Writing shared frozen backbone once: {base_path}', flush=True)
            atomic_save({'format': 'pixel-depth-frozen-base-v2', 'key': key, 'fields': fields,
                         'model': frozen_state(model)}, base_path)
        checkpoint_extra = {'frozen_base': Path(os.path.relpath(base_path, output)).as_posix(),
                            'frozen_base_key': key}
    def model_state():
        return adaptation_state(model) if frozen else model.state_dict()
    training = NYUDataset(labeled, split['train'], (args.height, args.width), training=True)
    validation = NYUDataset(labeled, split['val'], (args.height, args.width))
    steps_per_epoch = math.ceil(math.ceil(len(training)/args.batch_size)/args.accumulate)
    total_steps = steps_per_epoch*args.epochs
    warmup = min(round(getattr(args, 'warmup_epochs', 0.)*steps_per_epoch), total_steps-1)
    optimizer = make_optimizer(parameter_groups(model, setup['lr']), optimizer_name, args.lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(warmup, total_steps))
    scaler = torch.amp.GradScaler('cuda', enabled=amp_dtype == torch.float16)
    start, best_score, steps, cumulative_seconds = 0, math.inf, 0, 0.
    peak = 0
    if resuming:
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['signature'] != signature:
            raise ValueError('Checkpoint signature mismatch')
        restore_state(model, saved, last)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        start, best_score, steps = saved['epoch'], saved['best_score'], saved['steps']
        cumulative_seconds = saved['training_seconds']
        peak = saved.get('peak_cuda_allocated_bytes', 0)
        torch.set_rng_state(saved['rng'])
        if device.type == 'cuda' and saved['cuda_rng']:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        # A crash after logging but before checkpoint publication can leave a stale line.
        history = output/'metrics.jsonl'
        if history.exists():
            rows = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
            history.write_text(''.join(json.dumps(row)+'\n' for row in rows if row['epoch'] <= start))
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    print(f'Training {architecture} ({initialization}, {ADAPTATION_NAMES[adaptation]}), seed={seed}, '
          f'parameters={parameters:,}, lr={setup["lr"]}, epoch={start+1}/{args.epochs}', flush=True)
    for epoch in range(start, args.epochs):
        model.train()
        batches = loader(training, args, epoch=epoch, seed=seed)
        optimizer.zero_grad(set_to_none=True)
        total, seen = 0., 0
        sync(device)
        began = time.perf_counter()
        for index, batch in enumerate(batches):
            image = batch['image'].to(device, non_blocking=True)
            target = batch['depth'].to(device, non_blocking=True)
            valid = batch['valid'].to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp_dtype is not None, dtype=amp_dtype):
                prediction = model(image)
                loss = depth_loss(prediction, target, valid)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in {architecture}; try --amp off or a smaller --lr')
            # Correctly normalize the final partial accumulation window.
            window_start = (index//args.accumulate)*args.accumulate
            window_size = min(args.accumulate, len(batches)-window_start)
            scaler.scale(loss/window_size).backward()
            total += loss.item()*len(image)
            seen += len(image)
            if (index+1) % args.accumulate == 0 or index+1 == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                steps += 1
            if (index+1) % 25 == 0:
                print(f'{architecture} epoch {epoch+1} batch {index+1}/{len(batches)} loss={total/seen:.5f}', flush=True)
        sync(device)
        seconds = time.perf_counter()-began
        cumulative_seconds += seconds
        metrics = evaluate(model, validation, args, device, amp_dtype)
        if device.type == 'cuda':
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        improved = metrics['raw_abs_rel'] < best_score
        if improved:
            best_score = metrics['raw_abs_rel']
            atomic_save({'format': 'pixel-depth-comparison-v1', 'signature': signature,
                         'model': model_state(), **checkpoint_extra, 'epoch': epoch+1}, best)
        record = {'epoch': epoch+1, 'loss': total/seen, 'validation': metrics,
                  'training_seconds': seconds, 'optimizer_steps': steps,
                  'next_lr': {group['name']: lr for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr())}}
        atomic_save({'format': 'pixel-depth-comparison-v1', 'signature': signature,
                     'model': model_state(), **checkpoint_extra, 'optimizer': optimizer.state_dict(),
                     'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                     'epoch': epoch+1, 'best_score': best_score, 'steps': steps,
                     'training_seconds': cumulative_seconds, 'peak_cuda_allocated_bytes': peak,
                     'rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}, last)
        with (output/'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(record)+'\n')
        print(json.dumps({'model': architecture, **record}), flush=True)
    if not best.exists():
        raise ValueError('No best checkpoint produced')
    selected = torch.load(best, map_location='cpu', weights_only=True)
    restore_state(model, selected, best)
    test = NYUDataset(labeled, split['test'], (args.height, args.width))
    sync(device)
    began = time.perf_counter()
    metrics = evaluate(model, test, args, device, amp_dtype)
    sync(device)
    result = {'architecture': architecture, 'initialization': initialization, 'seed': seed, 'parameters': parameters,
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'adaptation': ADAPTATION_NAMES[adaptation],
              'pixel_preset': setup['pixel_preset'] if architecture == 'pixel_depth' else 'not_applicable',
              'lora_rank': args.lora_rank if adaptation == 'lora' else 0,
              'epochs': args.epochs, 'best_epoch': selected['epoch'], 'training_seconds': cumulative_seconds,
              'test_seconds': time.perf_counter()-began, 'peak_cuda_allocated_bytes': peak,
              'optimizer_steps': steps, **metrics}
    (output/'test.json').write_text(json.dumps(result, indent=2)+'\n')
    del model, optimizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


ADAPTATION_LABELS = {'lora_and_decoder': ' + LoRA', 'decoder_only': ' (backbone congelado)'}
METRIC_ROWS = [('raw_abs_rel', 'AbsRel bruto ↓'), ('raw_rmse', 'RMSE bruto (m) ↓'),
    ('raw_delta1', 'δ₁ bruto ↑'), ('median_aligned_abs_rel', 'AbsRel alinhado ↓'),
    ('median_aligned_delta1', 'δ₁ alinhado ↑'), ('parameters', 'Parâmetros'),
    ('trainable_parameters', 'Parâmetros treináveis'), ('best_epoch', 'Melhor época'),
    ('training_seconds', 'Treino (s)'), ('peak_cuda_allocated_bytes', 'Pico CUDA alocado (bytes)')]
COUNT_METRICS = {'parameters', 'trainable_parameters', 'best_epoch', 'peak_cuda_allocated_bytes'}


def row_label(row):
    """Name that states what was actually trained (preset and adaptation)."""
    arch = row['architecture']
    label = LABELS[arch]
    if arch == 'pixel_depth':
        label = 'PixelUMM UND 8B' if row.get('pixel_preset') == 'pixelumm_8b' else 'Pixel-Depth'
    label += ADAPTATION_LABELS.get(row.get('adaptation'), '')
    if row['initialization'] == 'scratch' and row.get('adaptation', 'full') != 'full':
        label += ' (backbone aleatório congelado)'  # legacy runs only
    return label


def _format(key, item):
    if item is None:
        return '—'
    if key in COUNT_METRICS:
        text = f"{item['mean']:,.0f}"
        return text + (f" ± {item['std']:,.1f}" if item['std'] is not None else '')
    return f"{item['mean']:.5f}" + (f" ± {item['std']:.5f}" if item['std'] is not None else ' (uma seed)')


def summarize(results, output):
    if not results:
        raise ValueError('No experiment results')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = [dict(initialization='scratch', **r) if 'initialization' not in r else dict(r) for r in results]
    modes = list(dict.fromkeys(r['initialization'] for r in rows))
    summaries, reports = {}, []
    for mode in modes:
        mode_rows = [r for r in rows if r['initialization'] == mode]
        arches = list(dict.fromkeys(r['architecture'] for r in mode_rows))
        labels = {r['architecture']: row_label(r) for r in mode_rows}
        seeds = sorted({r['seed'] for r in mode_rows})
        pairs = {}
        for seed in seeds:
            selected = [r for r in mode_rows if r['seed'] == seed]
            if len(selected) != len(arches) or {r['architecture'] for r in selected} != set(arches):
                raise ValueError(f'Missing/duplicate architecture for seed {seed} in {mode}')
            pairs[seed] = {r['architecture']: r for r in selected}
        summary = {}
        for arch in arches:
            selected = [r for r in mode_rows if r['architecture'] == arch]
            summary[arch] = {'label': labels[arch]}
            for key, value in selected[0].items():
                if key not in ('architecture', 'initialization', 'seed') and isinstance(value, (int, float)):
                    values = [r[key] for r in selected]
                    summary[arch][key] = {'mean': float(np.mean(values)),
                        'std': float(np.std(values, ddof=1)) if len(values) > 1 else None}
        baseline = 'dinov2' if 'dinov2' in arches else ('da3' if 'da3' in arches else arches[0])
        summary['baseline'] = baseline
        summary['seeds'] = seeds
        summary['paired_abs_rel_improvement'] = []
        if 'pixel_depth' in arches and baseline != 'pixel_depth':
            base = summary[baseline]['raw_abs_rel']['mean']
            candidate = summary['pixel_depth']['raw_abs_rel']['mean']
            summary['pixel_depth_abs_rel_improvement_percent'] = 100*(base-candidate)/base if base else None
            for seed, pair in pairs.items():
                base = pair[baseline]['raw_abs_rel']
                candidate = pair['pixel_depth']['raw_abs_rel']
                summary['paired_abs_rel_improvement'].append({'seed': seed,
                    'abs_rel_improvement_percent': 100*(base-candidate)/base if base else None})
        summaries[mode] = summary
        reports += [f'## {mode}', '', f'Seeds: {seeds}. Média ± desvio amostral entre seeds.', '',
            '| Métrica | ' + ' | '.join(labels[a] for a in arches) + ' |',
            '| --- | ' + ' | '.join('---' for _ in arches) + ' |']
        for key, label in METRIC_ROWS:
            reports.append(f'| {label} | ' + ' | '.join(_format(key, summary[a].get(key)) for a in arches) + ' |')
        if summary['paired_abs_rel_improvement']:
            values = ', '.join(f"seed {p['seed']}: {p['abs_rel_improvement_percent']:+.2f}%"
                               for p in summary['paired_abs_rel_improvement'] if p['abs_rel_improvement_percent'] is not None)
            reports += ['', f'Redução pareada do AbsRel bruto de {labels["pixel_depth"]} vs {labels[baseline]} '
                        f'(positivo = menor erro): {values}.']
        reports.append('')
    # Keep the legacy one-mode summary layout for existing consumers.
    combined = summaries[modes[0]] if len(modes) == 1 else dict(summaries)
    index = {(r['architecture'], r['initialization'], r['seed']): r for r in rows}
    for mode in modes:
        if mode == 'scratch' or 'scratch' not in modes:
            continue
        gains = []
        for (arch, row_mode, seed), row in index.items():
            if row_mode != mode or (arch, 'scratch', seed) not in index:
                continue
            scratch = index[arch, 'scratch', seed]
            base = scratch['raw_abs_rel']
            gains.append({'architecture': arch, 'seed': seed,
                'same_backbone': row.get('pixel_preset', 'not_applicable') == scratch.get('pixel_preset', 'not_applicable'),
                'abs_rel_improvement_percent': 100*(base-row['raw_abs_rel'])/base if base else None})
        combined[f'{mode}_vs_scratch'] = gains
        reports += [f'## {mode} vs treino do zero', '',
                    '| Modelo | Seed | Mesmo backbone? | Redução do AbsRel bruto (%) |', '| --- | --- | --- | --- |']
        for item in gains:
            gain = item['abs_rel_improvement_percent']
            reports.append(f"| {row_label(index[item['architecture'], mode, item['seed']])} | {item['seed']} | "
                           f"{'sim' if item['same_backbone'] else 'não (arquiteturas diferentes)'} | "
                           f"{f'{gain:+.2f}' if gain is not None else 'indefinido'} |")
        reports.append('')
    unconverged = [r for r in rows if r.get('epochs') and r.get('best_epoch') == r['epochs']]
    with (output/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    (output/'comparison.json').write_text(json.dumps(combined, indent=2)+'\n')
    title = ' / '.join(dict.fromkeys(LABELS[r['architecture']] for r in rows))
    text = ['# ' + title, '', *reports]
    if unconverged:
        text += [f'**Atenção:** em {len(unconverged)} de {len(rows)} execuções a melhor época de validação foi a última; '
                 'o treino pode não ter convergido.', '']
    text += [
        'scratch: todos os parâmetros treinados do zero. finetune: backbone pré-treinado; DINO/DA3 atualizam todos os pesos, '
        'Pixel-Depth com LoRA treina apenas LoRA + decoder. probe: backbone pré-treinado congelado e só o decoder treina, '
        'o mesmo regime para todos os modelos.',
        'O decoder DPT é novo em todos os modos; learning rates por grupo (decoder/backbone/LoRA), warmup, '
        'pesos, dados de pré-treino e versão do código constam nos run.json. Os custos de pré-treino não estão no tempo de ajuste.',
        'Pixel-Depth com UND do PixelUMM é uma adaptação monocular para profundidade, sem branches de linguagem/geração.',
        'As seeds não eliminam a incerteza da seleção de cenas deste split.']
    (output/'comparison.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    for row in rows:
        print(f"{row['architecture']} {row['initialization']} seed={row['seed']} AbsRel={row['raw_abs_rel']:.5f}", flush=True)
    return combined


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', required=True, help='Dataset cache and experiment results directory')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--models', nargs='+', choices=ARCHITECTURES, default=list(DEFAULT_ARCHITECTURES))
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
    parser.add_argument('--visuals-only', action='store_true', help='Export existing best checkpoints without training')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--offline', action='store_true', help='Require local dataset files and never attempt network downloads')
    parser.add_argument('--labeled-mat', help='Existing official NYUv2 labeled MAT; skip its download')
    parser.add_argument('--splits-mat', help='Existing official splits MAT; skip its download')
    args = parser.parse_args(argv)
    for name in ('epochs', 'batch_size', 'accumulate', 'height', 'width'):
        if getattr(args, name) <= 0:
            parser.error(f'{name} must be positive')
    if len(set(args.models)) != len(args.models) or len(set(args.initializations)) != len(args.initializations):
        parser.error('Models and initializations must be distinct')
    if args.lora_rank < 0 or args.lora_alpha <= 0:
        parser.error('LoRA rank must be >=0 and alpha positive')
    if args.lora_rank and ('pixel_depth' not in args.models or 'finetune' not in args.initializations):
        parser.error('--lora-rank applies only to pixel_depth fine-tuning; add pixel_depth and finetune')
    if min(args.lr, args.finetune_lr, args.lora_lr, args.head_lr or args.lr) <= 0 or args.warmup_epochs < 0:
        parser.error('Learning rates must be positive and warmup-epochs nonnegative')
    if args.workers < 0 or args.weight_decay < 0 or not 0 < args.val_fraction < 1:
        parser.error('Invalid workers/weight-decay/val-fraction')
    if args.visual_samples < 0:
        parser.error('visual-samples must be nonnegative')
    if args.visuals_only and args.prepare_only:
        parser.error('visuals-only and prepare-only cannot be combined')
    if args.visuals_only and args.visual_samples == 0:
        parser.error('visuals-only requires visual-samples > 0')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be distinct')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; install the matching PyTorch build or use --device cpu')
    _amp(args, device)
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
            'models': args.models, 'size': args.size, 'optimizer': args.optimizer,
            'initializations': args.initializations, 'pretrained_manifest': args.pretrained_manifest,
            'pixel_depth_preset': {'scratch': args.scratch_pixel_preset, 'pretrained': args.pixel_depth_preset},
            'lora': {'rank': args.lora_rank, 'alpha': args.lora_alpha},
            'warmup_epochs': args.warmup_epochs, 'runs': runs_plan,
            'image_size': [args.height, args.width], 'effective_batch': args.batch_size*args.accumulate,
            'epochs': args.epochs, 'seeds': args.seeds, 'device': args.device,
            'visual_samples': args.visual_samples, 'visuals_only': args.visuals_only, 'offline': args.offline,
            'evaluation': 'original-resolution NYU crop; per-image mean; raw and median-aligned; best raw val AbsRel',
            'not_official_reproduction': 'Controlled backbone ablation; no large-scale teacher/student pretraining',
            'code_version': code_version(), 'warnings': warnings}
    print(json.dumps(plan, indent=2), flush=True)
    for warning in warnings:
        print(f'WARNING: {warning}', file=sys.stderr, flush=True)
    if args.dry_run:
        return
    if device.type == 'cuda' and training_run:
        available, _ = torch.cuda.mem_get_info(device)
        for name, run in runs_plan.items():
            needed = run['resources']['training_bytes_lower_bound']
            if needed >= available:
                parser.error(f'{name}: weights + gradients + {args.optimizer} state need at least '
                    f'{needed/1024**3:.1f} GiB before activations, but only {available/1024**3:.1f} GiB CUDA memory is free. '
                    'For PixelUMM 8B use --lora-rank or the probe initialization.')
    sources = {}
    if pretrained_modes and training_run:
        from .pretraining import source_metadata  # hashes are cached across runs
        sources = {a: source_metadata(declared[a]) for a in args.models}
        plan['pretrained_sources'] = sources
    root = Path(args.work_dir).expanduser().resolve()
    if args.offline:
        args.labeled_mat = args.labeled_mat or str(root/'downloads/nyu_depth_v2_labeled.mat')
        args.splits_mat = args.splits_mat or str(root/'downloads/splits.mat')
        for local_path in (args.labeled_mat, args.splits_mat):
            if not Path(local_path).expanduser().is_file():
                parser.error(f'Offline dataset file missing: {local_path}; stage it before entering the offline environment')
    root.mkdir(parents=True, exist_ok=True)
    # Per-run trainable checkpoints for every seed, plus each frozen base once.
    checkpoint_budget = 64*1024**2 if args.visuals_only else (
        sum(r['resources']['checkpoint_peak_bytes_estimated'] for r in runs_plan.values()) * len(args.seeds)
        + sum(r['resources']['frozen_base_bytes'] for r in runs_plan.values()) + 512*1024**2)
    dataset_budget = 0 if args.labeled_mat or (root/'downloads/nyu_depth_v2_labeled.mat').exists() else LABELED_BYTES
    if shutil.disk_usage(root).free < checkpoint_budget + dataset_budget:
        raise OSError(f'Need approximately {(checkpoint_budget+dataset_budget)/1024**3:.1f} GiB free in {root}; select a larger disk')
    (root/('visual_plan.json' if args.visuals_only else 'plan.json')).write_text(json.dumps(plan, indent=2)+'\n')
    labeled = Path(args.labeled_mat).expanduser().resolve() if args.labeled_mat else download(
        LABELED_URL, root/'downloads/nyu_depth_v2_labeled.mat', LABELED_BYTES)
    splits = Path(args.splits_mat).expanduser().resolve() if args.splits_mat else download(
        SPLITS_URL, root/'downloads/splits.mat')
    split = prepare_split(labeled, splits, root/'split.json', args.split_seed, args.val_fraction)
    print({name: len(split[name]) for name in ('train', 'val', 'test')}, flush=True)
    if args.prepare_only:
        return
    runs = root/'runs'
    if args.visuals_only:
        from .visual_comparison import export_visual_comparison
        export_visual_comparison(labeled, split, runs, root/'visuals', args.seeds,
                                 args.visual_samples, args.device, args.split_seed,
                                 architectures=args.models, initializations=args.initializations)
        return
    results = []
    for seed in args.seeds:
        for initialization in args.initializations:
            for architecture in args.models:
                results.append(train_one(args, architecture, seed, split, labeled, runs,
                        initialization, sources.get(architecture) if initialization != 'scratch' else None))
    summarize(results, root)
    if args.visual_samples:
        from .visual_comparison import export_visual_comparison
        export_visual_comparison(labeled, split, runs, root/'visuals', args.seeds,
                                 args.visual_samples, args.device, args.split_seed,
                                 architectures=args.models, initializations=args.initializations)
        print(f"Gallery: {root/'visuals/index.html'}", flush=True)


if __name__ == '__main__':
    main()
