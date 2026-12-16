# SPDX-License-Identifier: Apache-2.0
"""Files of one comparison run: folder checks, run.json, checkpoints and resume.

Each run lives in <work-dir>/runs/<architecture>[-finetune|-probe]-seed<N>/:

    run.json       configuration (signature), parameters, code version, weight sources
    metrics.jsonl  one line per epoch: training loss and validation metrics
    best.pt        weights of the epoch with the lowest validation AbsRel (used for the test)
    last.pt        weights + optimizer/scheduler/RNG state of the last epoch (used to resume)
    test.json      test-set result, written by test.py; marks the run as finished

Frozen backbones (LoRA/probe) are stored once per pretrained source in
<work-dir>/runs/frozen-bases/ and referenced from best.pt/last.pt.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import torch

from .lora import adaptation_state, frozen_base_key, frozen_base_path, frozen_state, restore_state

CHECKPOINT_FORMAT = 'pixel-depth-comparison-v1'
REPOSITORY = Path(__file__).resolve().parents[2]
PROVENANCE = Path(__file__).resolve().parents[1] / 'third_party/BACKBONE_PROVENANCE.json'


def atomic_save(payload, path):
    """torch.save through a temporary file, so a crash never leaves a half-written checkpoint."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


@functools.lru_cache(maxsize=1)
def code_version():
    """Git commit of the running code; a dirty tree also records what differs."""
    def git(*command):
        return subprocess.run(['git', *command], cwd=REPOSITORY, capture_output=True, timeout=120, check=True).stdout
    try:
        commit = git('rev-parse', 'HEAD').decode().strip()
        code = ('train.py', 'test.py', 'pixel_depth', 'scripts', 'configs', 'tests', 'deucalion', 'pyproject.toml')
        modified = git('diff', 'HEAD', '--', *code)
        untracked = sorted(git('ls-files', '--others', '--exclude-standard', '--', *code).decode().splitlines())
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'note': 'not a git checkout or git unavailable'}
    return {'commit': commit, 'dirty': bool(modified or untracked),
            'diff_sha256': hashlib.sha256(modified).hexdigest() if modified else None,
            'untracked_files': untracked}


def check_run_directory(output, signature, resume):
    """Create the run folder or validate an existing one.

    Returns the previous run.json (or None for a new run). Refuses to mix runs
    with different configurations and to overwrite a run without --resume.
    """
    output.mkdir(parents=True, exist_ok=True)
    if (output/'run.json').exists():
        previous = json.loads((output/'run.json').read_text())
        if previous['signature'] != signature:
            raise ValueError(f'Configuration differs from existing run {output}; use a new --work-dir')
        if not resume:
            raise FileExistsError(f'Existing run {output}; use --resume or a new --work-dir')
        return previous
    if any(output.iterdir()):
        raise ValueError(f'Unexpected files in {output}; use a new --work-dir')
    return None


def write_run_metadata(output, signature, model, config, device, transfer, adapter, adaptation, source):
    """Write run.json: what is trained, with which code and which pretrained weights."""
    metadata = {'signature': signature, 'model_config': config,
                'parameters': sum(p.numel() for p in model.parameters()),
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'torch': str(torch.__version__), 'device': str(device),
                'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                'code_version': code_version(),
                'head': 'shared DPT design; identical initial weights for matched sizes and seed',
                'source_provenance': json.loads(PROVENANCE.read_text()),
                'pretrained_transfer': transfer, 'adaptation': adapter,
                'lora': adapter if adaptation == 'lora' else None,
                'pretrained_path': source.get('path') if source else None,
                'baseline_note': 'Official DINO backbones; legacy DA3 is a separate monocular ablation; PixelUMM UND transfer is a depth adaptation' }
    (output/'run.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


def check_checkpoint_space(output, resources, frozen, base_path):
    needed = resources['checkpoint_peak_bytes_estimated']
    if frozen and not base_path.exists():
        needed += resources['frozen_base_bytes']
    if shutil.disk_usage(output).free < needed + 512*1024**2:
        raise OSError(f'Need approximately {needed/1024**3:.1f} GiB for checkpoints in {output}')


def store_frozen_base(model, root, signature, output):
    """Save the frozen backbone once (shared by all seeds); return the reference kept in checkpoints."""
    base_path = frozen_base_path(root, signature)
    key, fields = frozen_base_key(signature)
    if not base_path.exists():
        base_path.parent.mkdir(parents=True, exist_ok=True)
        print(f'Writing shared frozen backbone once: {base_path}', flush=True)
        atomic_save({'format': 'pixel-depth-frozen-base-v2', 'key': key, 'fields': fields,
                     'model': frozen_state(model)}, base_path)
    return {'frozen_base': Path(os.path.relpath(base_path, output)).as_posix(), 'frozen_base_key': key}


def trainable_state(model, frozen):
    """What a checkpoint stores: everything, or only what trains when the backbone is frozen."""
    return adaptation_state(model) if frozen else model.state_dict()


def save_best(path, model, frozen, signature, extra, epoch):
    atomic_save({'format': CHECKPOINT_FORMAT, 'signature': signature,
                 'model': trainable_state(model, frozen), **extra, 'epoch': epoch}, path)


def save_last(path, model, frozen, signature, extra, optimizer, scheduler, scaler, device, progress):
    """Everything needed to continue exactly where training stopped (progress: epoch, best_score, ...)."""
    atomic_save({'format': CHECKPOINT_FORMAT, 'signature': signature,
                 'model': trainable_state(model, frozen), **extra, 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                 'epoch': progress['epoch'], 'best_score': progress['best_score'], 'steps': progress['steps'],
                 'training_seconds': progress['training_seconds'],
                 'peak_cuda_allocated_bytes': progress['peak_cuda_allocated_bytes'],
                 'rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}, path)


def restore_training(last, signature, model, optimizer, scheduler, scaler, device, output):
    """Load last.pt into model/optimizer/scheduler/RNG. Returns the saved progress."""
    saved = torch.load(last, map_location='cpu', weights_only=True)
    if saved['signature'] != signature:
        raise ValueError('Checkpoint signature mismatch')
    restore_state(model, saved, last)
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    scaler.load_state_dict(saved['scaler'])
    torch.set_rng_state(saved['rng'])
    if device.type == 'cuda' and saved['cuda_rng']:
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
    # A crash after logging but before checkpoint publication can leave a stale line.
    history = output/'metrics.jsonl'
    if history.exists():
        rows = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
        history.write_text(''.join(json.dumps(row)+'\n' for row in rows if row['epoch'] <= saved['epoch']))
    return {'epoch': saved['epoch'], 'best_score': saved['best_score'], 'steps': saved['steps'],
            'training_seconds': saved['training_seconds'],
            'peak_cuda_allocated_bytes': saved.get('peak_cuda_allocated_bytes', 0)}


def append_metrics(output, record):
    with (output/'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps(record)+'\n')
