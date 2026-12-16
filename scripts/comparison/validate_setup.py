#!/usr/bin/env python3
"""Bounded deployment validation. Does not download weights or start a benchmark."""
import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from pixel_depth.comparison.backbones import build_comparison_model, load_comparison_checkpoint
from pixel_depth.comparison.run_files import atomic_save
from pixel_depth.losses import depth_loss
from pixel_depth.comparison.pretrained import apply_pretrained, source_metadata
from pixel_depth.comparison.resources import make_optimizer, model_resources

ROOT = Path(__file__).resolve().parents[2]


def smoke(architecture, mode, args, output):
    torch.manual_seed(42)
    model, cfg = build_comparison_model(architecture, args.size, True)
    origin = 'scratch'
    if mode == 'finetune':
        scope = 'encoder' if architecture != 'pixel_depth' else 'backbone'
        filenames = {'dinov2': 'dinov2_vits14_pretrain.pth', 'dinov3': 'dinov3_vits16.pth'}
        filename = filenames.get(architecture)
        candidates = [ROOT/'pretrained'/filename, ROOT.parent/'pretrained'/filename] if filename else []
        existing = next((path for path in candidates if path.is_file()), None)
        if args.size == 'small' and existing is not None:
            origin = 'official DINOv2 LVD-142M weights' if architecture == 'dinov2' else 'official DINOv3 LVD-1689M weights'
            path = existing
        else:
            path = output/f'{architecture}-synthetic-source.pt'
            target = model.backbone.encoder if scope == 'encoder' else model.backbone
            torch.save(target.state_dict(), path)
            origin = 'synthetic state_dict; schema/flow check only, NOT pretrained weights'
        spec = source_metadata(dict(path=str(path), scope=scope, source=origin, pretraining_data=origin))
        apply_pretrained(model, architecture, spec)
    device = torch.device(args.device)
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(args.amp)
    model.to(device)
    optimizer = make_optimizer(model.parameters(), args.optimizer, 1e-4, .01)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp == 'fp16')
    image = torch.randn(1, 3, args.height, args.width, device=device)
    target = torch.ones(1, 1, args.height, args.width, device=device)*2
    def update(net, opt):
        net.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=dtype is not None, dtype=dtype):
            pred = net(image)
            loss = depth_loss(pred, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'{architecture} {mode}: nonfinite loss')
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        return float(loss.detach())
    first = update(model, optimizer)
    model.eval()
    with torch.no_grad(), torch.autocast(device.type, enabled=dtype is not None, dtype=dtype):
        expected = model(image)['depth'].float().cpu()
    signature = dict(architecture=architecture, size=args.size, initialization=mode,
                     optimizer=args.optimizer, diagnostic=True)
    path = output/f'{architecture}-{mode}-smoke.pt'
    atomic_save(dict(format='pixel-depth-comparison-v1', signature=signature,
        model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict()), path)
    del model, optimizer
    gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()
    restored = load_comparison_checkpoint(path, args.device)
    with torch.no_grad(), torch.autocast(device.type, enabled=dtype is not None, dtype=dtype):
        actual = restored(image)['depth'].float().cpu()
    torch.testing.assert_close(expected, actual, rtol=1e-4, atol=1e-5)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    optimizer = make_optimizer(restored.parameters(), args.optimizer, 1e-4, .01)
    optimizer.load_state_dict(saved['optimizer'])
    scaler.load_state_dict(saved['scaler'])
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor): state[key] = value.to(device)
    del saved
    second = update(restored, optimizer)
    result = dict(architecture=architecture, initialization=mode, source=origin,
        config=cfg, loss_step1=first, loss_after_optimizer_restore=second,
        checkpoint_roundtrip=True, finite_gradients=True,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)
    del restored, optimizer, image, target
    gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--size', choices=('tiny', 'small'), default='small')
    parser.add_argument('--optimizer', choices=('adamw', 'adafactor'), default='adafactor')
    parser.add_argument('--amp', choices=('off', 'bf16', 'fp16'), default='off')
    parser.add_argument('--height', type=int, default=224)
    parser.add_argument('--width', type=int, default=294)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--run-tests', action='store_true')
    args = parser.parse_args(argv)
    if args.device == 'auto': args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.device == 'cuda' and not torch.cuda.is_available(): parser.error('CUDA unavailable in this environment')
    if args.device == 'cpu' and args.amp != 'off': parser.error('CPU validation requires --amp off')
    if args.amp == 'bf16' and not torch.cuda.is_bf16_supported(): parser.error('bf16 unsupported by this GPU')
    if min(args.height, args.width, args.threads) <= 0: parser.error('Dimensions/threads must be positive')
    torch.set_num_threads(args.threads)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output/'validation.json'
    if report_path.exists(): parser.error('Output already contains a validation report; choose a new directory')
    report = dict(status='running', python=platform.python_version(), device=args.device,
        torch=str(torch.__version__), torch_cuda=torch.version.cuda, optimizer=args.optimizer,
        amp=args.amp, image_size=[args.height, args.width], scientific_benchmark=False,
        gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None, results=[],
        limitations=['Full 8B model is accounted on meta, never allocated or trained by this diagnostic.',
                     'DINOv3/Pixel-Depth fine-tuning smoke uses synthetic source weights when official weights are absent.',
                     'CPU validation does not validate CUDA kernels or fit on the FCT GPU.'])
    for package in ('numpy','einops','addict','h5py','scipy','pillow','safetensors','huggingface-hub'):
        try: report.setdefault('dependencies', {})[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: report.setdefault('dependencies', {})[package] = 'MISSING'
    report['pixelumm_8b_resources'] = {name: model_resources('pixel_depth', pixel_preset='pixelumm_8b', optimizer=name)
                                      for name in ('adamw','adafactor')}
    started = time.perf_counter()
    try:
        missing = [name for name, version in report['dependencies'].items() if version == 'MISSING']
        if missing:
            raise RuntimeError(f'Missing dependencies: {missing}; install pip install -e \".[comparison,validation]\"')
        if args.run_tests:
            log = output/'pytest.log'
            with log.open('w') as stream:
                environment = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', ''))
                result = subprocess.run([sys.executable, '-m', 'pytest', '-q', str(ROOT/'tests')],
                    cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode: raise RuntimeError(f'Test suite failed; see {log}')
            report['test_suite'] = 'passed'
        for mode in ('scratch','finetune'):
            for arch in ('dinov2','pixel_depth','dinov3'):
                print(f'Validating {arch} {mode}, {args.size}, {args.device}', flush=True)
                report['results'].append(smoke(arch, mode, args, output))
                report_path.write_text(json.dumps(report, indent=2)+'\n')
        report['status'] = 'passed'
    except Exception as error:
        report['status'], report['error'] = 'failed', f'{type(error).__name__}: {error}'
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter()-started
        report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(f'Validation report: {report_path}', flush=True)


if __name__ == '__main__':
    main()
