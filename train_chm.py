#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Treino de altura de vegetação (Depth2CHM) no 7_dataset: SuperDove 2024 a 3 m -> CHM LiDAR DGT.

PERGUNTA: os backbones da comparação NYU (Depth Anything V2, DINOv2/v3, PixelUMM UND)
estimam a altura da vegetação a partir de uma imagem SuperDove?

DADOS (7_dataset/v1, ver 7_dataset/LEIA_ME.md): 182 mosaicos LiDAR de 1 km², divididos
por blocos de 3 x 3 km em treino (128), validação (27) e teste (27). A divisão vem
de divisao.csv e não é refeita. A perda e as métricas usam só os píxeis com
mascara = 1, na grelha de 3 m do alvo.

Para cada seed, train_one() faz:

    1. decide o que treina e com qual lr (o mesmo run_setup da comparação NYU)
    2. cria a pasta da rodada ou retoma uma interrompida
    3. monta o modelo (pixel_depth/chm/model.py): backbone + DPT, pesos pré-treinados,
       LoRA/congelamento, adaptador de bandas, ampliação x upscale e saída em metros
    4. treina com recortes aleatórios (--crop px, --crops-per-sample por mosaico e
       época, rotações/espelhos), perda L1 em metros, AdamW, warmup + cosseno
    5. no fim de cada época avalia os 27 mosaicos de VALIDAÇÃO inteiros; o menor
       MAE vira o best.pt
    6. avalia o best.pt no TESTE: test.json (MAE, RMSE, viés, R², por classe de
       altura e IC 95% por blocos), teste_mosaicos.csv e figuras/

No fim, resumo.md/csv juntam os test.json de todas as rodadas da --work-dir.

Uso (os padrões já são os do protocolo; resultados em runs/chm-7dataset/):

    python train_chm.py                          # DAv2, RGB, 30 épocas
    python train_chm.py --bands rgbn             # + NIR
    python train_chm.py --backbone pixelumm      # PixelUMM 8B + LoRA (batch e bf16 ajustados sozinhos)
    python train_chm.py --dry-run                # só mostra o plano
    python train_chm.py --help                   # todas as opções

Se o treino parar, o mesmo comando continua da última época gravada.
"""
import argparse
import csv
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pixel_depth.chm import figures
from pixel_depth.chm.data import BAND_SETS, CHMDataset, band_normalization, dataset_info, load_split
from pixel_depth.chm.geotiff import write_float_geotiff
from pixel_depth.chm.metrics import mosaic_rows, report, sample_sums
from pixel_depth.chm.model import CHMNet, parameter_groups, reset_output
from pixel_depth.comparison import run_files
from pixel_depth.comparison.backbones import build_comparison_model, run_name
from pixel_depth.comparison.lora import configure_lora, freeze_backbone, frozen_base_path, restore_state
from pixel_depth.comparison.pretrained import apply_pretrained, read_manifest, source_metadata
from pixel_depth.comparison.resources import make_optimizer, model_resources
from pixel_depth.comparison.settings import ADAPTATION_NAMES, amp_dtype, run_setup
from train import seed_all, warmup_cosine

PROJECT = Path(__file__).resolve().parent
PROTOCOL = 'depth2chm-7dataset-v1'
BACKBONES = {'dav2': 'dav2', 'dinov2': 'dinov2', 'dinov3': 'dinov3', 'pixelumm': 'pixel_depth'}
LOSSES = ('l1', 'huber', 'mse')


# ---------------------------------------------------------------------------
# Opções
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work-dir', default=str(PROJECT/'runs/chm-7dataset'),
                        help='Pasta do experimento (rodadas, resumo); várias rodadas podem partilhá-la')
    parser.add_argument('--data', default=str(PROJECT/'7_dataset/v1'), help='Pasta v1 do 7_dataset')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--backbone', choices=tuple(BACKBONES), default='dav2')
    parser.add_argument('--initialization', choices=('finetune', 'probe', 'scratch'), default='finetune',
                        help='finetune: pesos pré-treinados ajustados (PixelUMM 8B com LoRA); '
                             'probe: backbone congelado; scratch: pesos aleatórios')
    parser.add_argument('--pretrained-manifest', default=str(PROJECT/'configs/pretrained_weights/local.json'))
    parser.add_argument('--size', choices=('small', 'large', 'tiny'), default='small')
    parser.add_argument('--lora-rank', type=int, help='LoRA do PixelUMM em finetune (padrão 8; 0 = ajuste total)')
    parser.add_argument('--lora-alpha', type=float, default=16.)
    parser.add_argument('--lora-lr', type=float, default=1e-4)
    parser.add_argument('--bands', choices=tuple(BAND_SETS), default='rgb',
                        help='rgb; rgbn (+ NIR); todas (8 bandas). Com mais de 3, um adaptador 1x1 aprende a combinação')
    parser.add_argument('--upscale', type=float, default=2.,
                        help='Ampliação da imagem antes do backbone (a perda fica na grelha de 3 m)')
    parser.add_argument('--crop', type=int, default=224, help='Lado do recorte de treino, em píxeis de 3 m')
    parser.add_argument('--crops-per-sample', type=int, default=8, help='Recortes por mosaico em cada época')
    parser.add_argument('--no-augment', action='store_true', help='Sem rotações de 90° e espelhos')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, help='Padrão: 8; PixelUMM 1')
    parser.add_argument('--accumulate', type=int, help='Batches por passo do otimizador. Padrão: 1; PixelUMM 8')
    parser.add_argument('--lr', type=float, default=1e-4, help='Módulos novos: DPT, adaptador, saída')
    parser.add_argument('--finetune-lr', type=float, default=1e-5, help='Backbone pré-treinado (e DPT do dav2)')
    parser.add_argument('--warmup-epochs', type=float, default=1.)
    parser.add_argument('--weight-decay', type=float, default=.01)
    parser.add_argument('--loss', choices=LOSSES, default='l1', help='l1 (MAE), huber ou mse, em metros')
    parser.add_argument('--huber-delta', type=float, default=1., help='Só com --loss huber (m)')
    parser.add_argument('--clip-grad', type=float, default=1.)
    parser.add_argument('--amp', choices=('off', 'bf16', 'fp16'), help='Padrão: off; PixelUMM bf16')
    parser.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction,
                        help='Padrão: desligado; ligado no PixelUMM')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--figures', type=int, default=6, help='Mosaicos de teste com painel PNG; 0 desliga')
    parser.add_argument('--export-predictions', action=argparse.BooleanOptionalAction, default=True,
                        help='Grava a altura prevista de validação e teste em GeoTIFF (predicoes/)')
    parser.add_argument('--resume', action=argparse.BooleanOptionalAction, default=True,
                        help='Continua uma rodada interrompida com a mesma configuração (padrão); '
                             '--no-resume recusa pastas que já existem')
    parser.add_argument('--dry-run', action='store_true', help='Só mostra o plano')
    args = parser.parse_args(argv)

    args.architecture = BACKBONES[args.backbone]
    pixel = args.architecture == 'pixel_depth'
    if args.lora_rank is None:
        args.lora_rank = 8 if pixel and args.initialization == 'finetune' else 0
    # Memória: o PixelUMM 8B só cabe na RTX 3090 com batch 1 (x 8 acumulado), bf16 e checkpointing;
    # os ViT-S treinam com batch 8 em FP32. O batch efetivo é 8 nos dois casos.
    defaults = {'batch_size': 1, 'accumulate': 8, 'amp': 'bf16', 'gradient_checkpointing': True} if pixel else \
               {'batch_size': 8, 'accumulate': 1, 'amp': 'off', 'gradient_checkpointing': False}
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    for name in ('epochs', 'batch_size', 'accumulate', 'crop', 'crops_per_sample'):
        if getattr(args, name) <= 0:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if min(args.lr, args.finetune_lr, args.lora_lr, args.clip_grad, args.upscale, args.huber_delta) <= 0:
        parser.error('Learning rates, --clip-grad, --upscale and --huber-delta must be positive')
    if args.lora_rank < 0 or (args.lora_rank and not (pixel and args.initialization == 'finetune')):
        parser.error('--lora-rank applies only to --backbone pixelumm --initialization finetune')
    if args.backbone == 'dav2' and args.initialization == 'scratch':
        parser.error('dav2 is defined by its pretrained weights; use --backbone dinov2 --initialization scratch')
    if len(set(args.seeds)) != len(args.seeds) or args.workers < 0 or args.figures < 0:
        parser.error('Seeds must be distinct; workers and figures nonnegative')
    if args.loss != 'huber' and args.huber_delta != 1.:
        parser.error('--huber-delta requires --loss huber')
    # Nomes que run_setup (comparação NYU) espera.
    args.head_lr = args.lr
    args.decoder = 'dpt'
    args.pixel_depth_preset = 'pixelumm_8b' if pixel else 'matched'
    args.scratch_pixel_preset = 'matched'
    args.augment = not args.no_augment
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available() and not args.dry_run:
        parser.error('CUDA is unavailable; use --device cpu')
    if not args.dry_run:
        amp_dtype(args.amp, device)
    return parser, args


def run_label(args, seed):
    """Pasta da rodada: a da comparação NYU (ex. dav2-finetune-seed42), mais as bandas se não forem RGB."""
    name = run_name(args.architecture, args.initialization, seed)
    return name if args.bands == 'rgb' else f'{name}-{args.bands}'


def run_signature(args, data, seed, source):
    """Tudo o que define uma rodada; --resume recusa continuar se mudar."""
    setup = run_setup(args, args.architecture, args.initialization)
    signature = {'protocol': PROTOCOL, 'architecture': args.architecture, 'size': args.size,
                 'initialization': args.initialization, 'seed': seed,
                 'data': {'version': data['version'], 'sha256': data['sha256'],
                          'mosaics': {name: len(m) for name, m in data['split'].items()}},
                 'bands': list(BAND_SETS[args.bands]), 'upscale': args.upscale, 'crop': args.crop,
                 'crops_per_sample': args.crops_per_sample, 'augment': args.augment,
                 'epochs': args.epochs, 'batch_size': args.batch_size, 'accumulate': args.accumulate,
                 'lr': setup['lr'], 'warmup_epochs': args.warmup_epochs,
                 'schedule': 'per-step linear warmup then cosine to zero', 'weight_decay': args.weight_decay,
                 'loss': args.loss, 'clip_grad': args.clip_grad, 'amp': args.amp, 'optimizer': 'adamw',
                 'adaptation': setup['adaptation'], 'gradient_checkpointing': args.gradient_checkpointing,
                 'output': 'softplus, last DPT conv reset to the mean train height',
                 'selection': 'lowest validation MAE (whole mosaics, valid pixels)'}
    if args.loss == 'huber':
        signature['huber_delta'] = args.huber_delta
    if setup['pixel_preset'] != 'matched':
        signature['pixel_preset'] = setup['pixel_preset']
    if setup['adaptation'] == 'lora':
        signature.update(lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    if setup['base_dtype']:
        signature['base_dtype'] = setup['base_dtype']
    if setup['adaptation'] != 'full':
        signature['checkpoint_storage'] = 'shared_frozen_base'
    if source is not None:
        signature['pretrained'] = {k: v for k, v in source.items() if k != 'path'}
    return signature


# ---------------------------------------------------------------------------
# Treino e avaliação
# ---------------------------------------------------------------------------

def masked_loss(prediction, height, valid, args):
    """Perda em metros, sobre todos os píxeis válidos do batch."""
    p, t = prediction[valid], height[valid]
    if not len(t):
        return prediction.sum()*0.
    if args.loss == 'huber':
        return F.huber_loss(p, t, delta=args.huber_delta)
    if args.loss == 'mse':
        return F.mse_loss(p, t)
    return F.l1_loss(p, t)


@torch.no_grad()
def evaluate(model, dataset, device, amp, keep=False):
    """Mosaicos inteiros, um a um. Devolve (somas por mosaico, predições se keep)."""
    model.eval()
    sums, predictions = {}, {}
    for index, sample in enumerate(dataset.samples):
        image = dataset[index]['image'][None].to(device)
        with torch.autocast(device.type, enabled=amp is not None, dtype=amp):
            prediction = model(image)
        prediction = prediction[0, 0].float().cpu().numpy()
        if not np.isfinite(prediction).all():
            raise FloatingPointError(f'Nonfinite prediction for {sample["mosaic"]}')
        valid = sample['valid']
        sums[sample['mosaic']] = sample_sums(prediction[valid], sample['height'][valid])
        if keep:
            predictions[sample['mosaic']] = prediction
    return sums, predictions


def short(result):
    """Linha de métricas para o metrics.jsonl e o terminal."""
    keys = ('mae', 'rmse', 'bias', 'r2')
    return {**{k: result.get(k) for k in keys},
            'mae_by_height': {name: values.get('mae') for name, values in result['by_height'].items()}}


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def train_one(args, data, splits, seed, root, source):
    device = torch.device(args.device)
    amp = amp_dtype(args.amp, device)
    setup = run_setup(args, args.architecture, args.initialization)
    adaptation = setup['adaptation']
    frozen = adaptation != 'full'
    base_dtype = torch.bfloat16 if setup['base_dtype'] else None

    # Pasta da rodada.
    output = Path(root)/run_label(args, seed)
    signature = run_signature(args, data, seed, source)
    previous = run_files.check_run_directory(output, signature, args.resume)
    last, best = output/'last.pt', output/'best.pt'
    if args.resume and (output/'test.json').exists():
        print(f'Already evaluated: {output}', flush=True)
        return json.loads((output/'test.json').read_text())
    if args.resume and not last.exists() and best.exists():
        raise ValueError('Missing last.pt; cannot resume optimizer from best.pt')
    resuming = bool(args.resume and last.exists())
    base_path = frozen_base_path(root, signature) if frozen else None
    if resuming and frozen and not base_path.exists():
        raise FileNotFoundError(f'Frozen backbone companion is missing: {base_path}')

    # Modelo.
    seed_all(seed)
    net, config = build_comparison_model(args.architecture, args.size, args.gradient_checkpointing,
                                         pixel_preset=setup['pixel_preset'], backbone_dtype=base_dtype)
    if args.initialization == 'scratch':
        transfer = None
    elif resuming:
        transfer = previous.get('pretrained_transfer')
    else:
        transfer = apply_pretrained(net, args.architecture, source)
    output_head = reset_output(net, data['info']['alvo']['media_treino'])
    adapter = None
    if adaptation == 'lora':
        adapter = configure_lora(net, args.lora_rank, args.lora_alpha)
    elif adaptation == 'frozen':
        adapter = freeze_backbone(net, base_dtype)
    model = CHMNet(net, len(BAND_SETS[args.bands]), args.upscale).to(device)
    metadata = run_files.write_run_metadata(output, signature, model, config, device,
                                            transfer, adapter, adaptation, source)
    metadata.update(output_head=output_head, band_adapter=model.adapter is not None)
    (output/'run.json').write_text(json.dumps(metadata, indent=2)+'\n')
    resources = model_resources(args.architecture, args.size, setup['pixel_preset'], 'adamw',
                                args.lora_rank, args.lora_alpha, adaptation)
    run_files.check_checkpoint_space(output, resources, frozen, base_path)
    checkpoint_extra = run_files.store_frozen_base(model, root, signature, output) if frozen else {}

    # Dados, otimizador, schedule.
    normalization = band_normalization(data, args.bands)
    training = CHMDataset(splits['treino'], normalization, crop=args.crop,
                          crops_per_sample=args.crops_per_sample, augment=args.augment)
    validation = CHMDataset(splits['validacao'], normalization)
    batches_per_epoch = math.ceil(len(training)/args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch/args.accumulate)
    total_steps = steps_per_epoch*args.epochs
    warmup = min(round(args.warmup_epochs*steps_per_epoch), total_steps-1)
    optimizer = make_optimizer(parameter_groups(model, setup['lr']), 'adamw', args.lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(warmup, total_steps))
    scaler = torch.amp.GradScaler('cuda', enabled=amp == torch.float16)

    progress = {'epoch': 0, 'best_score': math.inf, 'steps': 0, 'training_seconds': 0.,
                'peak_cuda_allocated_bytes': 0}
    if resuming:
        progress = run_files.restore_training(last, signature, model, optimizer, scheduler, scaler, device, output)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    print(f'Training {args.backbone} ({args.initialization}, {ADAPTATION_NAMES[adaptation]}), seed={seed}, '
          f'bands={args.bands}, parameters={metadata["parameters"]:,}, '
          f'trainable={metadata["trainable_parameters"]:,}, lr={setup["lr"]}, '
          f'{steps_per_epoch} steps/epoch, epoch={progress["epoch"]+1}/{args.epochs}', flush=True)

    for epoch in range(progress['epoch'], args.epochs):
        # A ordem e os recortes dependem só de (seed, época): a retomada é exata.
        loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(seed*1000+epoch),
                            num_workers=args.workers, pin_memory=device.type == 'cuda')
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, seen = 0., 0
        synchronize(device)
        began = time.perf_counter()
        for index, batch in enumerate(loader):
            image = batch['image'].to(device, non_blocking=True)
            height = batch['height'].to(device, non_blocking=True)
            valid = batch['valid'].to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp is not None, dtype=amp):
                prediction = model(image)
            loss = masked_loss(prediction, height, valid, args)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss; try --amp off or a smaller --lr')
            window_start = (index//args.accumulate)*args.accumulate
            window = min(args.accumulate, len(loader)-window_start)
            scaler.scale(loss/window).backward()
            total += loss.item()*len(image)
            seen += len(image)
            if (index+1) % args.accumulate == 0 or index+1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                progress['steps'] += 1
            if (index+1) % 25 == 0:
                print(f'{args.backbone} epoch {epoch+1} batch {index+1}/{len(loader)} loss={total/seen:.4f}', flush=True)
        synchronize(device)
        seconds = time.perf_counter()-began
        progress['training_seconds'] += seconds

        # Validação: mosaicos inteiros; o menor MAE vira o best.pt.
        sums, _ = evaluate(model, validation, device, amp)
        result = report(sums, data['blocks'], bootstrap=0)
        if result['mae'] < progress['best_score']:
            progress['best_score'] = float(result['mae'])
            run_files.save_best(best, model, frozen, signature, checkpoint_extra, epoch+1)
        if device.type == 'cuda':
            progress['peak_cuda_allocated_bytes'] = max(progress['peak_cuda_allocated_bytes'],
                                                        torch.cuda.max_memory_allocated(device))
        record = {'epoch': epoch+1, 'loss': total/seen, 'validation': short(result),
                  'training_seconds': seconds, 'optimizer_steps': progress['steps'],
                  'next_lr': {g['name']: lr for g, lr in zip(optimizer.param_groups, scheduler.get_last_lr())}}
        progress['epoch'] = epoch+1
        run_files.save_last(last, model, frozen, signature, checkpoint_extra,
                            optimizer, scheduler, scaler, device, progress)
        run_files.append_metrics(output, record)
        print(json.dumps({'model': args.backbone, **record}), flush=True)

    # Teste com o best.pt.
    if not best.exists():
        raise ValueError('No best checkpoint produced')
    saved = torch.load(best, map_location='cpu', weights_only=True)
    restore_state(model, saved, best)
    result = test_run(args, data, splits, model, output, saved['epoch'], progress, metadata, normalization, amp)
    del model, optimizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def test_run(args, data, splits, model, output, best_epoch, progress, metadata, normalization, amp):
    """Validação e teste com o best.pt; grava test.json, teste_mosaicos.csv, figuras e predições."""
    device = torch.device(args.device)
    validation = CHMDataset(splits['validacao'], normalization)
    test = CHMDataset(splits['teste'], normalization)
    val_sums, val_predictions = evaluate(model, validation, device, amp, keep=args.export_predictions)
    synchronize(device)
    began = time.perf_counter()
    test_sums, test_predictions = evaluate(model, test, device, amp, keep=True)
    synchronize(device)
    seconds = time.perf_counter()-began

    result = {'protocol': PROTOCOL, 'backbone': args.backbone, 'architecture': args.architecture,
              'initialization': args.initialization, 'seed': metadata['signature']['seed'],
              'bands': args.bands, 'adaptation': ADAPTATION_NAMES[metadata['signature']['adaptation']],
              'parameters': metadata['parameters'], 'trainable_parameters': metadata['trainable_parameters'],
              'epochs': args.epochs, 'best_epoch': best_epoch, 'optimizer_steps': progress['steps'],
              'training_seconds': progress['training_seconds'], 'test_seconds': seconds,
              'peak_cuda_allocated_bytes': progress['peak_cuda_allocated_bytes'],
              'validation': report(val_sums, data['blocks']), 'test': report(test_sums, data['blocks'])}
    (output/'test.json').write_text(json.dumps(result, indent=2)+'\n')
    rows = mosaic_rows(test_sums, data['blocks'])
    with (output/'teste_mosaicos.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    samples = {s['mosaic']: s for s in splits['teste']}
    if args.figures:
        folder = output/'figuras'
        folder.mkdir(exist_ok=True)
        reference = np.concatenate([samples[m]['height'][samples[m]['valid']] for m in sorted(test_predictions)])
        predicted = np.concatenate([test_predictions[m][samples[m]['valid']] for m in sorted(test_predictions)])
        t = result['test']
        figures.scatter(folder/'teste_dispersao.png', reference, predicted,
                        f'Teste ({t["mosaics"]} mosaicos): MAE {t["mae"]:.2f} m, RMSE {t["rmse"]:.2f} m, '
                        f'R² {t["r2"] if t["r2"] is None else round(t["r2"], 2)}')
        # Mosaicos fixos e variados: espaçados pela altura média LiDAR.
        ordered = sorted(samples, key=lambda m: np.mean(samples[m]['height'][samples[m]['valid']]))
        chosen = [ordered[round(i*(len(ordered)-1)/max(1, args.figures-1))] for i in range(min(args.figures, len(ordered)))]
        entrada = data['info']['entrada']
        from pixel_depth.chm.data import BANDS
        low = np.array([entrada['p2_treino'][BANDS.index(b)] for b in ('red', 'green', 'blue')], np.float32)
        high = np.array([entrada['p98_treino'][BANDS.index(b)] for b in ('red', 'green', 'blue')], np.float32)
        for mosaic in dict.fromkeys(chosen):
            sample = samples[mosaic]
            values = mosaic_rows({mosaic: test_sums[mosaic]}, data['blocks'])[0]
            figures.mosaic_panel(folder/f'teste_{mosaic}.png', figures.true_color(sample['image'], low, high),
                                 sample['height'], test_predictions[mosaic], sample['valid'],
                                 f'{mosaic}: MAE {values["mae"]:.2f} m, viés {values["bias"]:+.2f} m')
    if args.export_predictions:
        folder = output/'predicoes'
        folder.mkdir(exist_ok=True)
        by_name = {s['mosaic']: s for name in ('validacao', 'teste') for s in splits[name]}
        for mosaic, prediction in {**val_predictions, **test_predictions}.items():
            write_float_geotiff(folder/f'{mosaic}.tif', prediction, Path(by_name[mosaic]['folder'])/'altura.tif')
    t = result['test']
    interval = 'IC95 blocos MAE {:.3f}-{:.3f}'.format(*t['ci95_blocks']['mae']) if 'ci95_blocks' in t else 'sem IC: 1 bloco'
    print(f'Teste: MAE {t["mae"]:.3f} m, RMSE {t["rmse"]:.3f} m, viés {t["bias"]:+.3f} m, '
          f'R² {t["r2"] if t["r2"] is None else round(t["r2"], 3)} ({interval})', flush=True)
    return result


# ---------------------------------------------------------------------------
# Resumo e experimento
# ---------------------------------------------------------------------------

def summarize(root):
    """resumo.md / resumo.csv com todos os test.json da pasta do experimento."""
    results = [json.loads(p.read_text()) for p in sorted((root/'runs').glob('*/test.json'))]
    if not results:
        return
    names = list(results[0]['test']['by_height'])
    rows = []
    for r in results:
        t = r['test']
        rows.append({'rodada': f"{r['backbone']}/{r['initialization']}/{r['bands']}/seed{r['seed']}",
                     'mae': t['mae'], 'mae_ic95': '{:.2f}-{:.2f}'.format(*t['ci95_blocks']['mae']) if 'ci95_blocks' in t else '',
                     'rmse': t['rmse'], 'vies': t['bias'], 'r2': t['r2'],
                     **{f'mae_{n}': t['by_height'][n].get('mae') for n in names},
                     'val_mae': r['validation']['mae'], 'best_epoch': r['best_epoch'],
                     'horas_treino': r['training_seconds']/3600})
    with (root/'resumo.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fmt = lambda v: '' if v is None else (f'{v:.3f}' if isinstance(v, float) else str(v))
    lines = ['# Depth2CHM, 7_dataset: teste (27 mosaicos; métricas em m sobre os píxeis válidos)', '',
             '| ' + ' | '.join(rows[0]) + ' |', '|' + '---|'*len(rows[0])]
    lines += ['| ' + ' | '.join(fmt(v) for v in row.values()) + ' |' for row in rows]
    (root/'resumo.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    parser, args = parse_args(argv)
    data = dataset_info(args.data)
    setup = run_setup(args, args.architecture, args.initialization)
    resources = model_resources(args.architecture, args.size, setup['pixel_preset'], 'adamw',
                                args.lora_rank, args.lora_alpha, setup['adaptation'])
    batches = math.ceil(len(data['split']['treino'])*args.crops_per_sample/args.batch_size)
    plan = {'protocol': PROTOCOL, 'data': {'root': data['root'], 'version': data['version'], 'sha256': data['sha256'],
                                           'mosaics': {k: len(v) for k, v in data['split'].items()},
                                           'valid_pixels': {k: v['pixeis_validos'] for k, v in data['info']['divisao'].items()
                                                            if isinstance(v, dict) and 'pixeis_validos' in v}},
            'backbone': args.backbone, 'architecture': args.architecture, 'initialization': args.initialization,
            **setup, 'bands': list(BAND_SETS[args.bands]), 'upscale': args.upscale,
            'network_input': {'train': round(args.crop*args.upscale), 'eval': '~337 x upscale (whole mosaic)'},
            'crop': args.crop, 'crops_per_sample': args.crops_per_sample, 'augment': args.augment,
            'epochs': args.epochs, 'steps_per_epoch': math.ceil(batches/args.accumulate),
            'effective_batch': args.batch_size*args.accumulate, 'loss': args.loss, 'amp': args.amp,
            'lora': {'rank': args.lora_rank, 'alpha': args.lora_alpha} if setup['adaptation'] == 'lora' else None,
            'seeds': args.seeds, 'device': args.device,
            'resources': {k: resources[k] for k in ('parameters', 'trainable_parameters', 'training_bytes_lower_bound')}}
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return

    source = None
    if args.initialization != 'scratch':
        declared = read_manifest(args.pretrained_manifest, verify_hash=False)
        if args.architecture not in declared:
            parser.error(f'No {args.architecture} entry in {args.pretrained_manifest}')
        source = source_metadata(declared[args.architecture])
    device = torch.device(args.device)
    if device.type == 'cuda':
        free, _ = torch.cuda.mem_get_info(device)
        if resources['training_bytes_lower_bound'] >= free:
            parser.error(f'Weights + gradients + AdamW need {resources["training_bytes_lower_bound"]/1024**3:.1f} GiB '
                         f'but only {free/1024**3:.1f} GiB are free')

    root = Path(args.work_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    began = time.perf_counter()
    splits = {name: load_split(data, name, args.bands) for name in ('treino', 'validacao', 'teste')}
    print({name: len(s) for name, s in splits.items()}, f'mosaics read in {time.perf_counter()-began:.0f} s', flush=True)
    for seed in args.seeds:
        train_one(args, data, splits, seed, root/'runs', source)
    summarize(root)
    print(f"Resumo: {root/'resumo.md'}", flush=True)


if __name__ == '__main__':
    sys.exit(main())
