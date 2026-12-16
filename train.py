#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Treino da comparação de backbones para profundidade monocular no NYUv2.

PERGUNTA: o backbone UND do PixelUMM produz features melhores para profundidade
do que DINOv2 e DINOv3?

COMO: todos os modelos recebem o MESMO decoder DPT (novo, treinado do zero), os
mesmos dados, a mesma loss e o mesmo orçamento de treino. Só muda o backbone e
como ele é inicializado:

    scratch   backbone com pesos aleatórios; tudo treina
    finetune  backbone pré-treinado; DINO ajusta todos os pesos,
              PixelUMM 8B treina só adaptadores LoRA (o resto fica congelado)
    probe     backbone pré-treinado CONGELADO; só o decoder treina
              (mede diretamente a qualidade das features)

Para cada seed × inicialização × modelo, train_one() faz:

    1. decide o que treina e com qual learning rate      (settings.run_setup)
    2. cria a pasta da rodada, ou retoma uma interrompida (run_files)
    3. monta o modelo, carrega os pesos pré-treinados e aplica LoRA/congelamento
    4. treina época a época: loss de profundidade, AdamW, warmup + cosseno
    5. avalia na VALIDAÇÃO a cada época e guarda o melhor modelo (best.pt)
    6. avalia o best.pt no TESTE                          (test.py)

No fim, main() junta tudo em comparison.md/csv/json e numa galeria de imagens.

Uso típico (scripts/comparison/treinar_local.sh chama este arquivo com as opções
do protocolo v2):

    python train.py --work-dir runs/meu-experimento --dry-run   # só mostra o plano
    python train.py --work-dir runs/meu-experimento --device cuda --pretrained-manifest \\
        configs/pretrained_weights/local.json --initializations scratch finetune probe ...
"""
import gc
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from pixel_depth.comparison.backbones import build_comparison_model, run_name
from pixel_depth.comparison.gallery import export_visual_comparison
from pixel_depth.comparison.lora import configure_lora, freeze_backbone, frozen_base_path, restore_state
from pixel_depth.comparison.pretrained import apply_pretrained, source_metadata
from pixel_depth.comparison.report import summarize
from pixel_depth.comparison.resources import make_optimizer, model_resources
from pixel_depth.comparison import run_files
from pixel_depth.comparison.settings import (ADAPTATION_NAMES, RECIPE_DEFAULTS, amp_dtype, build_plan,
                                             check_disk_space, check_gpu_memory, parse_args, recipe,
                                             run_setup, run_signature)
from pixel_depth.data.nyu import LABELED_BYTES, LABELED_URL, SPLITS_URL, NYUDataset, download, prepare_split
from pixel_depth.data.nyu_sync import NYUSyncDataset, prepare_sync
from pixel_depth.losses import depth_loss, adaptive_berhu_loss, adaptive_berhu_loss_RMSE
from pixel_depth.preview import preview_epochs, save_preview
from test import evaluate, synchronize, test_run


# ---------------------------------------------------------------------------
# Peças do treino
# ---------------------------------------------------------------------------

def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def training_batches(dataset, args, epoch, seed):
    """Imagens de treino embaralhadas; a ordem depende só de (seed, época), para a retomada ser exata."""
    generator = torch.Generator().manual_seed(seed + epoch)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
                      num_workers=args.workers, pin_memory=args.device.startswith('cuda'),
                      persistent_workers=False)


def parameter_groups(model, lr):
    """Separa os parâmetros treináveis em grupos com learning rates diferentes:
    'head' (decoder DPT novo), 'bins' (cabeça métrica do ZoeDepth), 'backbone',
    'lora' (adaptadores) e 'dpt' (DPT pré-treinado do dav2, quando lr tem 'dpt')."""
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if '.lora_A' in name or '.lora_B' in name:
            kind = 'lora'
        elif name.startswith('head.bins.'):
            kind = 'bins'
        elif name.startswith('backbone.'):
            kind = 'backbone'
        elif 'dpt' in lr:
            kind = 'dpt'
        else:
            kind = 'head'
        groups.setdefault(kind, []).append(parameter)
    if set(groups) - set(lr):
        raise ValueError(f'No learning rate for parameter groups {sorted(set(groups) - set(lr))}')
    return [{'params': parameters, 'lr': lr[kind], 'name': kind} for kind, parameters in groups.items()]


def warmup_cosine(warmup, total):
    """Fator do learning rate por passo do otimizador: sobe linearmente no warmup,
    depois desce em cosseno até zero."""
    def factor(step):
        if step < warmup:
            return (step+1)/(warmup+1)
        return .5*(1+math.cos(math.pi*min((step-warmup)/max(1, total-warmup), 1.)))
    return factor


def make_scheduler(optimizer, options, warmup, total_steps, optimizer_name):
    """cosine: warmup + cosseno (protocolo v2). onecycle: o OneCycle do ZoeDepth
    (começa no lr máximo, fica nele 70% do treino e cai até lr/1e4; momentum 0,85–0,95)."""
    if options['lr_schedule'] == 'onecycle':
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=[group['lr'] for group in optimizer.param_groups], total_steps=total_steps+1,
            pct_start=.7, div_factor=1., final_div_factor=1e4, three_phase=False,
            cycle_momentum=optimizer_name == 'adamw', base_momentum=.85, max_momentum=.95)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(warmup, total_steps))


def compute_loss(options, prediction, target, valid):
    """A loss escolhida em --loss (padrão: SILog do protocolo v2).

    Com --train-target full o alvo é o depth 480x640: a predição é ampliada antes
    (bilinear, align_corners=True), como no trainer do ZoeDepth."""
    if prediction['depth'].shape != target.shape:
        prediction = {**prediction, 'depth': torch.nn.functional.interpolate(
            prediction['depth'], target.shape[-2:], mode='bilinear', align_corners=True)}
    if options['loss'] == 'berhu':
        return adaptive_berhu_loss(prediction, target, valid)
    if options['loss'] == 'berhu_rmse':
        return adaptive_berhu_loss_RMSE(prediction, target, valid)
    return depth_loss(prediction, target, valid, scale_invariant_weight=options['silog_lambda'],
                      sqrt=options['silog_sqrt'], per_image=not options['silog_batch'])


def validation_points(batches, accumulate, every):
    """Índices de batch (1-based) que encerram um passo do otimizador e em que a
    validação roda antes do fim da época, a cada `every` época (ex.: 0,25)."""
    count = len(batches)
    ends = [i for i in range(1, count+1) if i % accumulate == 0 or i == count]
    points = set()
    for k in range(1, math.ceil(1/every)):
        wanted = k*every*count
        points.add(min(ends, key=lambda i: abs(i-wanted)))
    return points - {count}


def train_one_epoch(model, batches, optimizer, scheduler, scaler, device, amp, accumulate, architecture, epoch, steps,
                    options=RECIPE_DEFAULTS, validate=None):
    """Uma passada pelos dados de treino. Retorna (loss média, passos do otimizador, segundos).

    `validate(fração_da_época)` roda nos pontos de --validate-every antes do fim da época."""
    points = validation_points(batches, accumulate, options['validate_every']) if validate else set()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total, seen = 0., 0
    synchronize(device)
    began = time.perf_counter()
    for index, batch in enumerate(batches):
        image = batch['image'].to(device, non_blocking=True)
        target = batch['depth'].to(device, non_blocking=True)
        valid = batch['valid'].to(device, non_blocking=True)

        # Predição e loss (--loss; padrão SILog em log-profundidade), só nos pixels válidos.
        with torch.autocast(device.type, enabled=amp is not None, dtype=amp):
            prediction = model(image)
            loss = compute_loss(options, prediction, target, valid)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss in {architecture}; try --amp off or a smaller --lr')

        # Acumulação de gradiente: `accumulate` batches formam um passo do otimizador.
        # A última janela pode ser menor; a loss é dividida pelo tamanho real dela.
        window_start = (index//accumulate)*accumulate
        window_size = min(accumulate, len(batches)-window_start)
        scaler.scale(loss/window_size).backward()
        total += loss.item()*len(image)
        seen += len(image)

        if (index+1) % accumulate == 0 or index+1 == len(batches):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), options['clip_grad'], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            steps += 1
            if index+1 in points:
                validate(epoch+(index+1)/len(batches), steps, total/seen)
                model.train()
        if (index+1) % 25 == 0:
            print(f'{architecture} epoch {epoch+1} batch {index+1}/{len(batches)} loss={total/seen:.5f}', flush=True)
    synchronize(device)
    return total/seen, steps, time.perf_counter()-began


# ---------------------------------------------------------------------------
# Uma rodada: um modelo, uma inicialização, uma seed
# ---------------------------------------------------------------------------

def train_one(args, architecture, seed, split, labeled, root, initialization='scratch', source=None):
    """Treina uma rodada, avalia no teste e retorna o conteúdo do test.json."""
    if initialization != 'scratch' and source is None:
        raise ValueError(f'Missing pretrained source for {architecture}; refusing scratch fallback')
    device = torch.device(args.device)
    amp = amp_dtype(args.amp, device)
    optimizer_name = getattr(args, 'optimizer', 'adamw')

    # 1. O que treina e com qual learning rate.
    setup = run_setup(args, architecture, initialization)
    adaptation = setup['adaptation']          # 'full', 'lora' ou 'frozen'
    frozen = adaptation != 'full'             # backbone (total ou parcialmente) congelado
    base_dtype = torch.bfloat16 if setup['base_dtype'] else None

    # 2. Pasta da rodada: nova, retomada ou já terminada.
    root = Path(root)
    output = root/run_name(architecture, initialization, seed)
    signature = run_signature(args, architecture, seed, split, initialization, source)
    previous = run_files.check_run_directory(output, signature, args.resume)
    last, best = output/'last.pt', output/'best.pt'
    if args.resume and (output/'test.json').exists():
        # Já terminada: não lê nenhum peso (podem ser vários GB).
        print(f'Already evaluated: {output}', flush=True)
        return json.loads((output/'test.json').read_text())
    if args.resume and not last.exists() and best.exists():
        raise ValueError('Missing last.pt; cannot resume optimizer from best.pt')
    resuming = bool(args.resume and last.exists())
    base_path = frozen_base_path(root, signature) if frozen else None
    if resuming and frozen and not base_path.exists():
        raise FileNotFoundError(f'Frozen backbone companion is missing: {base_path}')

    # 3. Modelo: backbone + decoder DPT novo; pesos pré-treinados; LoRA ou congelamento.
    options = recipe(args)   # decoder, loss, aumento de dados, schedule, avaliação (--decoder, --loss, ...)
    seed_all(seed)
    model, config = build_comparison_model(architecture, args.size, args.gradient_checkpointing,
                                           pixel_preset=setup['pixel_preset'], backbone_dtype=base_dtype,
                                           decoder=options['decoder'])
    if initialization == 'scratch':
        transfer = None
    elif resuming:
        transfer = previous.get('pretrained_transfer')   # os pesos virão do last.pt
    else:
        transfer = apply_pretrained(model, architecture, source)
    adapter = None
    if adaptation == 'lora':
        adapter = configure_lora(model, args.lora_rank, args.lora_alpha)
    elif adaptation == 'frozen':
        adapter = freeze_backbone(model, base_dtype)
    model.to(device)
    metadata = run_files.write_run_metadata(output, signature, model, config, device,
                                            transfer, adapter, adaptation, source)
    resources = model_resources(architecture, args.size, setup['pixel_preset'], optimizer_name,
                                getattr(args, 'lora_rank', 0), getattr(args, 'lora_alpha', 16.), adaptation)
    run_files.check_checkpoint_space(output, resources, frozen, base_path)
    checkpoint_extra = run_files.store_frozen_base(model, root, signature, output) if frozen else {}

    # 4. Dados, otimizador e schedule do learning rate.
    if options['train_data'] == 'sync':
        # ~20k frames brutos (lista do ZoeDepth sem cenas de validação/teste); validação e teste não mudam.
        training = NYUSyncDataset(args.sync_dir, args.sync_data['samples'], (args.height, args.width),
                                  augment=options['augment'], full_target=options['train_target'] == 'full')
    else:
        training = NYUDataset(labeled, split['train'], (args.height, args.width), training=True,
                              augment=options['augment'], full_target=options['train_target'] == 'full')
    validation = NYUDataset(labeled, split['val'], (args.height, args.width))
    steps_per_epoch = math.ceil(math.ceil(len(training)/args.batch_size)/args.accumulate)
    total_steps = steps_per_epoch*args.epochs
    warmup = min(round(getattr(args, 'warmup_epochs', 0.)*steps_per_epoch), total_steps-1)
    optimizer = make_optimizer(parameter_groups(model, setup['lr']), optimizer_name, args.lr, args.weight_decay)
    scheduler = make_scheduler(optimizer, options, warmup, total_steps, optimizer_name)
    scaler = torch.amp.GradScaler('cuda', enabled=amp == torch.float16)

    progress = {'epoch': 0, 'best_score': math.inf, 'steps': 0, 'training_seconds': 0.,
                'peak_cuda_allocated_bytes': 0}
    if resuming:
        progress = run_files.restore_training(last, signature, model, optimizer, scheduler, scaler, device, output)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    print(f'Training {architecture} ({initialization}, {ADAPTATION_NAMES[adaptation]}), seed={seed}, '
          f'parameters={metadata["parameters"]:,}, lr={setup["lr"]}, epoch={progress["epoch"]+1}/{args.epochs}',
          flush=True)

    # Preview a cada 5% das épocas: exemplos fixos da validação em runs/<rodada>/previews/.
    preview_count = getattr(args, 'preview_samples', 0)
    preview_at = preview_epochs(args.epochs) if preview_count else set()
    preview_samples = [validation[i] for i in range(min(preview_count, len(validation)))]

    def validate(at_epoch):
        """Validação; o modelo de menor AbsRel bruto na validação (nunca no teste) vira o best.pt."""
        metrics = evaluate(model, validation, device, amp, args.workers, options['evaluation'])
        if metrics['raw_abs_rel'] < progress['best_score']:
            progress['best_score'] = metrics['raw_abs_rel']
            run_files.save_best(best, model, frozen, signature, checkpoint_extra, at_epoch)
        return metrics

    def validate_mid_epoch(at_epoch, steps, loss):
        # --validate-every < 1: validações dentro da época (só escolhem o best.pt; a
        # retomada continua por época e descarta estas linhas de uma época incompleta).
        metrics = validate(round(at_epoch, 4))
        record = {'epoch': round(at_epoch, 4), 'loss': loss, 'validation': metrics, 'optimizer_steps': steps}
        run_files.append_metrics(output, record)
        print(json.dumps({'model': architecture, **record}), flush=True)

    # 4 e 5. Loop de épocas: treino, validação, checkpoints.
    for epoch in range(progress['epoch'], args.epochs):
        batches = training_batches(training, args, epoch, seed)
        loss, progress['steps'], seconds = train_one_epoch(
            model, batches, optimizer, scheduler, scaler, device, amp, args.accumulate,
            architecture, epoch, progress['steps'], options, validate_mid_epoch)
        progress['training_seconds'] += seconds

        metrics = validate(epoch+1)
        if device.type == 'cuda':
            progress['peak_cuda_allocated_bytes'] = max(progress['peak_cuda_allocated_bytes'],
                                                        torch.cuda.max_memory_allocated(device))
        record = {'epoch': epoch+1, 'loss': loss, 'validation': metrics,
                  'training_seconds': seconds, 'optimizer_steps': progress['steps'],
                  'next_lr': {group['name']: lr for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr())}}
        progress['epoch'] = epoch+1
        run_files.save_last(last, model, frozen, signature, checkpoint_extra,
                            optimizer, scheduler, scaler, device, progress)
        run_files.append_metrics(output, record)
        print(json.dumps({'model': architecture, **record}), flush=True)
        if epoch+1 in preview_at:
            path = output/'previews'/f'epoch_{epoch+1:04d}.png'
            score = save_preview(model, preview_samples, path, device=device, amp=amp,
                                 title=f'{architecture} ({initialization}) seed={seed} epoch {epoch+1}/{args.epochs} '
                                       f'loss={loss:.4f} val AbsRel={metrics["raw_abs_rel"]:.4f}')
            print(f'Preview: {path} (AbsRel nas {len(preview_samples)} amostras={score:.4f})', flush=True)

    # 6. Teste com os pesos do best.pt.
    if not best.exists():
        raise ValueError('No best checkpoint produced')
    restore_state(model, torch.load(best, map_location='cpu', weights_only=True), best)
    result = test_run(output, labeled, split, device, args.workers, model=model)
    del model, optimizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# O experimento inteiro
# ---------------------------------------------------------------------------

def main(argv=None):
    # Opções (padrões em pixel_depth/comparison/settings.py) e plano: modelos,
    # memória estimada e avisos. --dry-run para aqui, sem criar nada no disco.
    parser, args = parse_args(argv, description=__doc__)
    plan, declared = build_plan(parser, args)
    if args.dry_run:
        return
    check_gpu_memory(parser, args, plan)
    training_run = not args.visuals_only and not args.prepare_only

    # Pesos pré-treinados: confere o SHA-256 de cada arquivo (fica em cache).
    sources = {}
    if training_run and any(m != 'scratch' for m in args.initializations):
        sources = {a: source_metadata(declared[a]) for a in args.models}
        plan['pretrained_sources'] = sources

    # Pasta do experimento e dados NYUv2 (baixados uma vez) + divisão treino/validação/teste.
    root = Path(args.work_dir).expanduser().resolve()
    if args.offline:
        args.labeled_mat = args.labeled_mat or str(root/'downloads/nyu_depth_v2_labeled.mat')
        args.splits_mat = args.splits_mat or str(root/'downloads/splits.mat')
        for local_path in (args.labeled_mat, args.splits_mat):
            if not Path(local_path).expanduser().is_file():
                parser.error(f'Offline dataset file missing: {local_path}; stage it before entering the offline environment')
    root.mkdir(parents=True, exist_ok=True)
    check_disk_space(args, plan, root, LABELED_BYTES)
    (root/('visual_plan.json' if args.visuals_only else 'plan.json')).write_text(
        json.dumps(plan, indent=2)+'\n')
    labeled = Path(args.labeled_mat).expanduser().resolve() if args.labeled_mat else download(
        LABELED_URL, root/'downloads/nyu_depth_v2_labeled.mat', LABELED_BYTES)
    splits = Path(args.splits_mat).expanduser().resolve() if args.splits_mat else download(
        SPLITS_URL, root/'downloads/splits.mat')
    split = prepare_split(labeled, splits, root/'split.json', args.split_seed, args.val_fraction)
    print({name: len(split[name]) for name in ('train', 'val', 'test')}, flush=True)
    if args.train_data == 'sync' and training_run:
        args.sync_data = prepare_sync(args.sync_dir, labeled, split, root/'sync_train.json')
        args.sync_info = args.sync_data['info']
        print({'sync_train_frames': args.sync_info['frames'], 'excluded': args.sync_info['excluded_frames']}, flush=True)
    if args.prepare_only:
        return

    runs = root/'runs'
    if training_run:
        # Todas as rodadas, uma de cada vez (cada uma termina com seu test.json).
        results = []
        for seed in args.seeds:
            for initialization in args.initializations:
                for architecture in args.models:
                    source = sources.get(architecture) if initialization != 'scratch' else None
                    results.append(train_one(args, architecture, seed, split, labeled, runs, initialization, source))
        summarize(results, root)   # comparison.md / .csv / .json

    # Galeria: exemplos fixos do teste com a predição de cada modelo.
    if args.visual_samples:
        export_visual_comparison(labeled, split, runs, root/'visuals', args.seeds,
                                 args.visual_samples, args.device, args.split_seed,
                                 architectures=args.models, initializations=args.initializations)
        if training_run:
            print(f"Gallery: {root/'visuals/index.html'}", flush=True)


if __name__ == '__main__':
    main()
