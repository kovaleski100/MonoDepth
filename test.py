#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Avaliação no conjunto de TESTE do NYUv2 (comparação de backbones).

O que acontece, para cada modelo treinado:

  1. Carrega o best.pt da rodada: os pesos da época com menor AbsRel na VALIDAÇÃO.
     (O teste nunca escolhe checkpoint; ele só mede o modelo já escolhido.)
  2. Prediz a profundidade de cada imagem de teste (654 imagens).
  3. Volta a predição para a resolução original 480x640 e compara com a
     profundidade real, só nos pixels válidos do recorte NYU (y=45:471, x=41:601).
  4. Calcula as métricas de CADA imagem e tira a média entre imagens:
       raw_*             predição como saiu do modelo (recortada em 0.001-10 m)
       median_aligned_*  predição multiplicada por mediana(real)/mediana(predição),
                         que mede a forma da profundidade, ignorando a escala
     com AbsRel (erro relativo médio, menor é melhor), RMSE em metros (menor é
     melhor) e δ₁ (fração de pixels com erro < 25%, maior é melhor).
  5. Grava test.json na pasta da rodada.

O train.py chama test_run() automaticamente ao fim de cada treino. Este arquivo
também roda sozinho, para avaliar de novo um experimento já treinado:

    python test.py --work-dir runs/comparacao-local-v2 --device cuda

Rodadas que já têm test.json são apenas lidas (use --recompute para refazer).
No fim, gera de novo comparison.md/csv/json com todas as rodadas.
"""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pixel_depth.comparison.backbones import load_comparison_checkpoint, signature_adaptation
from pixel_depth.comparison.report import summarize
from pixel_depth.comparison.settings import ADAPTATION_NAMES, amp_dtype
from pixel_depth.data.nyu import NYUDataset
from pixel_depth.losses import image_depth_metrics


@torch.no_grad()
def evaluate(model, dataset, device, amp=None, workers=0, protocol='v2'):
    """Média, por imagem, das métricas de profundidade num conjunto (validação ou teste).

    protocol='zoedepth' segue o evaluate.py do ZoeDepth: média da predição com a da
    imagem espelhada (flip) e upsampling bilinear com align_corners=True.
    """
    flip = protocol == 'zoedepth'
    model.eval()
    # Uma imagem por vez, sempre na mesma ordem. O gerador fixo também evita
    # consumir o RNG global, para que a retomada de um treino seja exata.
    images = DataLoader(dataset, batch_size=1, shuffle=False, generator=torch.Generator().manual_seed(0),
                        num_workers=workers, pin_memory=device.type == 'cuda', persistent_workers=False)
    sums, count = {}, 0
    for batch in images:
        image = batch['image'].to(device)
        with torch.autocast(device.type, enabled=amp is not None, dtype=amp):
            prediction = model(image)['depth'].float()
            if flip:
                prediction = .5*(prediction + model(image.flip(-1))['depth'].float().flip(-1))
        target = batch['depth'].to(device)   # profundidade real, na resolução original
        valid = batch['valid'].to(device)    # pixels com medida válida dentro do recorte NYU
        # A predição sai na resolução de entrada (ex.: 224x294); volta para 480x640.
        prediction = F.interpolate(prediction, target.shape[-2:], mode='bilinear', align_corners=flip)
        for p, t, mask in zip(prediction, target, valid):
            p, t = p[mask], t[mask]
            if not len(p):
                continue
            if not torch.isfinite(p).all():
                raise FloatingPointError('Nonfinite evaluation prediction')
            for name, value in image_depth_metrics(p, t).items():   # raw_* e median_aligned_*
                sums[name] = sums.get(name, 0.) + value
            count += 1
    if not count:
        raise ValueError('Empty evaluation set')
    return {**{key: value/count for key, value in sums.items()}, 'images': count}


def test_run(run_dir, labeled, split, device, workers=0, model=None):
    """Avalia o best.pt de uma rodada no teste e grava test.json.

    ``model`` permite reaproveitar o modelo que o train.py já tem em memória
    (com os pesos do best.pt); sem ele, o best.pt é lido do disco.
    """
    run_dir = Path(run_dir)
    device = torch.device(device)
    run = json.loads((run_dir/'run.json').read_text())
    signature = run['signature']
    architecture, adaptation = signature['architecture'], signature_adaptation(signature)

    # Passo 1: o modelo escolhido pela validação.
    if model is None:
        model = load_comparison_checkpoint(run_dir/'best.pt', device)
    best_epoch = torch.load(run_dir/'best.pt', map_location='cpu', weights_only=True, mmap=True)['epoch']
    # Estatísticas do treino (tempo, passos, memória) ficam no last.pt.
    last = torch.load(run_dir/'last.pt', map_location='cpu', weights_only=True, mmap=True)

    # Passos 2 a 4: predição e métricas, com a mesma precisão numérica do treino.
    height, width = signature['image_size']
    test_images = NYUDataset(labeled, split['test'], (height, width))
    amp = amp_dtype(signature['amp'], device) if device.type == 'cuda' else None
    synchronize(device)
    began = time.perf_counter()
    metrics = evaluate(model, test_images, device, amp, workers, signature.get('evaluation', 'v2'))
    synchronize(device)

    # Passo 5: test.json = identificação da rodada + resumo do treino + métricas de teste.
    result = {'architecture': architecture, 'initialization': signature['initialization'],
              'seed': signature['seed'], 'parameters': run['parameters'],
              'trainable_parameters': run['trainable_parameters'],
              'adaptation': ADAPTATION_NAMES[adaptation],
              'pixel_preset': signature.get('pixel_preset', 'matched') if architecture == 'pixel_depth' else 'not_applicable',
              'lora_rank': signature.get('lora_rank', 0) if adaptation == 'lora' else 0,
              'epochs': signature['epochs'], 'best_epoch': best_epoch,
              'training_seconds': last['training_seconds'], 'test_seconds': time.perf_counter()-began,
              'peak_cuda_allocated_bytes': last.get('peak_cuda_allocated_bytes', 0),
              'optimizer_steps': last['steps'], **metrics}
    (run_dir/'test.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def synchronize(device):
    """Espera a GPU terminar, para os tempos medidos serem corretos."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work-dir', required=True, type=Path, help='Pasta do experimento (a mesma do train.py)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--labeled-mat', type=Path,
                        help='NYUv2 rotulado; padrão: <work-dir>/downloads/nyu_depth_v2_labeled.mat')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--recompute', action='store_true', help='Avaliar de novo rodadas que já têm test.json')
    args = parser.parse_args(argv)

    root = args.work_dir.expanduser().resolve()
    labeled = (args.labeled_mat or root/'downloads/nyu_depth_v2_labeled.mat').expanduser().resolve()
    split = json.loads((root/'split.json').read_text())   # a mesma divisão usada no treino
    runs = sorted(path.parent for path in (root/'runs').glob('*/best.pt'))
    if not runs:
        parser.error(f'Nenhum best.pt em {root/"runs"}')

    results = []
    for run_dir in runs:
        if (run_dir/'test.json').exists() and not args.recompute:
            print(f'{run_dir.name}: usando o test.json existente', flush=True)
            results.append(json.loads((run_dir/'test.json').read_text()))
            continue
        print(f'{run_dir.name}: avaliando no teste...', flush=True)
        results.append(test_run(run_dir, labeled, split, args.device, args.workers))

    try:
        summarize(results, root)
        print(f"Relatório: {root/'comparison.md'}", flush=True)
    except ValueError as error:
        # Ex.: uma seed sem todos os modelos ainda; os test.json individuais ficam gravados.
        print(f'Relatório não gerado: {error}', flush=True)


if __name__ == '__main__':
    main()
