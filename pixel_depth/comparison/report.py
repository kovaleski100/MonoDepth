# SPDX-License-Identifier: Apache-2.0
"""Summary of all runs: comparison.csv, comparison.json and comparison.md.

``summarize`` receives the test.json rows of every run and writes, per
initialization (scratch/finetune/probe), mean ± sample std across seeds, the paired
AbsRel difference of Pixel-Depth vs the baseline and, for pretrained modes, the
gain over training from scratch.
"""
import csv
import json
from pathlib import Path

import numpy as np

from .backbones import LABELS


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
        # Best epoch may be fractional with --validate-every < 1 (e.g. 4.25).
        text = f"{item['mean']:,.2f}".rstrip('0').rstrip('.') if key == 'best_epoch' else f"{item['mean']:,.0f}"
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
