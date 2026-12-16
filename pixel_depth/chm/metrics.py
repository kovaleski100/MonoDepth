# SPDX-License-Identifier: Apache-2.0
"""Métricas de altura de vegetação, sobre todos os píxeis válidos de uma divisão.

    mae, rmse, bias (predição - LiDAR, em m), r2 (1 - SSE/SST na divisão)
    por classe de altura LiDAR (0-2, 2-5, 5-10, 10-20, 20-50 m) e para dossel >= 5 m
    IC 95% por bootstrap de blocos de 3 x 3 km (os blocos da divisão são a unidade
    independente; píxeis vizinhos não são), como pede a secção 7 da metodologia

As somas são guardadas por mosaico, para a tabela por mosaico e para o bootstrap.
"""
import numpy as np

BINS = (0., 2., 5., 10., 20., 50.01)
CANOPY = 5.
FIELDS = ('n', 'error', 'abs', 'square', 'ref', 'ref_square', 'pred')


def _sums(pred, ref):
    error = pred - ref
    return np.array([len(ref), error.sum(), np.abs(error).sum(), np.square(error).sum(),
                     ref.sum(), np.square(ref).sum(), pred.sum()], np.float64)


def sample_sums(pred, ref):
    """pred, ref: alturas dos píxeis válidos de um mosaico (1-D). Somas totais, por classe e >= 5 m."""
    pred, ref = np.asarray(pred, np.float64), np.asarray(ref, np.float64)
    groups = [_sums(pred, ref)]
    for low, high in zip(BINS[:-1], BINS[1:]):
        keep = (ref >= low) & (ref < high)
        groups.append(_sums(pred[keep], ref[keep]))
    keep = ref >= CANOPY
    groups.append(_sums(pred[keep], ref[keep]))
    return np.stack(groups)


def bin_names():
    return [f'{low:g}-{min(high, 50):g}m' for low, high in zip(BINS[:-1], BINS[1:])] + [f'>={CANOPY:g}m']


def summary(sums):
    """Métricas a partir das somas (FIELDS)."""
    n, error, absolute, square, ref, ref_square, pred = sums
    if n == 0:
        return {'pixels': 0}
    sst = ref_square - ref*ref/n
    return {'pixels': int(n), 'mae': float(absolute/n), 'rmse': float(np.sqrt(square/n)), 'bias': float(error/n),
            'r2': float(1-square/sst) if sst > 0 else None, 'mean_ref': float(ref/n), 'mean_pred': float(pred/n)}


def report(per_sample, blocks, bootstrap=2000, seed=0):
    """per_sample: {mosaico: sample_sums}; blocks: {mosaico: bloco}. Métricas da divisão inteira,
    por classe de altura e IC 95% por bootstrap de blocos para mae/rmse/bias/r2."""
    mosaics = sorted(per_sample)
    stacked = np.stack([per_sample[m] for m in mosaics])          # [mosaicos, grupos, campos]
    total = stacked.sum(0)
    result = summary(total[0])
    result['by_height'] = {name: summary(total[i+1]) for i, name in enumerate(bin_names())}
    names = sorted({blocks[m] for m in mosaics})
    result['mosaics'], result['blocks'] = len(mosaics), len(names)
    if bootstrap and len(names) > 1:
        by_block = np.stack([stacked[[blocks[m] == b for m in mosaics], 0].sum(0) for b in names])
        rng = np.random.default_rng(seed)
        draws = [summary(by_block[rng.integers(len(names), size=len(names))].sum(0)) for _ in range(bootstrap)]
        result['ci95_blocks'] = {key: [float(np.percentile([d[key] for d in draws if d.get(key) is not None], q))
                                       for q in (2.5, 97.5)] for key in ('mae', 'rmse', 'bias', 'r2')}
        result['ci95_blocks']['draws'] = bootstrap
    return result


def mosaic_rows(per_sample, blocks):
    rows = []
    for mosaic in sorted(per_sample):
        values = summary(per_sample[mosaic][0])
        rows.append({'mosaico': mosaic, 'bloco_3km': blocks[mosaic], 'pixeis': values['pixels'],
                     **{key: values.get(key) for key in ('mae', 'rmse', 'bias', 'r2', 'mean_ref', 'mean_pred')}})
    return rows
