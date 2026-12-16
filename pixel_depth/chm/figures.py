# SPDX-License-Identifier: Apache-2.0
"""Figuras de diagnóstico do treino de altura de vegetação (PNG, matplotlib).

    mosaic_panel   RGB | altura LiDAR | altura prevista | erro (previsto - LiDAR)
    scatter        histograma 2D previsto x LiDAR de todos os píxeis válidos, com a reta 1:1

Cores: altura numa só tonalidade (azul, claro = baixo, escuro = alto); erro
divergente azul (subestima) <-> vermelho (sobrestima) com cinzento neutro no zero.
Píxeis fora da máscara ficam num cinzento médio e não entram em nenhuma escala.
"""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np

HEIGHT = LinearSegmentedColormap.from_list(
    'altura', ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
ERROR = LinearSegmentedColormap.from_list('erro', ['#0e3d7e', '#338ced', '#efefef', '#eb6263', '#a51d1e'])
MASKED = '#8c8c8c'
TEXT = '#1f1f1f'
for colormap in (HEIGHT, ERROR):
    colormap.set_bad(MASKED)


def true_color(image, low, high):
    """image (3,H,W) bruto R,G,B -> RGB 0..1 esticado entre p2 e p98 do treino."""
    rgb = (image[:3].astype(np.float32)-low[:, None, None])/(high-low)[:, None, None]
    return np.clip(rgb.transpose(1, 2, 0), 0, 1)


def mosaic_panel(path, rgb, reference, prediction, valid, title, top=None):
    reference = np.where(valid, reference, np.nan)
    shown = np.where(valid, prediction, np.nan)
    top = top or max(20., float(np.nanpercentile(reference, 99)) if valid.any() else 20.)
    error = shown-reference
    limit = max(5., float(np.nanpercentile(np.abs(error), 98)) if valid.any() else 5.)
    figure, axes = plt.subplots(1, 4, figsize=(16, 4.6), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title('SuperDove RGB (3 m)', color=TEXT)
    for axis, data, name in ((axes[1], reference, 'Altura LiDAR (m)'), (axes[2], shown, 'Altura prevista (m)')):
        image = axis.imshow(data, cmap=HEIGHT, vmin=0, vmax=top, interpolation='nearest')
        axis.set_title(name, color=TEXT)
    figure.colorbar(image, ax=axes[1:3], shrink=.85, label='m')
    image = axes[3].imshow(error, cmap=ERROR, vmin=-limit, vmax=limit, interpolation='nearest')
    axes[3].set_title('Previsto - LiDAR (m)', color=TEXT)
    figure.colorbar(image, ax=axes[3], shrink=.85, label='m')
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(f'{title}   (cinzento: fora da máscara)', color=TEXT)
    figure.savefig(path, dpi=110)
    plt.close(figure)


def scatter(path, reference, prediction, title, top=50.):
    figure, axis = plt.subplots(figsize=(6, 5.4), constrained_layout=True)
    edges = np.linspace(0, top, 101)
    counts, _, _ = np.histogram2d(reference, prediction, bins=(edges, edges))
    counts = np.ma.masked_equal(counts.T, 0)
    colormap = HEIGHT.copy()
    colormap.set_bad((0, 0, 0, 0))   # células sem píxeis: fundo, não o cinzento de 'fora da máscara'
    image = axis.pcolormesh(edges, edges, counts, cmap=colormap, norm=LogNorm(vmin=1, vmax=max(2, counts.max())))
    axis.plot([0, top], [0, top], color=TEXT, linewidth=1, linestyle='--', label='1:1')
    axis.set_xlabel('Altura LiDAR (m)', color=TEXT)
    axis.set_ylabel('Altura prevista (m)', color=TEXT)
    axis.set_title(title, color=TEXT)
    axis.set_aspect('equal')
    axis.grid(color='#e6e6e6', linewidth=.6)
    axis.set_axisbelow(True)
    axis.legend(loc='upper left', frameon=False)
    figure.colorbar(image, ax=axis, label='píxeis (escala log)')
    figure.savefig(path, dpi=110)
    plt.close(figure)
