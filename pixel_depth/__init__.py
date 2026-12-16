# SPDX-License-Identifier: Apache-2.0
"""Pixel-Depth: estimação de profundidade com os blocos UND do PixelSeg.

Organização do pacote:

    model/        a arquitetura Pixel-Depth (backbone UND + cabeças DA3)
    data/         leitura de dados: amostras .npz e o dataset NYUv2
    comparison/   experimento que compara backbones (DINOv2, DINOv3, PixelUMM) no NYUv2
    third_party/  código copiado de outros projetos (DA3, DINOv2, DINOv3); não editar
    losses.py     funções de perda e métricas, usadas por todos
    cli.py        comando `pixel-depth` (train / evaluate / infer / architecture)
"""
from .model import PixelDepth, PixelDepthConfig
from .losses import depth_loss, depth_metrics, ray_loss, da3_loss

__all__ = ['PixelDepth', 'PixelDepthConfig', 'depth_loss', 'depth_metrics',
           'ray_loss', 'da3_loss']
