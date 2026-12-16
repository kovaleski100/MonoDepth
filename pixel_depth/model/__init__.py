# SPDX-License-Identifier: Apache-2.0
"""A arquitetura Pixel-Depth.

    config.py    PixelDepthConfig: todos os hiperparâmetros do modelo
    layers.py    blocos básicos vindos do PixelSeg (RMSNorm, GQA, MRoPE, SwiGLU)
    backbone.py  backbone: patches -> blocos UND com atenção local/global entre vistas
    network.py   PixelDepth: backbone + cabeça DualDPT (profundidade, raios) + câmera
    diagram.py   desenha a arquitetura em SVG (`pixel-depth architecture`)
"""
from .config import PixelDepthConfig
from .network import PixelDepth

__all__ = ['PixelDepth', 'PixelDepthConfig']
