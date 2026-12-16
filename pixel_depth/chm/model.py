# SPDX-License-Identifier: Apache-2.0
"""Modelo de altura de vegetação: backbone da comparação + DPT, adaptado ao CHM.

    entrada (C bandas, 3 m) -> [adaptador 1x1: C -> 3]  -> ampliação x upscale
        -> backbone (dav2, dinov2, dinov3 ou PixelUMM) + DPT -> altura em m
        -> média de volta para a grelha de 3 m

- adaptador: só com mais de 3 bandas. Começa a copiar R, G, B e a ignorar as
  outras, por isso no início o modelo é exatamente o modelo RGB; o peso das
  bandas extra é aprendido.
- ampliação: o ViT vê patches de 14 ou 16 px; a 3 m isso são 42-48 m por token.
  Ampliar a imagem (bilinear) dá tokens menores ao backbone; a saída é reduzida por
  média de área, para que a perda e as métricas fiquem na grelha de 3 m do alvo.
- saída: a última conv do DPT recomeça do zero (pesos 0, viés = altura média do
  treino) e a ativação passa de exp para softplus. Assim a predição começa na
  altura média, é sempre >= 0 e varia de forma linear em metros, onde a perda L1
  é medida. Com dav2, o resto do DPT continua pré-treinado.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class CHMNet(nn.Module):
    def __init__(self, net, in_channels=3, upscale=2.):
        super().__init__()
        self.net = net
        self.upscale = float(upscale)
        self.adapter = None
        if in_channels != 3:
            self.adapter = nn.Conv2d(in_channels, 3, 1)
            with torch.no_grad():
                self.adapter.weight.zero_()
                self.adapter.bias.zero_()
                for channel in range(3):
                    self.adapter.weight[channel, channel] = 1.

    def forward(self, image):
        b, _, h, w = image.shape
        x = self.adapter(image) if self.adapter is not None else image
        if self.upscale != 1:
            x = F.interpolate(x, scale_factor=self.upscale, mode='bilinear', align_corners=False)
        height = self.net(x)['depth'].float()
        height = height.reshape(b, 1, *height.shape[-2:])
        if height.shape[-2:] != (h, w):
            height = F.adaptive_avg_pool2d(height, (h, w))
        return height


def output_layer(net):
    """Última conv do DPT (32 -> 1 canal)."""
    return net.head.scratch.output_conv2[-1]


def reset_output(net, mean_height):
    """Saída softplus a começar na altura média do treino (ver o topo do ficheiro)."""
    net.head.activation = 'softplus'
    layer = output_layer(net)
    with torch.no_grad():
        layer.weight.zero_()
        # softplus(b) = média  <=>  b = log(exp(média) - 1)
        layer.bias.fill_(math.log(math.expm1(mean_height)))
    return {'activation': 'softplus', 'output_conv': 'zero weights, bias softplus^-1(mean train height)',
            'initial_height_m': mean_height}


def parameter_groups(model, lr):
    """Grupos do otimizador. 'head' = DPT novo + adaptador + última conv do DPT (sempre nova);
    'dpt' = DPT pré-treinado do dav2; 'backbone'; 'lora'."""
    output = {f'net.head.scratch.output_conv2.{len(model.net.head.scratch.output_conv2)-1}.{name}'
              for name, _ in output_layer(model.net).named_parameters()}
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if '.lora_A' in name or '.lora_B' in name:
            kind = 'lora'
        elif name.startswith('net.backbone.'):
            kind = 'backbone'
        elif name.startswith('net.head.') and 'dpt' in lr and name not in output:
            kind = 'dpt'
        else:
            kind = 'head'
        groups.setdefault(kind, []).append(parameter)
    if set(groups) - set(lr):
        raise ValueError(f'No learning rate for parameter groups {sorted(set(groups) - set(lr))}')
    return [{'params': parameters, 'lr': lr[kind], 'name': kind} for kind, parameters in groups.items()]
