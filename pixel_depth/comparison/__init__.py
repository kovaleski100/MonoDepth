# SPDX-License-Identifier: Apache-2.0
"""Peças do experimento de comparação de backbones no NYUv2 (monocular).

O fluxo do experimento está nos arquivos da raiz: train.py (treino) e test.py
(avaliação no teste). Aqui ficam as peças que eles usam:

    backbones.py   constrói cada modelo comparado: DINOv2, DINOv3, Pixel-Depth, DA3 antigo
    pretrained.py  lê o manifesto de pesos pré-treinados, confere SHA-256 e carrega os pesos
    pixelumm.py    adapta o backbone UND do PixelUMM 8B (mapeamento de nomes dos pesos)
    lora.py        LoRA, congelamento do backbone e gravação dos pesos congelados
    resources.py   estimativa de memória/disco e criação do otimizador
    settings.py    opções do train.py, o que treina em cada rodada e o plano do experimento
    run_files.py   pasta de cada rodada: run.json, best.pt, last.pt e retomada
    report.py      comparison.md / .csv / .json com todas as rodadas
    gallery.py     galeria HTML/PNG com exemplos de predição
"""
