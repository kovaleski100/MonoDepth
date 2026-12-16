# SPDX-License-Identifier: Apache-2.0
"""Leitura de dados.

    npz_dataset.py  DepthDataset: amostras .npz listadas num manifesto CSV
                    (usado pelo comando `pixel-depth train/evaluate`)
    nyu.py          NYUDataset: download do NYUv2, divisão treino/validação/teste
                    e leitura direta do .mat (usado pelo experimento de comparação)
"""
