# SPDX-License-Identifier: Apache-2.0
"""Altura de vegetação (Depth2CHM) a partir de SuperDove 3 m, com os backbones da comparação.

O fluxo está em train_chm.py, na raiz. Aqui ficam as peças:

    geotiff.py   leitura/escrita de GeoTIFF (tifffile + imagecodecs)
    data.py      7_dataset: divisão, leitura das amostras, normalização, recortes
    model.py     adaptador de bandas, ampliação, saída em metros e grupos de lr
    metrics.py   MAE/RMSE/viés/R², por classe de altura, IC por blocos de 3 km
    figures.py   painéis por mosaico e dispersão previsto x LiDAR
"""
