# SPDX-License-Identifier: Apache-2.0
"""Dados do 7_dataset (SuperDove 2024, 3 m -> altura da vegetação LiDAR DGT).

Cada amostra é um mosaico LiDAR de 1 km² (~337 x 337 px), em
<dataset>/amostras/<mosaico>/ (imagem_sr.tif, altura.tif, mascara.tif, meta.json).
A divisão treino/validação/teste vem de divisao.csv (blocos de 3 x 3 km) e não é
refeita aqui. Todas as amostras cabem em memória (~330 MB com as 8 bandas).

Entrada do modelo, por banda: reflectância esticada entre os percentis 2 e 98 do
TREINO (dataset.json), para que 0..1 seja o intervalo típico de cada banda.
Os três primeiros canais são sempre vermelho, verde e azul, normalizados como o
ImageNet, que é o que os backbones pré-treinados esperam; as bandas extra
(--bands rgbn/todas) vêm depois, centradas em 0,5 com desvio 0,25.
Píxeis sem imagem (0 em alguma banda) ficam a 0 em todos os canais.
"""
import csv
import hashlib
import json
from pathlib import Path

from scipy.ndimage import maximum_filter, gaussian_filter

import numpy as np
import torch
from torch.utils.data import Dataset

from .geotiff import read_tiff

BANDS = ('coastal_blue', 'blue', 'green_i', 'green', 'yellow', 'red', 'rededge', 'nir')
BAND_SETS = {'rgb': ('red', 'green', 'blue'),
             'rgbn': ('red', 'green', 'blue', 'nir'),
             'todas': ('red', 'green', 'blue', 'coastal_blue', 'green_i', 'yellow', 'rededge', 'nir')}
SPLITS = ('treino', 'validacao', 'teste')
IMAGENET_MEAN = (.485, .456, .406)
IMAGENET_STD = (.229, .224, .225)

def filter_chm(height, valid, max_size=3, sigma=0.5):
    """Máximo local seguido de suavização gaussiana.

    max_size: lado da janela do máximo, em pixels.
    sigma: desvio-padrão do filtro gaussiano, em pixels.
    Pixels inválidos não contribuem; a máscara original é preservada.
    """
    if max_size < 1 or max_size % 2 != 1:
        raise ValueError('max_size deve ser inteiro positivo e ímpar')
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('sigma deve ser finito e não negativo')

    height = np.asarray(height, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)

    # -inf impede que pixels inválidos influenciem o máximo.
    dilated = maximum_filter(
        np.where(valid, height, -np.inf),
        size=max_size,
        mode='constant',
        cval=-np.inf,
    )

    # Suavização normalizada pela máscara:
    # valores ausentes não são interpretados como altura zero.
    numerator = gaussian_filter(
        np.where(valid, dilated, 0.),
        sigma=sigma, mode='constant', cval=0.,
    )
    denominator = gaussian_filter(
        valid.astype(np.float32),
        sigma=sigma, mode='constant', cval=0.,
    )

    result = np.full(height.shape, np.nan, dtype=np.float32)
    np.divide(
        numerator, denominator,
        out=result,
        where=valid & (denominator > 0),
    )
    return result


def dataset_info(root):
    """dataset.json + divisão por mosaico, com um hash dos dois ficheiros (vai para a assinatura da rodada)."""
    root = Path(root)
    info = json.loads((root/'dataset.json').read_text())
    if tuple(info['entrada']['bandas']) != BANDS:
        raise ValueError(f'Unexpected band order in {root/"dataset.json"}')
    with (root/'divisao.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    split = {name: sorted(row['mosaico'] for row in rows if row['divisao'] == name) for name in SPLITS}
    blocks = {row['mosaico']: row['bloco_3km'] for row in rows}
    if sum(map(len, split.values())) != len(rows):
        raise ValueError('divisao.csv has an unknown split name')
    digest = hashlib.sha256((root/'dataset.json').read_bytes() + (root/'divisao.csv').read_bytes()).hexdigest()
    return {'root': str(root.resolve()), 'version': info.get('versao'), 'sha256': digest, 'info': info,
            'split': split, 'blocks': blocks}


def load_split(data, name, bands='rgb', chm_filter=None):
    """Lê as amostras de uma divisão: imagem uint16 (C,H,W) só com as bandas pedidas,
    altura float32 (H,W) com NaN fora da máscara, e a máscara booleana."""
    root = Path(data['root'])
    order = [BANDS.index(band) for band in BAND_SETS[bands]]
    samples = []
    for mosaic in data['split'][name]:
        folder = root/'amostras'/mosaic
        image = read_tiff(folder/'imagem_sr.tif')
        height = read_tiff(folder/'altura.tif')
        valid = read_tiff(folder/'mascara.tif') == 1
        if image.shape[:2] != height.shape or valid.shape != height.shape or image.shape[2] != len(BANDS):
            raise ValueError(f'Inconsistent rasters in {folder}')
        if not np.isfinite(height[valid]).all():
            raise ValueError(f'NaN height inside the mask in {folder}')

        if chm_filter is not None:
            height = filter_chm(height, valid, **chm_filter)

        nodata = (image == 0).any(-1)
        samples.append({'mosaic': mosaic, 'block': data['blocks'][mosaic],
                        'image': np.ascontiguousarray(image[..., order].transpose(2, 0, 1)),
                        'nodata': nodata, 'height': np.where(valid, height, np.nan).astype(np.float32),
                        'valid': valid, 'folder': str(folder)})
    return samples


def band_normalization(data, bands='rgb'):
    """(escala, deslocamento) por canal: canal = raw*escala + deslocamento."""
    entrada = data['info']['entrada']
    low = np.array([entrada['p2_treino'][BANDS.index(b)] for b in BAND_SETS[bands]], np.float32)
    high = np.array([entrada['p98_treino'][BANDS.index(b)] for b in BAND_SETS[bands]], np.float32)
    mean = np.array(IMAGENET_MEAN + (.5,)*(len(low)-3), np.float32)
    std = np.array(IMAGENET_STD + (.25,)*(len(low)-3), np.float32)
    # ((raw-low)/(high-low) - mean)/std
    scale = 1/((high-low)*std)
    return scale, -(low/(high-low)+mean)/std


class CHMDataset(Dataset):
    """Treino (crop dado): `crops_per_sample` recortes aleatórios de crop x crop px por
    mosaico e época, com aumento opcional (espelhos e rotações de 90°, válidos numa
    imagem vista de cima). Avaliação (crop=None): cada mosaico inteiro, uma vez.

    Cada item: image (C,H,W) normalizada, height (1,H,W) em m (0 fora da máscara),
    valid (1,H,W) e index (posição da amostra em `samples`).
    O sorteio usa o RNG do torch, que o DataLoader semeia por (seed, época)."""
    def __init__(self, samples, normalization, crop=None, crops_per_sample=1, augment=False,
                 min_valid=.25, attempts=10):
        self.samples = samples
        self.scale, self.shift = (torch.from_numpy(v)[:, None, None] for v in normalization)
        self.crop = crop
        self.crops_per_sample = crops_per_sample if crop else 1
        self.augment = augment and bool(crop)
        self.min_valid, self.attempts = min_valid, attempts
        if crop and any(min(s['valid'].shape) < crop for s in samples):
            raise ValueError(f'--crop {crop} is larger than a sample')

    def __len__(self):
        return len(self.samples)*self.crops_per_sample

    def __getitem__(self, index):
        position = index % len(self.samples)
        sample = self.samples[position]
        rows, cols = sample['valid'].shape
        top, left, h, w = 0, 0, rows, cols
        if self.crop:
            h = w = self.crop
            # Recorte com pelo menos min_valid de píxeis válidos (fica o melhor de `attempts`).
            best = -1.
            for _ in range(self.attempts):
                y = int(torch.randint(rows-h+1, ()))
                x = int(torch.randint(cols-w+1, ()))
                fraction = sample['valid'][y:y+h, x:x+w].mean()
                if fraction > best:
                    best, top, left = fraction, y, x
                if fraction >= self.min_valid:
                    break
        window = (slice(top, top+h), slice(left, left+w))
        image = torch.from_numpy(sample['image'][(slice(None),)+window].astype(np.float32))
        image = (image*self.scale + self.shift).clamp(-6, 6)
        image = image.masked_fill(torch.from_numpy(sample['nodata'][window])[None], 0.)
        valid = torch.from_numpy(sample['valid'][window].copy())[None]
        height = torch.from_numpy(np.nan_to_num(sample['height'][window], nan=0.))[None]
        if self.augment:
            turns = int(torch.randint(4, ()))
            flip = bool(torch.randint(2, ()))
            image, height, valid = (t.rot90(turns, (-2, -1)) for t in (image, height, valid))
            if flip:
                image, height, valid = (t.flip(-1) for t in (image, height, valid))
        return {'image': image.contiguous(), 'height': height.contiguous(), 'valid': valid.contiguous(),
                'index': position}
