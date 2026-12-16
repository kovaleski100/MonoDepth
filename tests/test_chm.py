# SPDX-License-Identifier: Apache-2.0
"""Treino de altura de vegetação (train_chm.py, pixel_depth/chm/).

Os testes com dados reais usam um subconjunto de 7_dataset/v1 (ligado por symlink)
e são saltados se o dataset não estiver na pasta do projeto."""
import csv
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from pixel_depth.chm.data import CHMDataset, band_normalization, dataset_info, load_split
from pixel_depth.chm.geotiff import georeference, read_tiff, write_float_geotiff
from pixel_depth.chm.metrics import bin_names, report, sample_sums, summary
from pixel_depth.chm.model import CHMNet, parameter_groups, reset_output
from pixel_depth.comparison.backbones import build_comparison_model

DATA = Path(__file__).resolve().parents[1]/'7_dataset/v1'
needs_data = pytest.mark.skipif(not (DATA/'dataset.json').is_file(), reason='7_dataset/v1 not present')


def subset(tmp_path, counts={'treino': 3, 'validacao': 2, 'teste': 2}):
    """Cópia leve do dataset: dataset.json, divisao.csv com poucos mosaicos e symlink das amostras."""
    root = tmp_path/'v1'
    root.mkdir()
    shutil.copy(DATA/'dataset.json', root)
    (root/'amostras').symlink_to(DATA/'amostras')
    with (DATA/'divisao.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    kept = [r for name, n in counts.items() for r in [r for r in rows if r['divisao'] == name][:n]]
    with (root/'divisao.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(kept)
    return root


def test_metrics_match_direct_formulas():
    rng = np.random.default_rng(0)
    ref = rng.uniform(0, 40, 1000)
    pred = ref + rng.normal(.5, 2, 1000)
    sums = sample_sums(pred, ref)
    values = summary(sums[0])
    error = pred - ref
    assert values['mae'] == pytest.approx(np.abs(error).mean())
    assert values['rmse'] == pytest.approx(np.sqrt((error**2).mean()))
    assert values['bias'] == pytest.approx(error.mean())
    assert values['r2'] == pytest.approx(1 - (error**2).sum()/((ref-ref.mean())**2).sum())
    # As classes de altura (sem a '>= 5 m', que se sobrepõe) somam todos os píxeis.
    assert sums[1:-1, 0].sum() == len(ref)
    assert sums[-1, 0] == (ref >= 5).sum()
    blocks = {'a': '0_0', 'b': '0_0', 'c': '1_0'}
    result = report({'a': sums, 'b': sums, 'c': sample_sums(pred[:10], ref[:10])}, blocks, bootstrap=50)
    assert result['blocks'] == 2 and set(result['by_height']) == set(bin_names())
    low, high = result['ci95_blocks']['mae']
    assert low <= high


def test_crops_keep_image_and_target_aligned():
    """Rotação/espelho iguais na imagem, no alvo e na máscara: aqui o alvo é uma função do canal 0."""
    rng = np.random.default_rng(1)
    raw = rng.integers(1, 4000, size=(3, 40, 50)).astype(np.uint16)
    valid = rng.random((40, 50)) > .2
    sample = {'mosaic': 'm', 'block': '0_0', 'image': raw, 'nodata': np.zeros((40, 50), bool),
              'height': np.where(valid, raw[0]/100., np.nan).astype(np.float32), 'valid': valid}
    normalization = (np.full(3, 1e-3, np.float32), np.zeros(3, np.float32))
    dataset = CHMDataset([sample], normalization, crop=24, crops_per_sample=20, augment=True)
    torch.manual_seed(0)
    for i in range(len(dataset)):
        item = dataset[i]
        assert item['image'].shape == (3, 24, 24) and item['height'].shape == item['valid'].shape == (1, 24, 24)
        mask = item['valid'][0]
        assert torch.allclose(item['image'][0][mask]*10, item['height'][0][mask], atol=1e-4)
        assert (item['height'][0][~mask] == 0).all()
    whole = CHMDataset([sample], normalization)[0]
    assert whole['image'].shape == (3, 40, 50)


def test_band_adapter_starts_as_the_rgb_model():
    torch.manual_seed(0)
    net, _ = build_comparison_model('dinov2', 'tiny')
    reset_output(net, 5.52)
    rgb, multi = CHMNet(net, 3, 1.).eval(), CHMNet(net, 8, 1.).eval()
    image = torch.randn(2, 8, 28, 42)
    with torch.no_grad():
        out = multi(image)
        assert torch.equal(out, rgb(image[:, :3]))
    assert out.shape == (2, 1, 28, 42) and torch.allclose(out, torch.full_like(out, 5.52), atol=1e-4)
    # Ampliação x2: saída de volta à grelha da entrada.
    assert CHMNet(net, 3, 2.)(image[:, :3]).shape == (2, 1, 28, 42)
    groups = {g['name']: g for g in parameter_groups(multi, {'head': 1e-3, 'backbone': 1e-4})}
    assert set(groups) == {'head', 'backbone'}
    assert any(p is multi.adapter.weight for p in groups['head']['params'])


@needs_data
def test_geotiff_reader_and_writer(tmp_path):
    from PIL import Image
    folder = DATA/'amostras'/sorted(p.name for p in (DATA/'amostras').iterdir())[0]
    for name in ('altura.tif', 'mascara.tif'):
        assert np.array_equal(read_tiff(folder/name), np.array(Image.open(folder/name)), equal_nan=True)
    image = read_tiff(folder/'imagem_sr.tif')
    assert image.dtype == np.uint16 and image.shape[2] == 8
    target = read_tiff(folder/'altura.tif')
    prediction = np.nan_to_num(target)*.5
    write_float_geotiff(tmp_path/'p.tif', prediction, folder/'altura.tif')
    values = read_tiff(tmp_path/'p.tif')
    assert np.array_equal(values, prediction.astype(np.float32))
    assert georeference(tmp_path/'p.tif') == georeference(folder/'altura.tif')
    assert np.array_equal(np.array(Image.open(tmp_path/'p.tif')), values)


@needs_data
def test_normalization_uses_train_statistics():
    data = dataset_info(DATA)
    scale, shift = band_normalization(data, 'rgb')
    entrada = data['info']['entrada']
    p2, p98 = entrada['p2_treino'][5], entrada['p98_treino'][5]   # vermelho
    assert p2*scale[0] + shift[0] == pytest.approx(-.485/.229, abs=1e-5)
    assert p98*scale[0] + shift[0] == pytest.approx((1-.485)/.229, abs=1e-5)


@needs_data
def test_training_resumes_exactly(tmp_path, monkeypatch):
    """Interrompido depois da época 1 e retomado = treino seguido, número a número."""
    import train_chm
    from pixel_depth.comparison import run_files
    root = subset(tmp_path)
    common = ['--data', str(root), '--device', 'cpu', '--backbone', 'dinov2', '--initialization', 'scratch',
              '--size', 'tiny', '--bands', 'rgbn', '--crop', '28', '--upscale', '1', '--crops-per-sample', '2',
              '--epochs', '2', '--batch-size', '2', '--workers', '0', '--figures', '1', '--export-predictions']
    train_chm.main(['--work-dir', str(tmp_path/'seguido'), *common])

    original = run_files.append_metrics
    def stop_after_first(output, record):
        original(output, record)
        if record['epoch'] == 1:
            raise KeyboardInterrupt
    monkeypatch.setattr(run_files, 'append_metrics', stop_after_first)
    with pytest.raises(KeyboardInterrupt):
        train_chm.main(['--work-dir', str(tmp_path/'retomado'), *common])
    monkeypatch.setattr(run_files, 'append_metrics', original)
    train_chm.main(['--work-dir', str(tmp_path/'retomado'), '--resume', *common])

    run = 'dinov2-seed42-rgbn'
    metrics = [[json.loads(line) for line in (tmp_path/name/'runs'/run/'metrics.jsonl').read_text().splitlines()]
               for name in ('seguido', 'retomado')]
    for a, b in zip(*metrics):
        assert a['loss'] == b['loss'] and a['validation'] == b['validation']
    tests = [json.loads((tmp_path/name/'runs'/run/'test.json').read_text())['test'] for name in ('seguido', 'retomado')]
    assert tests[0]['mae'] == tests[1]['mae'] and tests[0]['mosaics'] == 2
    out = tmp_path/'seguido'
    assert (out/'resumo.md').is_file() and (out/'runs'/run/'teste_mosaicos.csv').is_file()
    assert len(list((out/'runs'/run/'predicoes').glob('*.tif'))) == 4
    assert (out/'runs'/run/'figuras'/'teste_dispersao.png').is_file()
