#!/usr/bin/env python3
"""Dataset de treino Depth2CHM v1: SuperDove 2024 (8 bandas SR) -> altura da vegetação do LiDAR DGT 2024, a 3 m.

Uma amostra por mosaico LiDAR de 1 km² (182), na grade comum UTM 29N de 3 m (origem 540705, 4459077, 4378 × 4708):
  amostras/<mosaico>/imagem_sr.tif   8 bandas SR (reflectância × 10000, uint16, 0 = sem dados), mosaico georreferenciado
                                     ao LiDAR com spline cúbico (2_alinhamento/superdove_2024_georref/mosaico_sr_3m.tif)
  amostras/<mosaico>/udm2.tif        UDM2 da mesma cena (8 bandas uint8)
  amostras/<mosaico>/altura.tif      alvo: P95 da altura da vegetação a 1 m em cada píxel de 3 m (m, float32, NaN = inválido)
  amostras/<mosaico>/mascara.tif     1 = píxel válido para treino/avaliação (todas as condições abaixo), 0 = ignorar
  amostras/<mosaico>/motivo.tif      porque é inválido (bits, ver MOTIVOS)
  amostras/<mosaico>/meta.json       voo, cena, Δt, frações, estatísticas, divisão
Na raiz: divisao.csv (treino/validação/teste por blocos de 3 × 3 km), dataset.json (grade, bandas, normalização
calculada só no treino), resumo.csv e area/ (alvo, máscara e motivo da área toda, para recortes livres).

Alvo (regras de 3_rotulo_depth2chm/config_2024.yaml, aplicadas ao work_lidar):
  CHM de vegetação a 1 m = máx(z das classes 3/4/5) − DTM (média da classe 2, lacunas interpoladas até 20 m);
  células com retornos mas sem vegetação = 0. Uma célula de 1 m com vegetação e DTM interpolado a > 10 m do solo
  direto é excluída. P95 das células válidas do bloco 3 × 3 se houver ≥ 5 de 9; > 50 m ou < 0 m = inválido.

    ~/.cache/depth2chm-py312/bin/python -I 7_dataset/construir_dataset.py
    ~/.cache/depth2chm-py312/bin/python -I 7_dataset/construir_dataset.py --out 7_dataset/v2 --seed 7   # opcional
"""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import shape
from shapely.ops import transform as stransform

CHM = Path(__file__).resolve().parents[1]
GEO = CHM / '2_alinhamento/superdove_2024_georref'
WL = CHM / '3_rotulo_depth2chm/work_lidar'
BLOCOS = CHM / '3_rotulo_depth2chm/planet/aoi_blocos.geojson'
X0, Y0, W, H, R = 540705.0, 4459077.0, 4378, 4708, 3.0
CRS = 'EPSG:32629'
T3 = rasterio.Affine(R, 0, X0, 0, -R, Y0)
BANDAS = ['coastal_blue', 'blue', 'green_i', 'green', 'yellow', 'red', 'rededge', 'nir']
MOTIVOS = {1: 'fora do mosaico LiDAR', 2: 'sem imagem', 4: 'UDM2 não limpo (clear=0, neve, sombra, neblina ou nuvem)',
           8: 'LiDAR insuficiente (< 5 de 9 células de 1 m válidas)', 16: 'altura > 50 m', 32: 'altura < 0 m'}
DTM_MAX_DIST, MIN_VALID, H_MAX, P = 10.0, 5, 50.0, 95


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def alvo():
    """altura P95 a 3 m e motivo (bits 8/16/32) da área toda."""
    hv = np.full((H, W), np.nan, np.float32)
    mot = np.zeros((H, W), np.uint8)
    with rasterio.open(WL / 'chm_veg_1m.tif') as fc, rasterio.open(WL / 'dsm_veg_1m.tif') as fv, \
            rasterio.open(WL / 'dtm_interp_dist_1m.tif') as fd:
        assert fc.width == 3 * W and fc.height == 3 * H and fc.transform.c == X0 and fc.transform.f == Y0
        step = 200
        for y in range(0, H, step):
            h = min(step, H - y)
            win = Window(0, 3 * y, 3 * W, 3 * h)
            c = fc.read(1, window=win)
            v = np.isfinite(fv.read(1, window=win))
            d = fd.read(1, window=win)
            c[v & (d > DTM_MAX_DIST)] = np.nan             # vegetação sobre DTM muito interpolado
            blk = c.reshape(h, 3, W, 3).transpose(0, 2, 1, 3).reshape(h, W, 9)
            n = np.isfinite(blk).sum(-1)
            with np.errstate(all='ignore'):
                p = np.nanpercentile(blk, P, axis=-1).astype(np.float32)
            ok = n >= MIN_VALID
            m = np.where(ok, 0, 8).astype(np.uint8)
            m[ok & (p > H_MAX)] |= 16
            m[ok & (p < 0)] |= 32
            hv[y:y + h] = np.where(m == 0, p, np.nan)
            mot[y:y + h] = m
    return hv, mot


def mosaicos():
    """id do mosaico por píxel (1..182; 0 = fora) e atributos de cada mosaico."""
    fw = Transformer.from_crs(4326, 32629, always_xy=True).transform
    feats = json.loads(BLOCOS.read_text())['features']
    feats.sort(key=lambda f: f['properties']['tile'])
    shp = [(stransform(fw, shape(f['geometry'])), i + 1) for i, f in enumerate(feats)]
    idx = rasterize([(g.__geo_interface__, i) for g, i in shp], out_shape=(H, W), transform=T3, fill=0, dtype='uint16')
    return idx, [f['properties'] for f in feats]


def divisao(props, hv, idx, seed, frac=(0.70, 0.15, 0.15), n_tent=4000):
    """Blocos de 3 × 3 mosaicos (3 km) sorteados para treino/validação/teste, escolhendo, entre n_tent sorteios,
    o que mais se aproxima das frações pedidas e da altura média e da fração de dossel ≥ 5 m do treino."""
    ids = [p['tile'] for p in props]
    bx = {t: ((int(t[3:6]) - 167) // 3, (int(t[6:9]) - 355) // 3) for t in ids}
    blocos = sorted(set(bx.values()))
    est = {}
    for i, t in enumerate(ids):
        v = hv[idx == i + 1]
        v = v[np.isfinite(v)]
        est[t] = (v.size, float(v.mean()) if v.size else 0.0, float((v >= 5).mean()) if v.size else 0.0)
    rng = np.random.default_rng(seed)
    melhor, custo_min = None, np.inf
    for _ in range(n_tent):
        ordem = rng.permutation(len(blocos))
        atrib, cont = {}, np.zeros(3)
        alvo_n = np.array(frac) * len(ids)
        for k in ordem:
            b = blocos[k]
            nb = sum(1 for t in ids if bx[t] == b)
            s = int(np.argmax(alvo_n - cont))
            atrib[b] = s
            cont[s] += nb
        sp = {t: atrib[bx[t]] for t in ids}

        def media(s, j):
            ws = [(est[t][0], est[t][j]) for t in ids if sp[t] == s and est[t][0]]
            n = sum(w for w, _ in ws)
            return sum(w * x for w, x in ws) / max(n, 1)
        custo = sum(abs(cont[s] / len(ids) - frac[s]) * 10 for s in range(3))
        custo += sum(abs(media(s, 1) - media(0, 1)) / max(media(0, 1), 1e-6) + abs(media(s, 2) - media(0, 2))
                     for s in (1, 2))
        if custo < custo_min:
            custo_min, melhor = custo, sp
    nomes = ['treino', 'validacao', 'teste']
    return {t: nomes[s] for t, s in melhor.items()}, {t: f'{bx[t][0]}_{bx[t][1]}' for t in ids}


def escrever(path, arr, base, dtype, nodata=None, desc=None):
    a = arr if arr.ndim == 3 else arr[None]
    prof = dict(base, count=a.shape[0], dtype=dtype)
    if nodata is not None:
        prof['nodata'] = nodata
    if np.dtype(dtype).kind == 'f':
        prof['predictor'] = 3
    with rasterio.open(path, 'w', **prof) as o:
        o.write(a.astype(dtype))
        for i, d in enumerate(desc or [], 1):
            o.set_band_description(i, d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=CHM / '7_dataset/v1')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    out = a.out
    (out / 'amostras').mkdir(parents=True, exist_ok=True)
    (out / 'area').mkdir(exist_ok=True)
    base = dict(driver='GTiff', crs=CRS, compress='deflate', tiled=True, blockxsize=256, blockysize=256)

    log('alvo a 3 m (≈ 5–10 min)')
    hv, mot = alvo()
    log('imagem, UDM2, cenas e mosaicos')
    with rasterio.open(GEO / 'mosaico_sr_3m.tif') as f:
        assert (f.width, f.height, f.transform) == (W, H, T3)
        sr = f.read()
    with rasterio.open(GEO / 'mosaico_udm2_3m.tif') as f:
        ud = f.read()
    with rasterio.open(GEO / 'mosaico_cena_3m.tif') as f:
        cena = f.read(1)
    cenas = {int(r['indice']): r for r in csv.DictReader(open(GEO / 'mosaico_cenas.csv'))}
    idx, props = mosaicos()
    mot[idx == 0] |= 1
    mot[(sr == 0).any(0)] |= 2
    mot[(ud[0] != 1) | (ud[1:6] != 0).any(0)] |= 4
    mask = (mot == 0)
    # area/altura_3m.tif guarda a altura onde o LiDAR é válido, mesmo sob nuvem ou fora das cenas
    escrever(out / 'area' / 'altura_3m.tif', np.where((mot & (8 | 16 | 32)) == 0, hv, np.nan), dict(base, width=W, height=H, transform=T3),
             'float32', np.nan, ['altura_vegetacao_p95_m'])
    escrever(out / 'area' / 'mascara_3m.tif', mask, dict(base, width=W, height=H, transform=T3), 'uint8', None, ['valido'])
    escrever(out / 'area' / 'motivo_3m.tif', mot, dict(base, width=W, height=H, transform=T3), 'uint8', None, ['motivo_bits'])
    escrever(out / 'area' / 'mosaico_id_3m.tif', idx, dict(base, width=W, height=H, transform=T3), 'uint16', 0, ['mosaico_id'])

    log('divisão espacial por blocos de 3 km')
    sp, bloco = divisao(props, np.where(mask, hv, np.nan), idx, a.seed)

    log('amostras')
    linhas = []
    for i, p in enumerate(props):
        t = p['tile']
        rr, cc = np.nonzero(idx == i + 1)
        r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        sl = (slice(r0, r1), slice(c0, c1))
        b = dict(base, width=int(c1 - c0), height=int(r1 - r0), transform=rasterio.Affine(R, 0, X0 + c0 * R, 0, -R, Y0 - r0 * R),
                 blockxsize=128, blockysize=128)
        d = out / 'amostras' / t
        d.mkdir(exist_ok=True)
        m_t = mask[sl] & (idx[sl] == i + 1)
        mo_t = mot[sl] | np.where(idx[sl] == i + 1, 0, 1).astype(np.uint8)
        h_t = np.where((mo_t & (1 | 8 | 16 | 32)) == 0, hv[sl], np.nan)
        escrever(d / 'imagem_sr.tif', sr[(slice(None),) + sl], dict(b, predictor=2), 'uint16', 0, BANDAS)
        escrever(d / 'udm2.tif', ud[(slice(None),) + sl], b, 'uint8', None,
                 ['clear', 'snow', 'shadow', 'light_haze', 'heavy_haze', 'cloud', 'confidence', 'unusable'])
        escrever(d / 'altura.tif', h_t, b, 'float32', np.nan, ['altura_vegetacao_p95_m'])
        escrever(d / 'mascara.tif', m_t, b, 'uint8', None, ['valido'])
        escrever(d / 'motivo.tif', mo_t, b, 'uint8', None, ['motivo_bits'])
        ks = np.bincount(cena[sl][idx[sl] == i + 1].ravel())
        k = int(ks[1:].argmax()) + 1 if ks.size > 1 else 0
        cn = cenas.get(k, {})
        voo = p.get('dominant_day')
        adq = cn.get('adquirida', '')[:10]
        dt = (datetime.fromisoformat(adq) - datetime.fromisoformat(voo)).days if adq and voo else None
        v = h_t[m_t]
        dentro = int((idx[sl] == i + 1).sum())
        meta = dict(mosaico=t, divisao=sp[t], bloco_3km=bloco[t], janela_grade=dict(col=int(c0), lin=int(r0),
                    largura=int(c1 - c0), altura=int(r1 - r0)), voo_lidar=dict(dia_dominante=voo, dias=p.get('days'),
                    varios_voos=p.get('multi_flight')), cena=cn.get('cena'), cena_adquirida=cn.get('adquirida'),
                    delta_dias_imagem_menos_voo=dt, pixeis_no_mosaico=dentro, fracao_valida=round(m_t.sum() / max(dentro, 1), 4),
                    motivos_fracao={MOTIVOS[bit]: round(float(((mo_t & bit) > 0)[idx[sl] == i + 1].mean()), 4)
                                    for bit in MOTIVOS if bit != 1},
                    altura=dict(media=round(float(v.mean()), 2) if v.size else None,
                                p50=round(float(np.percentile(v, 50)), 2) if v.size else None,
                                p95=round(float(np.percentile(v, 95)), 2) if v.size else None,
                                max=round(float(v.max()), 2) if v.size else None,
                                fracao_ge_5m=round(float((v >= 5).mean()), 4) if v.size else None))
        (d / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        linhas.append(dict(mosaico=t, divisao=sp[t], bloco_3km=bloco[t], cena=cn.get('cena'), voo=voo, delta_dias=dt,
                           fracao_valida=meta['fracao_valida'], altura_media=meta['altura']['media'],
                           fracao_ge_5m=meta['altura']['fracao_ge_5m']))
    with open(out / 'divisao.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['mosaico', 'divisao', 'bloco_3km'])
        w.writeheader()
        w.writerows({k: r[k] for k in ('mosaico', 'divisao', 'bloco_3km')} for r in linhas)
    with open(out / 'resumo.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    log('normalização (só treino) e dataset.json')
    tr_ids = [i + 1 for i, p in enumerate(props) if sp[p['tile']] == 'treino']
    mt = mask & np.isin(idx, tr_ids)
    px = sr[:, mt].astype(np.float64)
    hv_tr = hv[mt]
    resumo_div = {}
    for s in ('treino', 'validacao', 'teste'):
        ii = [i + 1 for i, p in enumerate(props) if sp[p['tile']] == s]
        mm = mask & np.isin(idx, ii)
        v = hv[mm]
        resumo_div[s] = dict(mosaicos=len(ii), pixeis_validos=int(mm.sum()), altura_media=round(float(v.mean()), 3),
                             fracao_ge_5m=round(float((v >= 5).mean()), 4), p95=round(float(np.percentile(v, 95)), 2))
    meta = dict(versao='v1', criado=time.strftime('%Y-%m-%dT%H:%M:%S'),
                grade=dict(crs=CRS, x0=X0, y0=Y0, largura=W, altura=H, resolucao_m=R),
                entrada=dict(ficheiro='imagem_sr.tif', bandas=BANDAS, escala='reflectância × 10000', nodata=0,
                             media_treino=[round(float(x), 2) for x in px.mean(1)],
                             desvio_treino=[round(float(x), 2) for x in px.std(1)],
                             p2_treino=[round(float(x), 1) for x in np.percentile(px, 2, axis=1)],
                             p98_treino=[round(float(x), 1) for x in np.percentile(px, 98, axis=1)]),
                alvo=dict(ficheiro='altura.tif', descricao='P95 da altura da vegetação (classes DGT 3/4/5) a 1 m, por píxel de 3 m',
                          unidade='m', nodata='NaN', media_treino=round(float(hv_tr.mean()), 3), desvio_treino=round(float(hv_tr.std()), 3),
                          regras=dict(dtm_max_dist_m=DTM_MAX_DIST, min_celulas_validas=MIN_VALID, altura_max_m=H_MAX, percentil=P)),
                mascara=dict(ficheiro='mascara.tif', valido=1, motivos_bits={str(k): v for k, v in MOTIVOS.items()}),
                divisao=dict(metodo='blocos de 3 × 3 mosaicos (3 km), sorteio com seed escolhido para equilibrar frações, altura média '
                             'e fração ≥ 5 m', seed=a.seed, **resumo_div),
                fontes=dict(imagem=str((GEO / 'mosaico_sr_3m.tif').relative_to(CHM)), udm2=str((GEO / 'mosaico_udm2_3m.tif').relative_to(CHM)),
                            lidar=str((WL / 'chm_veg_1m.tif').relative_to(CHM)), mosaicos=str(BLOCOS.relative_to(CHM))))
    (out / 'dataset.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    log('pronto: ' + json.dumps(resumo_div, ensure_ascii=False))


if __name__ == '__main__':
    main()
