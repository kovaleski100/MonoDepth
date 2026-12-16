# SPDX-License-Identifier: Apache-2.0
"""Leitura e escrita dos GeoTIFF do 7_dataset, com a biblioteca tifffile.

    read_tiff(path)                         a imagem como array numpy
    write_float_geotiff(path, array, like)  grava uma predição com a georreferência de `like`

Os rasters de altura (float32) estão comprimidos com o "predictor" de vírgula
flutuante; para o tifffile os ler é preciso também o pacote imagecodecs.
"""
import numpy as np
import tifffile

# Tags que dizem onde a imagem fica no mapa (GeoTIFF) e qual é o valor "sem dados" (GDAL).
GEO_TAGS = {33550, 33922, 34264, 34735, 34736, 34737, 42113}


def read_tiff(path):
    """(altura, largura) com uma banda; (altura, largura, bandas) com várias."""
    return tifffile.imread(path)


def georeference(path):
    """As tags de georreferência de um GeoTIFF: {número da tag: valor}."""
    with tifffile.TiffFile(path) as tif:
        return {tag.code: tag.value for tag in tif.pages[0].tags if tag.code in GEO_TAGS}


def write_float_geotiff(path, array, like):
    """Grava `array` como float32 com a georreferência de `like` (o altura.tif do mesmo
    mosaico), para a predição abrir no QGIS no sítio certo."""
    with tifffile.TiffFile(like) as reference:
        page = reference.pages[0]
        if page.shape[:2] != np.shape(array):
            raise ValueError('Prediction and reference raster differ in size')
        tags = [(tag.code, tag.dtype, tag.count, tag.value, True)
                for tag in page.tags if tag.code in GEO_TAGS]
    tifffile.imwrite(path, np.asarray(array, np.float32), extratags=tags)
