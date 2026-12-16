# 7_dataset — dataset de treino Depth2CHM (SuperDove 2024 → altura da vegetação LiDAR)

```
~/.cache/depth2chm-py312/bin/python -I 7_dataset/construir_dataset.py      # a partir de CHM/; cria 7_dataset/v1/ (~15 min)
```

Tem só ficheiros GeoTIFF, JSON e CSV, sem código de treino. Tudo usa a mesma grelha: UTM 29N (EPSG:32629), 3 m, origem (540705, 4459077), 4378 × 4708 px.

## `v1/amostras/<mosaico>/`: uma amostra por mosaico LiDAR de 1 km² (182)
A janela de cada amostra é o retângulo que envolve o mosaico (cerca de 337 × 337 px). Os píxeis fora do mosaico têm `mascara = 0`, para que mosaicos vizinhos de divisões diferentes não partilhem píxeis válidos.

| ficheiro | conteúdo |
|---|---|
| `imagem_sr.tif` | entrada: 8 bandas SuperDove SR, uint16, reflectância × 10000, 0 = sem dados. Ordem: coastal_blue, blue, green_i, green, yellow, red, rededge, nir. Vem do mosaico georreferenciado ao LiDAR com spline cúbico (`2_alinhamento/superdove_2024_georref/`) |
| `altura.tif` | alvo: altura da vegetação em m (float32, NaN = sem alvo) |
| `mascara.tif` | 1 = usar o píxel no treino ou na avaliação; 0 = ignorar |
| `motivo.tif` | bits a explicar por que um píxel é inválido (tabela abaixo) |
| `udm2.tif` | UDM2 da cena, 8 bandas |
| `meta.json` | divisão, bloco, dias de voo, cena e data, Δt imagem − voo, fração válida, motivos, estatísticas da altura |

**Alvo:**
- CHM de vegetação a 1 m = máximo z das classes DGT 3/4/5 − DTM. O DTM é a média da classe 2, com lacunas interpoladas até 20 m.
- As células com retornos mas sem vegetação ficam com 0.
- Exclui-se a célula de 1 m com vegetação cujo DTM foi interpolado a mais de 10 m do solo direto.
- O valor de cada píxel de 3 m é o P95 das células de 1 m válidas, quando há pelo menos 5 de 9.

São as regras de `3_rotulo_depth2chm/config_2024.yaml`, aplicadas a `3_rotulo_depth2chm/work_lidar/`.

**`motivo.tif` (bits):**

| bit | significado |
|---|---|
| 1 | fora do mosaico LiDAR |
| 2 | sem imagem |
| 4 | UDM2 não limpo (clear = 0, ou neve, sombra, neblina ou nuvem) |
| 8 | LiDAR insuficiente (< 5 de 9 células de 1 m) |
| 16 | altura > 50 m |
| 32 | altura < 0 m |

`mascara` = 1 só quando `motivo` = 0.

## `v1/` (raiz)
- `divisao.csv`: mosaico → treino, validação ou teste.
  - Os mosaicos estão agrupados em blocos de 3 × 3 km. Um bloco inteiro vai para a mesma divisão, para evitar fuga de informação entre vizinhos.
  - O sorteio usa seed 42. Entre 4000 sorteios fica o que melhor se aproxima de 70/15/15 e iguala a altura média e a fração de dossel ≥ 5 m das três divisões.
- `dataset.json`: grelha; bandas; média, desvio e percentis 2/98 de cada banda **calculados só no treino** (para normalizar); estatísticas do alvo; regras; resumo de cada divisão; ficheiros de origem.
- `resumo.csv`: uma linha por mosaico (divisão, cena, voo, Δt, fração válida, altura média, fração ≥ 5 m).
- `area/`: `altura_3m.tif`, `mascara_3m.tif`, `motivo_3m.tif` e `mosaico_id_3m.tif` da área toda, para quem prefira recortar janelas livremente sobre o mosaico de imagem. Para manter a divisão nesse caso, usar `mosaico_id_3m.tif` com `divisao.csv`.

## Para usar no treino
- Calcular a perda só onde `mascara == 1`. O alvo tem NaN no resto.
- Normalizar a imagem com a média e o desvio de `dataset.json` (calculados no treino).
- As amostras têm cerca de 337 px. Para recortes de 256 × 256, sortear a posição dentro de cada amostra; para recortes que atravessam mosaicos, usar `area/`.
- Avaliar no `teste` só no fim. Para escolher hiperparâmetros, usar a `validacao`.

## Limitações conhecidas do alvo
- O dossel das plantações que a DGT pôs na classe 1 entra como altura 0, porque não pertence às classes 3/4/5.
- O DSM de máximo tem buracos (*pits*) dentro das copas. O P95 em 3 × 3 atenua-os, mas não os elimina.
- Em poucas células, há pontos de solo no tabuleiro das pontes que levantam o DTM (ver `6_infraestrutura/`).
- Data de cada mosaico: uma cena SuperDove por mosaico, na mesma estação do voo LiDAR, com 0 a 16 dias de diferença. A diferença exata está em `meta.json`.
