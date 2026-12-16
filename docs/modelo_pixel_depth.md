# Modelo Pixel-Depth: API, arquitetura, dados e treino

> Este guia cobre o **modelo Pixel-Depth** (multivista, cabeça DualDPT) e o comando
> `pixel-depth` (`pixel_depth/cli.py`). Para a comparação de backbones no NYUv2, veja
> [comparacao_backbones.md](comparacao_backbones.md).

Experimento separado: blocos UND do seu PixelSeg (projeção de patches, RMSNorm,
GQA, MRoPE e SwiGLU) com quatro saídas intermediárias, atenção local/global
entre vistas e cabeça DA3 para depth + ray + confiança.

Os arquivos do DA3 e do SegPixelUMM existentes na pasta pai não são alterados.
O pacote é independente de `depth_anything_3` e `seg_pixelumm` na execução.
O DPT, DualDPT, CameraDec e utilitários necessários foram copiados com as licenças
originais para `pixel_depth/third_party/da3_heads`. Os hashes das fontes do DA3 estão em
`pixel_depth/third_party/da3_heads/PROVENANCE.json`. A única alteração nos arquivos copiados é um import
local no DPT. RMSNorm e a matemática rotary vieram do seu SegPixelUMM.

Instalação: veja o [README](../README.md#instalação). Não precisa instalar o DA3
original, Transformers, xformers nem baixar pesos: o modelo usa pesos novos por
padrão e não é compatível diretamente com checkpoints oficiais do DA3 ou PixelUMM.

## API

```python
import torch
from pixel_depth import PixelDepth, PixelDepthConfig, depth_loss

model = PixelDepth(PixelDepthConfig())
images = torch.randn(1, 2, 3, 224, 320)  # B, vistas, canais, H, W
output = model(images, export_feat_layers=(7, 11))
# depth/depth_conf: [B, vistas, H, W]
# extrinsics: [B, vistas, 3, 4], world-to-camera
# intrinsics: [B, vistas, 3, 3]
# pose_encoding: [B, vistas, 9], camera-to-world translation, xyzw quaternion, FOV
# aux: dict camada -> [B, vistas, H_padded/p, W_padded/p, hidden_size]
loss = depth_loss(output, torch.ones(1, 2, 224, 320))
loss.backward()
model.save('runs/example/model.pt')
restored = PixelDepth.load('runs/example/model.pt').eval()
```

Entrada monocular `[B,C,H,W]` também é aceita; a saída mantém a dimensão de
vistas. Padding replicate até múltiplos do patch é interno; a profundidade
retorna na resolução original. O DPT e a geometria de câmera operam em FP32
mesmo sob autocast. `model.half()` não é suportado; use autocast.

A normalização é externa: prepare dados de treino, validação e inferência
com as mesmas estatísticas, calculadas no treino. Para RGB em [0,1], uma
possibilidade é `(image - 0.5) / 0.5`; não há conversão automática de uint8.
Os canais podem ser multiespectrais via `in_channels`, com normalização por banda.

## Arquitetura e configurações

Para gerar um desenho simplificado da arquitetura ativa em SVG:

```bash
python -m pixel_depth.cli architecture \
  --config configs/model/small.json \
  --output docs/architecture.svg
```

O diagrama resume o caminho `input → patch embedding → backbone local/global →
DualDPT` e mostra as saídas de depth, ray, confidence e câmera. Linhas
tracejadas representam condicionamento ou supervisão opcionais.

- `configs/model/small.json`: 12 blocos, largura 384, quatro features locais/globais
  de 768 canais, patches 16, profundidade/confiança e predição de câmera.
  Após `alt_start=4`, blocos ímpares fazem atenção global entre todas as vistas;
  os demais fazem atenção independente por vista. A concatenação preserva
  a última feature local e a feature corrente normalizada, como no DA3.
- `configs/model/mono.json`: quatro blocos, largura 128, sem atenção entre vistas,
  câmeras ou confiança. Útil para primeiro treino/ablação.
- `out_layers` são quatro índices distintos em ordem crescente, começando em zero.
- `gradient_checkpointing=true` reduz memória de ativações no backbone.
- `patch_size=14` também é permitido: não usamos o decoder progressivo do
  PixelSeg, que impunha potência de dois. Isso muda a projeção de entrada e
  impede transferência direta de um checkpoint treinado com patches 16.

A vista zero é sempre a referência. Não há seleção/reordenação automática de
referência. Os tokens de referência e das demais vistas são aprendidos; o eixo
temporal do MRoPE permanece zero. Cada vista usa a mesma grade espacial, com
coordenadas zero reservadas ao token de câmera. Isto é uma adaptação para
geometria multivista, não o processamento de tubelets do PixelUMM original.

O decoder usa uma cabeça DualDPT: a branch principal prevê profundidade e
confiança; a branch auxiliar prevê ray map de seis canais e confiança. Ainda não
há neste pacote uma cabeça de Gaussian Splatting nem a API
`DepthAnything3.inference`.

## Transferir seu checkpoint de segmentação

`model.load_pixelseg_backbone(state_dict)` aceita `SegPixelUMM.state_dict()` ou
`SegPixelUMM.backbone.state_dict()`. Exige igualdade de canais, patch, largura,
camadas, cabeças e dimensões de atenção; valida nomes e shapes antes de carregar.
Os pesos do decoder de segmentação são descartados e o token de câmera é novo.
MRoPE theta/epsilon não estão nos pesos: mantenha-os iguais à configuração original.
Adicionar câmera e atenção entre vistas muda o comportamento mesmo com os pesos
transferidos; isso não garante retenção da qualidade de segmentação.

O seu experimento Sentinel-2 tem **13 canais**, largura 128 e quatro blocos.
Para transferi-lo, parta de `configs/model/mono.json` e defina `in_channels=13`; para
uma experiência RGB, a projeção de 13 bandas não pode ser carregada diretamente.

O CLI aceita `--pixelseg-checkpoint backbone.pt`, carregado com `weights_only=True`.
Para checkpoints completos do seu trainer que contenham estados NumPy/Python,
exporte primeiro apenas o state_dict usando seu ambiente e um checkpoint local
confiável:

```python
import torch
saved = torch.load('run/best.pt', map_location='cpu', weights_only=False)
torch.save(saved['model'], 'backbone.pt')
```

## Dados e treino posterior

Cada amostra é um `.npz` com:

| Chave | Formato | Conteúdo |
| --- | --- | --- |
| `image` | `[C,H,W]` ou `[S,C,H,W]` | float32 já normalizado |
| `depth` | `[H,W]` ou `[S,H,W]` | profundidade positiva, nas mesmas unidades em todo o dataset |
| `valid` | igual a `depth`, opcional | máscara 0/1 de supervisão |
| `teacher_depth` | igual a `depth`, opcional | pseudo-depth produzido offline pelo DA3 Teacher |
| `teacher_valid` | igual a `depth`, opcional | máscara da supervisão teacher (densa: não se limita ao GT) |
| `eval_depth` | `[H0,W0]` ou `[S,H0,W0]`, opcional | GT na resolução original, usado só na avaliação |
| `eval_valid` | igual a `eval_depth`, opcional | máscara de avaliação (ex.: crop NYU) |
| `ray` | `[H,W,6]` ou `[S,H,W,6]` | origem + direção do raio por pixel |
| `ray_valid` | `[H,W]` ou `[S,H,W]`, opcional | máscara da supervisão de rays |
| `extrinsics` | `[S,3,4]` ou `[S,4,4]`, opcional | world-to-camera |
| `intrinsics` | `[S,3,3]`, opcional | calibração em pixels |

Na API, câmeras também exigem eixo de batch. Extrínsecas devem estar no sistema
da primeira vista, com translações nas mesmas unidades da profundidade. Alinhe-as
no preparo do dataset. O modelo não estima essa transformação de referência.
NaN, Inf e profundidades <=0 são ignorados pela loss. Amostras/batches inteiros
sem supervisão válida geram erro. Entradas de imagem precisam ser finitas.
Para batch >1, as amostras precisam ter as mesmas dimensões e número de vistas.

Crie manifests CSV, com caminhos relativos ao próprio CSV:

```csv
sample
samples/scene_001.npz
samples/scene_002.npz
```

```bash
pixel-depth train --config configs/model/small.json \
  --train-manifest /dados/train.csv --val-manifest /dados/val.csv \
  --output runs/pixel-small-seed42 --epochs 20 --device cuda

# Treinamento DA3-style completo: exige teacher_depth e ray em cada NPZ.
# Primeiro gere os pseudo-labels com o DA3MONO-LARGE (ou seu checkpoint teacher):
python scripts/da3_style/generate_teacher_labels.py \
  --manifest /dados/train.csv --output-manifest /dados/train_full_dense.csv \
  --output-dir /dados/teacher_dense_npz --model depth-anything/DA3MONO-LARGE

pixel-depth train --full-da3 --config configs/model/small_nyu.json \
  --train-manifest /dados/train_full_dense.csv --val-manifest /dados/val_full_dense.csv \
  --output runs/pixel-full-seed42 --epochs 20 --device cuda

pixel-depth evaluate --checkpoint runs/pixel-small-seed42/best.pt \
  --manifest /dados/test.csv --output runs/pixel-small-seed42/test.json

pixel-depth infer --checkpoint runs/pixel-small-seed42/last.pt \
  --input /dados/samples/scene_001.npz --output predictions/scene_001.npz
```

O trainer usa AdamW, clipping, loss de profundidade em log com componente
invariante à escala e supervisão de confiança. Com `--ray-weight > 0`, também
supervisiona o ray map; com `--teacher-weight > 0`, usa `teacher_depth` como
pseudo-label adicional. O teacher é ajustado em escala/shift nos pixels com GT
e depois aplicado à imagem inteira, cobrindo buracos do sensor; o termo de
confiança é aprendido só com o GT real. `--full-da3` ativa ambos e falha se os alvos não
existirem. Com poses anotadas, também é possível supervisionar a câmera por
rotação, translação e calibração via `--camera-weight`. Sem poses,
o decoder de câmera **não é treinado** e suas predições não são utilizáveis.
`--condition-cameras` injeta câmeras conhecidas no backbone (exige ambas as
anotações); por padrão o modelo aprende sem esse condicionamento. No protocolo
de avaliação, use o mesmo regime e não forneça câmeras que o baseline não recebe.

Gera `run.json` (configuração, parâmetros e seed), `metrics.jsonl`, `last.pt` e,
com `--val-manifest`, `best.pt` (melhor `raw_abs_rel` de validação; avalie este
no teste). Salva o modelo a cada época; o checkpoint deste trainer não inclui estado do
otimizador nem retomada. O diretório de saída deve estar vazio. Não há DDP,
scheduler ou AMP neste trainer inicial; a API suporta gradient checkpointing e
autocast externo. Seeds não garantem determinismo entre GPUs/backends.

## Comparação futura

`pixel-depth evaluate` (e a validação do trainer) usa o mesmo cálculo do
`compare.py`: média **por imagem** de `raw_*` (predição recortada em
`[--eval-min-depth, --eval-max-depth]`, padrão `[0.001, 10]`) e `median_aligned_*`
(alinhamento por mediana separado por imagem), com AbsRel, RMSE e δ₁/δ₂/δ₃.
Se as amostras tiverem `eval_depth`/`eval_valid`, a predição é reamostrada à
resolução original antes da métrica; `scripts/da3_style/prepare_nyu_da3.py` grava esses
campos em val/teste com o crop NYU. Sem eles, a métrica usa a resolução de
trabalho, e o campo `protocol` do resultado indica `working-resolution`: esses
números não são comparáveis aos de `comparison.json`. Confiança é um score
aprendido, sem garantia de calibração probabilística.

Separe treino/validação/teste por cena ou região e mantenha os mesmos splits,
resolução, normalização, dados, número de vistas, regime de câmeras, orçamento
de treino e seeds. O CLI verifica sobreposição de caminhos entre treino e
validação, mas não detecta cenas correlacionadas ou arquivos duplicados.
Compare também parâmetros, memória e tempo. O preset small aproxima a largura
DA3-Small, mas não iguala automaticamente parâmetros/FLOPs.

Comparar Pixel-Depth do zero com DA3 pré-treinado mede o sistema disponível;
isolar o efeito do backbone exige uma comparação adicional com treino e
inicialização controlados. Nenhum resultado de qualidade foi produzido aqui.

## Verificação

```bash
python -m pytest -q
```

Os testes usam tensores sintéticos pequenos: forward/backward, padding,
comunicação entre vistas, condicionamento de câmera, checkpoint round-trip,
gradient checkpointing, transferência de pesos, patches 14 e fluxo CLI de
uma atualização sintética seguida de avaliação/inferência. Não iniciam um
experimento com dados reais e não validam qualidade científica.

