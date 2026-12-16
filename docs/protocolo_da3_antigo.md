# Protocolo antigo: encoder DA3 vs Pixel-Depth (só treino do zero)

> Protocolo **legado**, mantido para reproduzir/retomar experimentos antigos.
> Compara apenas dois modelos, ambos treinados do zero e só com profundidade.
> O protocolo atual (DINOv2 / DINOv3 / PixelUMM, scratch / finetune / probe)
> está em [comparacao_backbones.md](comparacao_backbones.md).
>
> O padrão atual do script compara DINOv2 / Pixel-Depth / DINOv3; por isso todos os
> comandos abaixo incluem `--models da3 pixel_depth --initializations scratch`, que seleciona este protocolo antigo.


O novo script executa o experimento completo, **sequencialmente**: baixa NYUv2,
cria a validação, treina DA3 monocular, treina Pixel-Depth monocular, seleciona o
melhor checkpoint de cada um pela validação e avalia ambos no teste reservado.
Ele só inicia downloads/treinos quando você o executar.

Dentro da subpasta `pixel-depth`, com seu ambiente ativado:

```bash
python -m pip install --no-cache-dir -e '.[comparison]'

# Primeiro inspecione a configuração, sem baixar ou treinar:
bash scripts/comparison/compare_nyu.sh --models da3 pixel_depth --initializations scratch \
  --work-dir /disco/com-espaco/pixel-depth-nyu --dry-run

# Executa 6 treinos (2 arquiteturas × seeds 42, 43 e 44) e exporta a galeria:
bash scripts/comparison/compare_nyu.sh \
  --models da3 pixel_depth --initializations scratch \
  --work-dir /disco/com-espaco/pixel-depth-nyu \
  --device cuda --epochs 30 --batch-size 2 --accumulate 4 \
  --gradient-checkpointing
```

Substitua `/disco/com-espaco/...` por um caminho real. Não precisa reinstalar o
DA3 original. O extra `comparison` adiciona apenas `h5py` e `scipy` às dependências
do Pixel-Depth; o PyTorch para sua GPU deve já estar corretamente instalado.
O script usa o Python do ambiente ativado e pode ser chamado de qualquer pasta.
O script chama `python train.py` na raiz do projeto.

## O que está sendo comparado

| Item | DA3 monocular | Pixel-Depth monocular |
| --- | --- | --- |
| Inicialização | Do zero | Do zero |
| Encoder | Código ViT/DINOv2 do DA3 | Seus blocos UND: RMSNorm, GQA, MRoPE, SwiGLU |
| Patches | 14 | 14 |
| Preset padrão | ViT-S: largura 384, 12 blocos, 6 cabeças | Largura 384, 12 blocos, 6 cabeças Q / 3 KV |
| Features intermediárias | Blocos 5, 7, 9, 11 | Blocos 5, 7, 9, 11 |
| Decoder | DPT depth-only (protocolo legado) | DPT depth-only (protocolo legado) |
| Otimização | AdamW + cosine + clipping | Idêntica |
| Loss | Log-depth, peso SI=0.5 | Idêntica |
| Atenção entre vistas/câmeras | Desativada | Desativada |

**É uma ablação monocular controlada, não uma reprodução do pré-treinamento
completo do artigo DA3 nem uma comparação multivista.** O baseline Small é uma
adaptação monocular escalada do encoder original, não um checkpoint oficial
chamado DA3-Mono-Small. `--size large` usa os parâmetros do encoder
DA3-Mono-Large: largura 1024, 24 blocos, 16 cabeças, saídas 4/11/17/23. O head
de sky é desativado em ambos por não haver supervisão de céu neste experimento.
O número de parâmetros/FLOPs não é forçado a ser igual; os parâmetros reais
são registrados. `--size tiny` existe somente para verificar o fluxo rapidamente.

Para comparar as branches completas depth+ray+teacher, não use `compare_nyu.sh`:
ele permanece deliberadamente depth-only. Use os manifests NPZ com câmeras e
pseudo-labels `teacher_depth` no comando `pixel-depth train --full-da3`, com o
mesmo protocolo e os mesmos alvos para os dois modelos.

Os arquivos do encoder estão em `pixel_depth/third_party/da3_encoder`, com os avisos
originais de licença. `pixel_depth/third_party/da3_encoder/PROVENANCE.json` registra os hashes das
fontes. As adaptações são imports locais, logger padrão e a constante de seleção
de referência; os cálculos do encoder original foram preservados. A seleção de
referência não é utilizada no modo monocular. O checkpointing é aplicado por
um wrapper no experimento, sem editar o fonte original.

## Dataset e protocolo

Usa o [NYUv2 rotulado oficial](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html):
1.449 pares RGB/profundidade, arquivo MAT de aproximadamente 3 GB. O download
vai direto ao diretório escolhido, sem duplicação em cache pip ou conversão em
milhares de NPZs. Arquivos `.part` permitem retomar downloads se o servidor
suportar HTTP Range; se ignorar Range, o script reinicia o arquivo corretamente.
Um arquivo MAT oficial local pode ser reutilizado com `--labeled-mat /dados/nyu.mat`.

Os [splits distribuídos pelo BTS](https://github.com/cleinc/bts/blob/master/utils/splits.mat)
separam 795 imagens de treino e 654 de teste. A URL, estrutura e SHA256 do arquivo
de splits foram verificados. O script retira cerca de 10% **das cenas de treino**
para validação e verifica ausência de cenas compartilhadas entre as partições.
A quantidade final de imagens de treino/validação depende do tamanho das cenas.
O teste permanece reservado; nunca seleciona checkpoints. `--split-seed` controla
essa divisão, independentemente das seeds dos modelos.

Os dados HDF5 são lidos sob demanda por amostra, sem carregar todo o dataset na
RAM. Imagens são redimensionadas para 224×294 e recebem a mesma normalização
ImageNet nos dois modelos. Não há augmentations diferentes entre arquiteturas.
Profundidade é em metros, com supervisão dentro da região válida. No treino,
profundidade/máscara são redimensionadas com nearest. Na avaliação, a predição
é reamostrada à resolução original 480×640, usando crop `y=45:471, x=41:601` e
profundidades válidas entre 0.001 e 10 m. Reporta média por imagem de:

- `raw_abs_rel`, `raw_rmse`, `raw_delta1`: escala bruta, com clipping [0.001,10].
- `median_aligned_*`: alinhamento por mediana feito separadamente por imagem,
  usando a profundidade de referência, seguido do mesmo clipping.

O alinhamento usa o ground truth apenas para calcular a métrica relativa, sem
alterar os checkpoints. A seleção usa **AbsRel bruto na validação**. A resolução
reduzida e este orçamento de treino são escolhas do experimento; os números
não devem ser apresentados como reprodução dos resultados publicados do DA3.
NYUv2 rotulado é pequeno: uma derrota ou vitória aqui não estabelece superioridade
universal da arquitetura nem substitui avaliação multivista posterior.

## Espaço, memória e retomada

O script verifica espaço antes de começar: para Small, reserva aproximadamente
3 GB de download mais 2 GiB por seed para checkpoints (6 GiB nas três seeds
padrão); Large exige uma reserva de 20 GiB por seed para checkpoints, além dos dados. Instalação do PyTorch/CUDA e cache pip usam
espaço adicional. O número exato depende dos modelos e do sistema de arquivos.
Small é o padrão; Large custa muito mais memória/tempo.

O batch efetivo padrão é 8: `batch-size=2 × accumulate=4`. Para pouca VRAM, use
`--batch-size 1 --accumulate 8 --gradient-checkpointing`. Opcionalmente:
`--amp bf16` em GPU compatível ou `--amp fp16`; o padrão é FP32. Ambos recebem o
mesmo regime de precisão. Não altera automaticamente a configuração se faltar
memória. Os tempos incluem carregamento dos dados e podem sofrer efeito de
cache/sistema; a memória registrada é o pico alocado pelo PyTorch, não o total
reservado no dispositivo.

Para retomar após interrupção, repita **o mesmo comando** acrescentando `--resume`.
Este pipeline de comparação salva otimizador, scheduler, scaler, RNG e época em
`last.pt`. Retoma da próxima época concluída, refazendo uma época incompleta.
Arquiteturas que já têm `test.json` são reutilizadas. Não altera silenciosamente
hiperparâmetros de uma experiência existente: use outro `--work-dir` para mudar
épocas, resolução, batch, LR ou configuração do modelo.

Para só baixar e preparar: `--prepare-only`. O padrão agora é `--seeds 42 43 44`:
seis treinos, dois por seed, mantendo a mesma divisão de dados. Use `--seeds 42`
para executar apenas dois treinos. Não é necessário alterar os arquivos de
configuração. A retomada continua compatível com os checkpoints anteriores.

## Resultados gerados

```text
work-dir/
  downloads/nyu_depth_v2_labeled.mat
  downloads/splits.mat
  split.json
  plan.json
  runs/da3-seed42/{run.json,metrics.jsonl,last.pt,best.pt,test.json}
  runs/pixel_depth-seed42/{run.json,metrics.jsonl,last.pt,best.pt,test.json}
  comparison.csv
  comparison.json
  comparison.md
  visuals/index.html
  visuals/manifest.json
  visuals/seed42/sample_XXXX.png
  visuals/seed43/sample_XXXX.png
  visuals/seed44/sample_XXXX.png
```

`comparison.csv` contém uma linha por arquitetura/seed. `comparison.json` inclui
médias e desvios entre seeds, além da melhoria percentual do Pixel-Depth em
AbsRel bruto (positivo significa menor erro). Também registra parâmetros,
passos de otimizador, tempo de treino/teste e pico de memória CUDA.

Os checkpoints de comparação usam formato próprio para identificar o backbone;
carregue-os assim, em vez de `PixelDepth.load`:

```python
from pixel_depth.comparison.backbones import load_comparison_checkpoint
model = load_comparison_checkpoint('/dados/experimento/runs/da3-seed42/best.pt', 'cuda')
```

Nenhum download de 3 GB nem treinamento real foi executado durante a implementação.
Os testes do pipeline usam um MAT sintético pequeno com o layout original.


## Reaproveitar a seed 42 e adicionar as outras

Depois de atualizar esta pasta no servidor e instalar o extra atualizado:

```bash
cd ~/Pixel-depth/pixel-depth
source .venv/bin/activate
python -m pip install --no-cache-dir -e '.[comparison]'

bash scripts/comparison/compare_nyu.sh \
  --models da3 pixel_depth --initializations scratch \
  --work-dir ~/dados/comparacao-pixel-depth \
  --device cuda --epochs 30 --gradient-checkpointing \
  --seeds 42 43 44 --resume
```

Preserve os mesmos argumentos do primeiro treino (incluindo batch, precisão,
resolução e taxa de aprendizado, se foram alterados). `--resume` aproveita os
`test.json` concluídos da seed 42 e executa apenas as rodadas que faltam.
O relatório final contém as três seeds; positivo na melhoria percentual em
AbsRel significa vantagem do Pixel-Depth. `comparison.md` traz uma tabela de
média ± desvio padrão amostral, e `comparison.json` também registra a diferença
pareada por seed. Isso não constitui um teste de significância estatística.

## Inspeção visual sem treinar novamente

Para visualizar somente os dois checkpoints que você já treinou:

```bash
bash scripts/comparison/compare_nyu.sh \
  --models da3 pixel_depth --initializations scratch \
  --work-dir ~/dados/comparacao-pixel-depth \
  --device cuda --seeds 42 --visuals-only --visual-samples 8
```

A exportação usa os melhores checkpoints segundo a validação, lê a resolução
de entrada salva nos checkpoints e **não executa nenhum passo de treino**.
Se você mudou a divisão de validação originalmente, repita também os argumentos
`--split-seed` e `--val-fraction` originais. O modo visual não sobrescreve o plano
de treinamento: escreve `visual_plan.json`.

Abra `~/dados/comparacao-pixel-depth/visuals/index.html` no navegador após copiar
os resultados para sua máquina. Cada PNG mostra:

- RGB original, profundidade real, predição DA3 e predição Pixel-Depth.
- Máscara válida e erro absoluto de cada arquitetura.
- A seed, o índice da amostra e as épocas dos checkpoints selecionados.

Os exemplos são sorteados deterministicamente do teste usando `--split-seed`,
com os mesmos índices para todas as seeds, sem selecionar melhores ou piores
casos pelo desempenho. A escala de profundidade é fixa em **0–10 m**, e a de
erro em **0–2 m**, com saturação acima desse limite. Pixels inválidos aparecem
pretos; não há ajuste de escala por imagem ou alinhamento por mediana.
As predições usam o regime AMP salvo quando executadas em CUDA, ou FP32 em CPU.
`manifest.json` registra os exemplos e o AbsRel individual. Os números da galeria
não substituem as métricas calculadas em todo o teste.

A exportação acontece automaticamente depois dos treinos; use
`--visual-samples 0` para desativá-la. Um modelo de cada vez ocupa a GPU durante
a geração. A galeria não é um critério adicional de seleção de checkpoint e
não deve ser usada para ajustar hiperparâmetros a partir do teste.
