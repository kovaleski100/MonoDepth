# DINOv2, DINOv3 e Pixel-Depth: do zero e fine-tuning

A comparação agora tem duas inicializações por arquitetura: `scratch` e
`finetune`. O padrão seleciona `dinov2 pixel_depth dinov3` e ambas as
inicializações. O antigo encoder DA3 continua disponível como `--models da3
pixel_depth --initializations scratch`, inclusive para retomar experimentos
anteriores. DINOv2 oficial é uma arquitetura separada do encoder DA3; não
renomeamos os resultados antigos como se fossem DINOv2.

O split NYUv2, as seeds, as imagens de entrada, a loss, os passos por época e a
seleção por AbsRel bruto na validação são comuns. O teste permanece reservado.
Cada rodada começa com um otimizador e scheduler novos; fine-tuning não importa o
estado do otimizador do pré-treino e ajusta todos os parâmetros treináveis.
Por padrão, scratch usa `--lr 1e-4` e fine-tuning `--finetune-lr 1e-5`.
Os tempos reportados excluem o custo do pré-treino original.

| Arquitetura | Do zero | Fine-tuning |
| --- | --- | --- |
| DINOv2 Small/Large | Encoder oficial ViT-S/14 ou ViT-L/14 + DPT novo | Encoder LVD-142M + DPT novo |
| DINOv3 Small/Large | Encoder oficial ViT-S/16 ou ViT-L/16 + DPT novo | Encoder LVD-1689M + DPT novo |
| Pixel-Depth `matched` | UND escalado + DPT novo | Exige checkpoint RGB com configuração exatamente compatível |
| Pixel-Depth `pixelumm_8b` | UND com dimensões Qwen3-8B + DPT novo | Transfere a branch UND de imagens do PixelUMM S8-F22-R05 + DPT novo |

`--pixel-depth-preset pixelumm_8b` vale **nas duas inicializações**, mantendo a
arquitetura constante ao medir o efeito do pré-treino. O checkpoint oficial
PixelUMM não cabe em Small ou Large. Seu preset usa largura 4096, 36 blocos,
32 cabeças Q / 8 KV, head_dim 128, MLP 12288 e patches 16.
Isso exige memória e armazenamento muito maiores que os modelos Small.

A transferência usa a projeção de patches RGB, todos os blocos UND e a RMSNorm
final. Mantém patches em ordem H/W/C, GQA, Q/K norms T/HW, RoPE espacial e
converte RGB normalizado ImageNet para a faixa [-1,1] esperada pelo PixelUMM.
Não inclui token de câmera, branches GEN, vocabulário ou cabeças de linguagem.
As quatro saídas UND alimentam um DPT novo para profundidade. Portanto, o nome
correto é **Pixel-Depth com transferência UND do PixelUMM**, uma adaptação para
profundidade, e não uma execução do PixelUMM multimodal completo.

Os modelos recebem as mesmas dimensões RGB; cada um aplica padding à direita
embaixo para o próprio patch size e corta a saída ao tamanho original. Não há
redimensionamento dos pesos de patch 14 para 16. DPTs de modelos `matched`
começam com pesos idênticos para a mesma seed. No preset 8B a largura do
encoder/decoder muda, portanto os pesos do DPT não são iguais aos dos DINO Small.
`tiny` é somente diagnóstico, sem checkpoint oficial pré-treinado.

## Preparar os pesos

Instale PyTorch/CUDA compatível com o servidor e depois:

```bash
python -m pip install -e '.[comparison]'
python scripts/comparison/download_pretrained.py --model dinov2 --size small --output pretrained
python scripts/comparison/download_pretrained.py --model dinov3 --size small --output pretrained \
  --url 'URL_AUTORIZADA_DA_META'
python scripts/comparison/download_pretrained.py --model pixelumm --output pretrained
```

Os pesos [DINOv3](https://github.com/facebookresearch/dinov3#pretrained-models)
precisam ser obtidos com acesso autorizado da Meta. O downloader não solicita
acesso nem substitui os pesos por inicialização aleatória. Para Large, use
`--size large` nos downloads DINOv2/DINOv3 e ajuste os caminhos no manifesto.
O preset DINOv3 desta comparação é LVD-1689M; não aceita silenciosamente o
checkpoint SAT-493M, que pode ter normalizações diferentes.

O [PixelUMM oficial](https://github.com/nv-tlabs/PixelUMM/blob/main/CHECKPOINT.md)
é baixado do snapshot `4bb3ce9a112e7e1c7d375b1c5bd64f54d259ecc8`, preservando
`__SAVE_COMPLETE`, `model/.metadata` e os shards `.distcp`. O downloader exige
65 GiB livres para esse download. O treino reserva um orçamento calculado a partir dos parâmetros e do otimizador,
**por rodada e seed** para os checkpoints do preset 8B; RAM/VRAM e arquivos
temporários também precisam caber. O trainer atual usa um dispositivo por
rodada; não oferece FSDP, LoRA ou particionamento automático entre GPUs.

Para o adaptador UND não são necessários os pesos de linguagem Qwen separados,
o tokenizer nem as dependências de geração/FlashAttention do projeto multimodal.
Shards DCP são lidos parcialmente para transferir somente os tensores UND.
Também são aceitos `model.safetensors` completo e state_dicts `.pt`/`.pth`.

Edite `configs/pretrained_weights/example.json` ou copie para um novo manifesto. Os
caminhos relativos são resolvidos em relação ao JSON. Cada fonte registra
`path`, `scope`, `source` e `pretraining_data`. Os escopos disponíveis são
`encoder` (DINO), `backbone`, `model` completo e `pixelumm_und` oficial.

O carregamento exige todos os tensores do escopo com nomes e shapes exatos,
sem carregamento parcial acidental. Origem, corpus declarado e SHA-256 dos
arquivos são salvos no plano e na assinatura dos checkpoints. Alterar os
pesos/configuração impede retomar uma rodada incompatível. Verifique que os
dados de pré-treino não expõem os testes/validação locais; o hash identifica o
arquivo, mas não comprova a ausência de contaminação do corpus original.

## Executar a matriz

Confira o plano sem baixar dados ou iniciar treinos:

```bash
python train.py --work-dir /dados/nyu-pretreino --device cpu \
  --models dinov2 pixel_depth dinov3 --initializations scratch finetune \
  --pixel-depth-preset pixelumm_8b \
  --pretrained-manifest configs/pretrained_weights/example.json --dry-run
```

Depois de disponibilizar os pesos e uma GPU com memória suficiente:

```bash
python train.py --work-dir /dados/nyu-pretreino --device cuda \
  --models dinov2 pixel_depth dinov3 --initializations scratch finetune \
  --pixel-depth-preset pixelumm_8b \
  --pretrained-manifest configs/pretrained_weights/example.json \
  --size small --epochs 30 --batch-size 1 --accumulate 8 \
  --gradient-checkpointing --seeds 42 43 44 --amp bf16
```

São seis rodadas por seed, sequenciais. Para testar os DINO primeiro, use
`--models dinov2 dinov3`. Para somente scratch dos três modelos menores, use
`--initializations scratch` e mantenha `--pixel-depth-preset matched`.
`--prepare-only` prepara só dados; `--dry-run` mostra somente o plano e não
valida arquivos de pesos. Fontes obrigatórias e integridade são verificadas
antes do download do dataset no modo de treino.

Os diretórios legados `runs/<modelo>-seed42/` continuam para scratch.
Fine-tuning usa `runs/<modelo>-finetune-seed42/`, com `best.pt`, `last.pt`,
`run.json`, `metrics.jsonl` e `test.json` próprios. `--resume` retoma as duas
modalidades sem misturá-las. O checkpoint final contém os pesos completos e
pode ser usado em inferência sem os arquivos originais de pré-treino.

`comparison.csv`, `comparison.json` e `comparison.md` separam as métricas por
inicialização e calculam também a mudança de AbsRel entre fine-tuning e scratch
por modelo/seed. As galerias têm colunas para todos os modelos selecionados e
os mesmos exemplos/limites de cores nas duas inicializações.

```bash
python train.py --work-dir /dados/nyu-pretreino --device cuda \
  --models dinov2 pixel_depth dinov3 --initializations scratch finetune \
  --visuals-only --seeds 42 43 44
```

## Validação do código

A suíte inclui forward/backward dos encoders oficiais, igualdade de DPTs nos
presets matched, seis treinos curtos com checkpoints **sintéticos**, retomada,
inferência independente do arquivo fonte, relatórios e galeria com ambas as
inicializações. Testa também o mapeamento UND do PixelUMM, sua normalização e
a leitura parcial de um checkpoint DCP sintético. Esses testes verificam o
fluxo de software; não são resultados de qualidade com pesos oficiais.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests
```


## Preparação para a FCT e validação curta

A validação executada está em `reports/VALIDACAO_FCT.json`: 29 testes, seis fluxos
Small com entrada 224×294, dois passos de otimização por fluxo, recarga de
checkpoints e do estado do otimizador. Os pesos DINOv2 LVD-142M foram usados
na rodada correspondente. DINOv3/Pixel-Depth usam fontes sintéticas no teste de
fine-tuning quando os pesos oficiais não estão disponíveis. Os testes também
cobrem leitura DCP e safetensors. Isso valida software em CPU, não prova
compatibilidade CUDA nem qualidade científica dos modelos.

Foram corrigidos o empacotamento dos encoders, o cálculo de recursos sem
alocar o modelo de 8B e a retomada após mover as fontes de pré-treino para
outro diretório. As fontes e licenças DINO agora acompanham também o wheel.
A inicialização do encoder DA3 calcula a tabela de drop-path em CPU para
permitir inspeção de shapes em `meta`; os valores numéricos não mudam.

**Uma GPU de 80 GB não comporta o PixelUMM UND em AdamW float32 neste
trainer.** O modelo adaptado tem 6.987.643.073 parâmetros. O limite inferior
estimado é 104,12 GiB para pesos + gradientes + estados AdamW, sem ativações.
AMP reduz ativações, mas mantém esses parâmetros/estados em float32.

Foi acrescentado `--optimizer adafactor`, usando o otimizador do PyTorch,
sem foreach. O limite inferior correspondente é aproximadamente 52,23 GiB;
a memória real ainda inclui ativações, buffers e temporários. Não é uma
medição na placa de 80 GB. É uma mudança de otimização: use **Adafactor em
todos os modelos e nas duas inicializações**, com um novo diretório de
experimento. Não misture essas métricas com rodadas AdamW. O otimizador entra
na assinatura e não pode mudar durante a retomada. A semântica da taxa de
aprendizado do Adafactor difere da do AdamW; os valores devem ser avaliados
na validação, sem seleção no conjunto de teste.

Na FCT, instale primeiro a build CUDA de PyTorch compatível com o ambiente
fornecido pelo centro. Em seguida, na raiz do projeto:

```bash
python -m pip install -e '.[comparison,validation]'
python -m pip check
python scripts/comparison/validate_setup.py \
  --output /CAMINHO_COM_ESPACO/validacao-fct \
  --device cuda --amp bf16 --optimizer adafactor --run-tests
```

Esse comando não baixa dados nem os pesos de 61 GB, não treina o modelo 8B e
não executa epochs completas de NYUv2. Executa somente diagnósticos Small.
O caminho do relatório não pode ser reutilizado sem escolher outro diretório.
Leia `validation.json`: fontes sintéticas são identificadas explicitamente.
O teste CUDA deve ser executado no nó com GPU, não no nó de login.

Para o experimento completo de 80 GB, mantenha as opções da matriz acima,
acrescentando **`--optimizer adafactor`**, `--batch-size 1`,
`--gradient-checkpointing` e `--amp bf16`. O programa verifica o limite
inferior de VRAM antes de baixar os dados, calcula o orçamento de disco com
espaço para a gravação atômica dos checkpoints e recusa uma configuração que
já exceda a VRAM livre antes das ativações. Isso não substitui a primeira
verificação real do modelo 8B na GPU da FCT.

`deucalion/requirements-fct-validated.txt` registra as dependências diretas usadas nos
testes de CPU, sem fixar uma build CPU de PyTorch. Pesos, datasets, caches e
saídas devem ficar no filesystem de trabalho/scratch disponível na FCT.
Não copie a `.venv` de Marte para o outro servidor.
