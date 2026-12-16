# Experimento real no PC (RTX 3090 24 GB)

Ative sua venv no terminal de Marte e entre no diretório do projeto.
O comando a seguir executa treino e avaliação sobre NYUv2, não um smoke test:

```bash
bash scripts/comparison/treinar_local.sh treinar
```

## Protocolo v2 (substitui runs/comparacao-local-lora)

A rodada `comparacao-local-lora` usou Adafactor com lr 1e-5 para todos os
parâmetros no fine-tuning. O Adafactor do PyTorch escala cada passo pelo RMS do
próprio parâmetro; o `lora_B` (inicializado em zero) e os bias do decoder novo
praticamente não se moveram. Nos logs, o AbsRel alinhado de Pixel-Depth e
DINOv3 em fine-tuning ficou quase constante (0,326 → 0,316) e a melhor época foi
sempre a última. Além disso, o "scratch" do Pixel-Depth era um backbone 8B
aleatório e congelado + LoRA. Esses resultados não devem ser usados como
comparação de arquiteturas.

O protocolo v2 (`runs/comparacao-local-v2/`) corrige isso:

- **AdamW em todos os modelos.** Com LoRA, só ~60 M de parâmetros treinam; o
  estado do AdamW cabe na GPU.
- **Learning rate por grupo:** decoder DPT novo 1e-4 (`--head-lr`), backbone DINO
  em fine-tuning completo 1e-5 (`--finetune-lr`), LoRA 1e-4 (`--lora-lr`), com
  1 época de warmup linear e cosseno por passo de otimização.
- **scratch:** todos os modelos treinam inteiros do zero. O Pixel-Depth usa o
  preset `matched` (tamanho ViT-S, `--scratch-pixel-preset`); LoRA nunca é usado
  em scratch.
- **finetune:** pesos oficiais. DINOv2/DINOv3 atualizam todos os parâmetros;
  PixelUMM UND 8B usa backbone bf16 congelado + LoRA rank 8 / alpha 16 + decoder.
- **probe:** backbone pré-treinado congelado e só o decoder treina, **o mesmo
  regime para os três modelos**. É a medida mais direta da qualidade das features.

São 27 treinos (3 modelos × scratch/finetune/probe × seeds 42/43/44), 30 épocas.
Para um diagnóstico curto antes da matriz inteira:

```bash
SEEDS=42 INITIALIZATIONS="finetune probe" EPOCHS=10 WORK_DIR=runs/diagnostico-v2 bash scripts/comparison/treinar_local.sh treinar
```

Variáveis opcionais: `WORK_DIR`, `MANIFEST` (padrão `configs/pretrained_weights/local.json`),
`HEIGHT`, `WIDTH`, `EPOCHS`, `SEEDS`, `INITIALIZATIONS`. A resolução padrão é
224×294; 294 não é múltiplo de 16, então DINOv3/PixelUMM recebem padding (o
plano emite um aviso). `HEIGHT=336 WIDTH=448` é múltiplo de 14 e 16 e mantém
4:3, ao custo de ~2,3× mais tokens.

O relatório mostra δ₁ alinhado, parâmetros treináveis e melhor época, compara
cada modo pré-treinado com o scratch indicando quando os backbones diferem, e
avisa quando a melhor época foi a última (treino possivelmente não convergido).
Cada run.json registra o commit git e um hash das alterações não commitadas.

Para conferir o plano sem treinar:

```bash
bash scripts/comparison/treinar_local.sh plano
```

Para medir um único passo real do PixelUMM+LoRA na sua GPU antes de iniciar a
matriz inteira:

```bash
bash scripts/comparison/treinar_local.sh validar
```

Ativações, workspaces e temporários consomem memória além da estimativa de
pesos + gradientes + estado do otimizador impressa no plano. Os testes de
software são em CPU e com modelos reduzidos. Nenhum novo job é enviado à FCT por
esses scripts.

## Armazenamento

O backbone 8B é construído diretamente em bf16 para evitar a alocação inicial
FP32 de ~28 GB. O carregamento DCP pode manter outra cópia bf16 temporária em
RAM: reserve ~28 GB só para essas duas cópias, além do SO e buffers.

Os tensores congelados ficam **uma vez por fonte pré-treinada** em
`runs/<experimento>/runs/frozen-bases/` (~14 GB para o PixelUMM), compartilhados
por todas as seeds. Os arquivos best.pt/last.pt salvam somente adaptadores,
decoder e estados do otimizador. **Mova sempre o diretório `runs/` inteiro**,
não uma rodada isolada. Retomada e inferência não dependem dos arquivos
originais de pré-treino; uma rodada já avaliada é retomada sem reler os pesos, e
os SHA-256 dos pesos ficam em cache (`~/.cache/pixel-depth/sha256.json`).

Se os dados estiverem em dados_nyu/downloads/, serão reutilizados. Caso contrário,
o trainer baixa NYUv2 uma única vez para o diretório do experimento.
Pesos pré-treinados são lidos de pretrained/, sem novo download automático.
Após uma interrupção, repita o mesmo comando: ele retoma os checkpoints.
Resultados: runs/comparacao-local-v2/comparison.md, comparison.csv,
comparison.json e visuals/index.html.
