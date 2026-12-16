# Pacote offline para Deucalion

> Os scripts deste guia estão em `deucalion/` (antes chamada `offline/`).
> Uma cópia do projeto enviada ao cluster antes da reorganização de 03/12/2026 ainda
> usa os nomes antigos (`project/offline/`, `scripts/validate_setup.py`,
> `python -m pixel_depth.compare`, `configs/pretrained.offline.json`) até ser sincronizada de novo.
> Na versão atual, o experimento é executado com `python project/train.py` e avaliado com `project/test.py`.

Ambiente inspecionado: Rocky Linux 8.5, x86_64/glibc 2.28, Python 3.12.3,
PyTorch 2.7.1/CUDA 12.6. O módulo Clang adicional é necessário para fornecer
`libomp.so`; sem ele, o import de PyTorch falhou na inspeção.

O bundle fica em `/projects/F202606500CPCAA1/pixel-depth-offline`.
A home do usuário tem quota de 20 GB e não deve receber os pesos grandes.

Estrutura:

- `project/`: código, encoders e licenças, testes e estes scripts.
- `wheelhouse/`: wheels CPython 3.12/x86_64 compatíveis com glibc 2.28.
- `pretrained/`: DINOv2, DINOv3 quando autorizado e PixelUMM F22 completo.
- `nyuv2/downloads/`: arquivo MAT oficial e splits.
- `ASSETS.json`: tamanho e SHA-256 dos assets disponíveis.
- `provenance/`: revisão publicada e verificação do schema PixelUMM real.

A revisão PixelUMM originalmente citada no README upstream retornou 404.
A revisão pública verificada usada neste bundle é
`4bb3ce9a112e7e1c7d375b1c5bd64f54d259ecc8`.
São 130 arquivos / 30.413.006.464 bytes (~30,4 GB) para F22, sem F18/F19.
Os 471 tensores exigidos pela transferência UND correspondem ao schema real.
O código contém somente o adaptador UND de imagens; não requer tokenizer
Qwen, branches de geração, FlashAttention ou pesos Qwen separados.

## Instalar sem internet

```bash
cd /projects/F202606500CPCAA1/pixel-depth-offline
bash project/deucalion/setup_deucalion.sh "$PWD"
```

O script usa `pip --no-index`, wheels locais e o PyTorch já disponibilizado
pelo centro. Não copia ambientes virtuais de outra máquina. Ao iniciar outra sessão, use:

```bash
source project/deucalion/activate_deucalion.sh "$PWD"
```

A ativação coloca os pacotes da venv antes dos pacotes dos módulos no
`PYTHONPATH`, preservando o PyTorch/CUDA fornecido pelo centro.

## Conferir arquivos e validar GPU

Com os módulos e a venv ativos:

```bash
python project/deucalion/verify_bundle.py --bundle "$PWD" --hashes
sbatch project/deucalion/validate_deucalion.sbatch
```

Enquanto o DINOv3 não for autorizado/baixado, pode conferir os demais arquivos
com `--allow-missing-dinov3`. O relatório continuará indicando
`complete_matrix_ready: false`. Não confunda o smoke test de fontes sintéticas
com a disponibilidade dos checkpoints oficiais.

A validação Slurm é limitada a 15 minutos, uma GPU de `dev-a100-80`, e não
inicia os experimentos completos. Os resultados são salvos em
`validation-gpu-<jobid>/validation.json`. O arquivo `pixel-depth-check-<jobid>.log`
fica no diretório usado para submeter o job.

## Executar o experimento sem rede

Depois de todos os pesos estarem presentes e a validação GPU passar:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python project/train.py \
  --work-dir "$PWD/experiments/adafactor-matrix" \
  --labeled-mat "$PWD/nyuv2/downloads/nyu_depth_v2_labeled.mat" \
  --splits-mat "$PWD/nyuv2/downloads/splits.mat" \
  --pretrained-manifest "$PWD/project/configs/pretrained_weights/offline.json" \
  --offline --device cuda --models dinov2 pixel_depth dinov3 \
  --initializations scratch finetune --pixel-depth-preset pixelumm_8b \
  --optimizer adafactor --amp bf16 --gradient-checkpointing \
  --size small --epochs 30 --batch-size 1 --accumulate 8 --seeds 42 43 44
```

Execute esse comando dentro de um job GPU alocado, nunca no login node.
`--offline` recusa arquivos locais ausentes antes de tentar baixar o dataset.
Os caminhos relativos do manifesto são resolvidos contra a pasta do JSON,
permitindo mover o bundle. Os pesos DINOv3 continuam dependendo da aprovação
individual dos termos da Meta; o bundle não contorna esse requisito.


## Acrescentar DINOv3 após a aprovação da Meta

Baixe o ViT-S/16 LVD-1689M em uma máquina com internet usando a URL autorizada.
Copie `dinov3_vits16.pth` para `pretrained/` no bundle e registre o arquivo:

```bash
python project/deucalion/register_dinov3.py --bundle "$PWD" \
  --checkpoint "$PWD/pretrained/dinov3_vits16.pth"
python project/deucalion/verify_bundle.py --bundle "$PWD" --hashes
```

O registro valida os nomes e shapes contra o encoder oficial Small e atualiza
o SHA-256 do manifesto. A aprovação e os termos da Meta são individuais;
nenhuma URL assinada ou credencial é gravada no bundle.


## Validação executada em 16/11/2026

O job `2237114` foi executado no Deucalion em uma NVIDIA A100-SXM4-80GB:
30 testes passaram, os seis fluxos Small passaram em CUDA/bf16 e o carregamento
real de 471 tensores UND foi validado com um passo de otimização do PixelUMM.
O passo 8B usou Adafactor, batch 1, entrada 224×294 e gradient checkpointing.
Pico: 52,63 GiB alocados / 60,20 GiB reservados. Não é um benchmark científico,
um treino completo ou garantia de memória para resoluções/batches maiores.

Os 161 arquivos de assets disponíveis passaram na verificação SHA-256 no nó
alocado. O DINOv3 ainda está ausente e depende da aprovação individual da Meta.
Os relatórios originais estão em `validation-gpu-2237114/` na raiz do bundle e
em `reports/validation/deucalion-2237114/` no projeto.


## DINOv3 acrescentado em 18/11/2026

O ViT-S/16 LVD-1689M oficial foi registrado com SHA-256
`08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`.
O bundle contém agora 162 assets, sem checkpoints pendentes.
O job `2246622` validou dois passos CUDA/bf16 com esses pesos reais,
gradientes finitos e recarga de checkpoint/otimizador na A100 de 80 GB.
Nenhum experimento completo foi iniciado. O validador agora reconhece o
DINOv3 real automaticamente quando seu checkpoint Small está disponível.


## Treino CHM (7_dataset) na A100 de 80 GB

`train_chm.py` treina a altura de vegetação a partir do SuperDove. Precisa de três
coisas que o bundle de novembro ainda não tem.

1. **Código atualizado:** sincronizar `project/` com o repositório. Precisa de `train_chm.py`,
   `pixel_depth/chm/` e `deucalion/treinar_chm.sbatch`.
2. **Dados:** copiar `7_dataset/v1/` (~324 MB) para `project/7_dataset/v1/`.
3. **Pacotes:** copiar as 14 wheels de `deucalion/wheelhouse-chm/` (~119 MB, não vão para o git)
   para `wheelhouse/` do bundle e reinstalar:

   ```bash
   cd /projects/F202606500CPCAA1/pixel-depth-offline
   cp project/deucalion/wheelhouse-chm/*.whl wheelhouse/
   bash project/deucalion/setup_deucalion.sh "$PWD"
   ```

   `tifffile`, `imagecodecs` e `matplotlib` estão fixados em versões que ainda aceitam
   numpy 1.26. Foram conferidas com numpy 1.26.4 em 16/12/2026: os 910 rasters do v1 são
   lidos byte a byte iguais aos lidos com numpy 2, a escrita GeoTIFF mantém a
   georreferência e as figuras são geradas.

Teste curto (1 época, 128 recortes, pasta própria), na partição de desenvolvimento:

```bash
EXTRA="--epochs 1 --crops-per-sample 1" WORK_DIR="$PWD/experiments/chm-teste" \
  sbatch --partition=dev-a100-80 --time=01:00:00 project/deucalion/treinar_chm.sbatch
```

O log `chm-treino-<jobid>.log` mostra o tempo de cada época (`training_seconds`). O pico de memória
da GPU fica em `peak_cuda_allocated_bytes`, no `test.json` da rodada.
Se correr bem, o treino completo (30 épocas, PixelUMM 8B + LoRA, batch 8) é:

```bash
sbatch project/deucalion/treinar_chm.sbatch
BANDS=todas sbatch project/deucalion/treinar_chm.sbatch    # 8 bandas
```

Notas:

- **Lote efetivo:** na A100 o PixelUMM usa batch 8 num só passo (`BATCH_SIZE`/`ACCUMULATE` mudam isto).
  Na RTX 3090 usa batch 1 × 8 acumulado. O lote efetivo é 8 nos dois casos, mas a assinatura do run
  muda, por isso um não retoma o outro.
- **Retoma:** se o job acabar pelo limite de 24 h, submeter o mesmo comando continua do último `last.pt`.
- **Partição:** `normal-a100-80` é o nome esperado da partição de produção. Confirmar com `sinfo -s` e,
  se for outro, passar `sbatch --partition=<nome>`.
- **Disco:** os resultados ficam em `experiments/chm-7dataset/`. A primeira rodada PixelUMM grava em
  `frozen-bases/` uma cópia de ~14 GB do backbone congelado, partilhada pelas rodadas seguintes.
- **Memória:** a validação de 16/11 (job `2237114`, 52,6 GiB) treinava o 8B inteiro com Adafactor.
  O CHM treina só LoRA + DPT. Na RTX 3090, com batch 1 e 448 px, o pico foi 14,75 GiB.
  O teste curto confirma quanto ocupa o batch 8.
