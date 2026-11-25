# Pacote offline para Deucalion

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
bash project/offline/setup_deucalion.sh "$PWD"
```

O script usa `pip --no-index`, wheels locais e o PyTorch já disponibilizado
pelo centro. Não copia ambientes virtuais de outra máquina. Ao iniciar outra sessão, use:

```bash
source project/offline/activate_deucalion.sh "$PWD"
```

A ativação coloca os pacotes da venv antes dos pacotes dos módulos no
`PYTHONPATH`, preservando o PyTorch/CUDA fornecido pelo centro.

## Conferir arquivos e validar GPU

Com os módulos e a venv ativos:

```bash
python project/offline/verify_bundle.py --bundle "$PWD" --hashes
sbatch project/offline/validate_deucalion.sbatch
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
python -m pixel_depth.compare \
  --work-dir "$PWD/experiments/adafactor-matrix" \
  --labeled-mat "$PWD/nyuv2/downloads/nyu_depth_v2_labeled.mat" \
  --splits-mat "$PWD/nyuv2/downloads/splits.mat" \
  --pretrained-manifest "$PWD/project/configs/pretrained.offline.json" \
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
python project/offline/register_dinov3.py --bundle "$PWD" \
  --checkpoint "$PWD/pretrained/dinov3_vits16.pth"
python project/offline/verify_bundle.py --bundle "$PWD" --hashes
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
em `validation/deucalion-2237114/` no projeto.


## DINOv3 acrescentado em 18/11/2026

O ViT-S/16 LVD-1689M oficial foi registrado com SHA-256
`08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`.
O bundle contém agora 162 assets, sem checkpoints pendentes.
O job `2246622` validou dois passos CUDA/bf16 com esses pesos reais,
gradientes finitos e recarga de checkpoint/otimizador na A100 de 80 GB.
Nenhum experimento completo foi iniciado. O validador agora reconhece o
DINOv3 real automaticamente quando seu checkpoint Small está disponível.
