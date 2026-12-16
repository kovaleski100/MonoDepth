#!/usr/bin/env bash
# Treino de altura de vegetação (Depth2CHM) no 7_dataset: SuperDove 2024 3 m -> CHM LiDAR DGT.
# Chama train_chm.py; o protocolo está descrito no topo desse ficheiro.
#
# Mesmo protocolo para todos os backbones (só muda o que a memória obriga):
#   dados       7_dataset/v1: 128 mosaicos de treino, 27 de validação, 27 de teste (divisao.csv)
#   entrada     bandas BANDS (rgb | rgbn | todas), esticadas entre p2 e p98 do treino; ampliação x2
#   treino      recortes 224x224 (8 por mosaico e época), rotações/espelhos, L1 em metros,
#               30 épocas, AdamW, warmup 1 época + cosseno; lr 1e-4 (DPT/novos), 1e-5 (backbone)
#   seleção     menor MAE na validação (mosaicos inteiros); teste só no fim
#   dav2/dinov2/dinov3   batch 8, FP32                        ~15-20 min na RTX 3090
#   pixelumm             PixelUMM UND 8B + LoRA 8/16, batch 1 x 8 acumulado, bf16,
#                        gradient checkpointing                ~9-10 h (estimativa)
#
# Uso: bash scripts/chm/treinar_chm.sh [treinar|plano] [argumentos extras para train_chm.py]
# Variáveis: BACKBONE (dav2), BANDS (rgb), INITIALIZATION (finetune), EPOCHS (30), SEEDS (42),
#            WORK_DIR (runs/chm-7dataset), PYTHON (python)
# Rodadas com backbones ou bandas diferentes podem partilhar o mesmo WORK_DIR; resumo.md junta-as.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"
MODE="${1:-treinar}"
if [[ $# -gt 0 ]]; then shift; fi
PYTHON="${PYTHON:-python}"
WORK_DIR="${WORK_DIR:-$PROJECT_DIR/runs/chm-7dataset}"
BACKBONE="${BACKBONE:-dav2}"
read -r -a SEED_LIST <<< "${SEEDS:-42}"
if [[ "$BACKBONE" == pixelumm ]]; then
  MEMORY=(--batch-size 1 --accumulate 8 --amp bf16 --gradient-checkpointing)
else
  MEMORY=(--batch-size 8 --accumulate 1 --amp off)
fi
case "$MODE" in
  plano) EXTRA=(--dry-run --device cpu) ;;
  treinar)
    EXTRA=(--device cuda --resume)
    mkdir -p "$WORK_DIR"
    exec 9> "$WORK_DIR/.training.lock"
    flock -n 9 || { echo "Já existe um treino a escrever em $WORK_DIR" >&2; exit 2; } ;;
  *) echo 'Uso: bash scripts/chm/treinar_chm.sh [treinar|plano] [argumentos extras]' >&2; exit 2 ;;
esac
exec "$PYTHON" -u train_chm.py \
  --work-dir "$WORK_DIR" --data "$PROJECT_DIR/7_dataset/v1" \
  --backbone "$BACKBONE" --initialization "${INITIALIZATION:-finetune}" --bands "${BANDS:-rgb}" \
  --pretrained-manifest "$PROJECT_DIR/configs/pretrained_weights/local.json" \
  --upscale 2 --crop 224 --crops-per-sample 8 --epochs "${EPOCHS:-30}" \
  --lr 1e-4 --finetune-lr 1e-5 --lora-lr 1e-4 --warmup-epochs 1 --weight-decay 0.01 \
  --loss l1 --clip-grad 1.0 --workers 4 --seeds "${SEED_LIST[@]}" \
  --figures 6 --export-predictions \
  "${MEMORY[@]}" "${EXTRA[@]}" "$@"
