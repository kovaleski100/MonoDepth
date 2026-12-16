#!/usr/bin/env bash
# Actual local experiment: no SSH, no Slurm, no cluster modules.
#
# Protocolo v2 (corrige a rodada comparacao-local-lora):
#   - AdamW em todos os modelos (Adafactor quase não movia LoRA/decoder com lr 1e-5);
#   - lr por grupo: decoder novo 1e-4, backbone DINO 1e-5, LoRA 1e-4, com warmup;
#   - scratch do Pixel-Depth é o preset matched treinado inteiro (sem LoRA em backbone aleatório);
#   - probe: backbone pré-treinado congelado para TODOS os modelos (regime comum).
# Variáveis opcionais: WORK_DIR, MANIFEST, HEIGHT, WIDTH, EPOCHS, SEEDS, INITIALIZATIONS,
# BACKBONE (dinov2 | dinov3 | pixelumm | dav2 | todos; padrão todos; dav2 = pesos do Depth Anything V2).
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"
MODE="${1:-treinar}"
if [[ $# -gt 0 ]]; then shift; fi
WORK_DIR="${WORK_DIR:-$PROJECT_DIR/runs/comparacao-local-v2}"
MANIFEST="${MANIFEST:-$PROJECT_DIR/configs/pretrained_weights/local.json}"
# 224x294 mantém a rodada anterior; 294 não é múltiplo de 16 (DINOv3/PixelUMM recebem padding).
# 336x448 é múltiplo de 14 e 16 e mantém 4:3, mas custa ~2,3x mais tokens.
HEIGHT="${HEIGHT:-224}"
WIDTH="${WIDTH:-294}"
EPOCHS="${EPOCHS:-30}"
read -r -a SEED_LIST <<< "${SEEDS:-42 43 44}"
read -r -a INIT_LIST <<< "${INITIALIZATIONS:-scratch finetune probe}"
BACKBONE="${BACKBONE:-todos}"
case "$MODE" in
  validar)
    exec python scripts/comparison/validate_pixelumm_8b.py \
      --checkpoint "$PROJECT_DIR/pretrained/S8-F22-R05" \
      --output "$PROJECT_DIR/runs/validacao-pixelumm-lora-$(date +%Y%m%d-%H%M%S).json" \
      --lora-rank 8 --lora-alpha 16 --optimizer adamw "$@" ;;
  plano) DEVICE=cpu; AMP=off; EXTRA=(--dry-run) ;;
  treinar)
    DEVICE=cuda; AMP=bf16; EXTRA=()
    mkdir -p "$WORK_DIR"
    exec 9> "$WORK_DIR/.training.lock"
    flock -n 9 || { echo "Já existe um treino escrevendo em $WORK_DIR" >&2; exit 2; } ;;
  *) echo 'Uso: bash scripts/comparison/treinar_local.sh [treinar|validar|plano] [argumentos extras]' >&2; exit 2 ;;
esac
DATA=()
if [[ -f "$PROJECT_DIR/dados_nyu/downloads/nyu_depth_v2_labeled.mat" && -f "$PROJECT_DIR/dados_nyu/downloads/splits.mat" ]]; then
  DATA=(--labeled-mat "$PROJECT_DIR/dados_nyu/downloads/nyu_depth_v2_labeled.mat" --splits-mat "$PROJECT_DIR/dados_nyu/downloads/splits.mat")
fi
exec python -u train.py \
  --work-dir "$WORK_DIR" --device "$DEVICE" \
  --backbone "$BACKBONE" --initializations "${INIT_LIST[@]}" \
  --pretrained-manifest "$MANIFEST" \
  --pixel-depth-preset pixelumm_8b --scratch-pixel-preset matched --lora-rank 8 --lora-alpha 16 \
  --optimizer adamw --lr 1e-4 --head-lr 1e-4 --finetune-lr 1e-5 --lora-lr 1e-4 --warmup-epochs 1 \
  --size small --epochs "$EPOCHS" --batch-size 1 --accumulate 8 \
  --height "$HEIGHT" --width "$WIDTH" --amp "$AMP" \
  --gradient-checkpointing --seeds "${SEED_LIST[@]}" --resume \
  "${DATA[@]}" "${EXTRA[@]}" "$@"
