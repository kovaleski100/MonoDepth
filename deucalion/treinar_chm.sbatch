#!/usr/bin/env bash
#SBATCH --job-name=chm-treino
#SBATCH --account=f202606500cpcaa1g
#SBATCH --partition=normal-a100-80
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --time=24:00:00
#SBATCH --output=chm-treino-%j.log
# Treino de altura de vegetação (train_chm.py, 7_dataset/v1) numa A100 de 80 GB.
# Submeter a partir da pasta do bundle (/projects/F202606500CPCAA1/pixel-depth-offline):
#
#   sbatch project/deucalion/treinar_chm.sbatch                        # PixelUMM 8B + LoRA, RGB
#   BANDS=todas sbatch project/deucalion/treinar_chm.sbatch            # 8 bandas
#   BACKBONE=dav2 sbatch project/deucalion/treinar_chm.sbatch          # Depth Anything V2
#
# Teste curto antes do treino longo (1 época, 128 recortes, pasta à parte):
#   EXTRA="--epochs 1 --crops-per-sample 1" WORK_DIR="$PWD/experiments/chm-teste" \
#     sbatch --partition=dev-a100-80 --time=01:00:00 project/deucalion/treinar_chm.sbatch
#
# Se o job acabar pelo limite de tempo, submeter o mesmo comando continua do último last.pt.
set -euo pipefail
BUNDLE_DIR="${BUNDLE_DIR:-/projects/F202606500CPCAA1/pixel-depth-offline}"
BACKBONE="${BACKBONE:-pixelumm}"
BANDS="${BANDS:-rgb}"
WORK_DIR="${WORK_DIR:-$BUNDLE_DIR/experiments/chm-7dataset}"

source "$BUNDLE_DIR/project/deucalion/activate_deucalion.sh" "$BUNDLE_DIR"
export OMP_NUM_THREADS=4
cd "$BUNDLE_DIR/project"

# Na RTX 3090 (24 GB) o PixelUMM usa batch 1 x 8 acumulado; com 80 GB cabe batch 8 num passo.
# O lote efetivo continua 8, por isso o lr e os passos por época são os mesmos.
batch=()
if [[ "$BACKBONE" == pixelumm ]]; then
  batch=(--batch-size "${BATCH_SIZE:-8}" --accumulate "${ACCUMULATE:-1}")
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python train_chm.py --backbone "$BACKBONE" --bands "$BANDS" --work-dir "$WORK_DIR" \
  --data "$BUNDLE_DIR/project/7_dataset/v1" \
  --pretrained-manifest "$BUNDLE_DIR/project/configs/pretrained_weights/offline.json" \
  --workers 6 "${batch[@]}" ${EXTRA:-}
