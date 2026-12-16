#!/usr/bin/env bash
#SBATCH --job-name=pixel-depth-check
#SBATCH --account=f202606500cpcaa1g
#SBATCH --partition=dev-a100-80
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=112G
#SBATCH --time=00:15:00
#SBATCH --output=pixel-depth-check-%j.log
set -euo pipefail
BUNDLE_DIR="${BUNDLE_DIR:-/projects/F202606500CPCAA1/pixel-depth-offline}"
source "$BUNDLE_DIR/project/deucalion/activate_deucalion.sh" "$BUNDLE_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
cd "$BUNDLE_DIR/project"
python deucalion/verify_bundle.py --bundle "$BUNDLE_DIR" --allow-missing-dinov3 --hashes \
  > "$BUNDLE_DIR/validation-assets-$SLURM_JOB_ID.json"
python scripts/comparison/validate_setup.py --output "$BUNDLE_DIR/validation-gpu-$SLURM_JOB_ID" \
  --device cuda --amp bf16 --optimizer adafactor --run-tests

if [[ "${VALIDATE_PIXELUMM_8B:-0}" == "1" ]]; then
  python scripts/comparison/validate_pixelumm_8b.py \
    --checkpoint "$BUNDLE_DIR/pretrained/S8-F22-R05" \
    --output "$BUNDLE_DIR/validation-gpu-$SLURM_JOB_ID/pixelumm-8b.json"
fi
