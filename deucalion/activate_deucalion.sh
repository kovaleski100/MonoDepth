#!/usr/bin/env bash
# Source this file; do not execute it as a separate process.
FCT_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE_DIR="${1:-$(dirname -- "$FCT_PROJECT_DIR")}"
if ! type module >/dev/null 2>&1; then
  for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
    if [[ -f "$init" ]]; then source "$init"; break; fi
  done
fi
module purge
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
module load Clang/18.1.8-GCCcore-13.3.0
source "$BUNDLE_DIR/.venv-fct/bin/activate"
FCT_SITE="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export PYTHONPATH="$FCT_SITE${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
