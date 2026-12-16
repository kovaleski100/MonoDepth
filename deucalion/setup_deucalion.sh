#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE_DIR="${1:-$(dirname -- "$PROJECT_DIR")}"
if ! type module >/dev/null 2>&1; then
  for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
    if [[ -f "$init" ]]; then source "$init"; break; fi
  done
fi
module purge
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
# Required on the inspected installation: PyTorch otherwise cannot find libomp.so.
module load Clang/18.1.8-GCCcore-13.3.0
python -m venv --system-site-packages "$BUNDLE_DIR/.venv-fct"
source "$BUNDLE_DIR/.venv-fct/bin/activate"
FCT_SITE="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export PYTHONPATH="$FCT_SITE${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install --no-index --find-links "$BUNDLE_DIR/wheelhouse" \
  -r "$PROJECT_DIR/deucalion/requirements-deucalion.txt"
python -m pip install --no-index --no-build-isolation --no-deps -e "$PROJECT_DIR"
python -m pip check
python -c 'import torch; print("PyTorch:",torch.__version__,"CUDA build:",torch.version.cuda,"Adafactor:",hasattr(torch.optim,"Adafactor"))'
