#!/usr/bin/env bash
#SBATCH --job-name=dinov3-real-check
#SBATCH --account=f202606500cpcaa1g
#SBATCH --partition=dev-a100-80
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=dinov3-real-check-%j.log
set -euo pipefail
BUNDLE_DIR="${BUNDLE_DIR:-/projects/F202606500CPCAA1/pixel-depth-offline}"
source "$BUNDLE_DIR/project/deucalion/activate_deucalion.sh" "$BUNDLE_DIR"
cd "$BUNDLE_DIR/project"
export BUNDLE_DIR OMP_NUM_THREADS=2
python - <<'PY'
from argparse import Namespace
from pathlib import Path
import json,os,torch,importlib.util
spec=importlib.util.spec_from_file_location('deployment_validation','scripts/comparison/validate_setup.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
smoke=module.smoke
torch.set_num_threads(2)
out=Path(os.environ['BUNDLE_DIR'])/('validation-dinov3-real-'+os.environ['SLURM_JOB_ID'])
out.mkdir(exist_ok=False)
args=Namespace(size='small',device='cuda',amp='bf16',optimizer='adafactor',height=224,width=294)
result=smoke('dinov3','finetune',args,out)
assert result['source']=='official DINOv3 LVD-1689M weights',result['source']
result.update(status='passed',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
    scientific_benchmark=False,optimizer_steps=2)
(out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY
