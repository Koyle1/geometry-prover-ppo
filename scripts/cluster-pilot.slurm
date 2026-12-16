#!/usr/bin/env bash
#SBATCH --job-name=geo-ppo-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:45:00
#SBATCH --output=pilot-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
if [[ -f cluster-env.sh ]]; then source ./cluster-env.sh; else source .venv/bin/activate; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export CONFIG="${CONFIG:-configs/cluster-pilot.json}" SPLIT=test K=2
export OUT="runs/pilot-$SLURM_JOB_ID"
export WORKERS="${SLURM_GPUS_ON_NODE:?Pass a GPU count with sbatch}"
date -u
hostname
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
lean --version
python - <<'PY'
import os,torch,transformers,peft
from geometry_ppo.policy import Config
print("versions",torch.__version__,transformers.__version__,peft.__version__)
c = Config.load(os.environ['CONFIG'])
assert torch.cuda.device_count() == int(os.environ["WORKERS"])
assert torch.cuda.is_bf16_supported()
print("training attempts", torch.cuda.device_count()*c.updates*c.rollouts_per_rank)
PY
bash scripts/run.sh a30
date -u
