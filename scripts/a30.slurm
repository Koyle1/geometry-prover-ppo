#!/usr/bin/env bash
#SBATCH --job-name=geometry-ppo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a30:5
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=geometry-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export WORKERS=5
export OUT="${OUT:-runs/a30-$SLURM_JOB_ID}"
python - <<'PY'
import torch
if torch.cuda.device_count() != 5:
    raise SystemExit("Expected five visible GPUs on a single node")
for i in range(5):
    print(i, torch.cuda.get_device_name(i), flush=True)
PY
bash scripts/run.sh a30
