#!/usr/bin/env bash
#SBATCH --job-name=geo-ppo-full
#SBATCH --partition=gpu-a30
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a30:5
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=full-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
if [[ -f cluster-env.sh ]]; then source ./cluster-env.sh; else source .venv/bin/activate; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export WORKERS=5 CONFIG=configs/a30.json SPLIT=test K=8
export OUT="runs/full-$SLURM_JOB_ID"
date -u
hostname
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
lean --version
python - <<'PY'
import os,torch,transformers,peft
from geometry_ppo.policy import Config
print("versions",torch.__version__,transformers.__version__,peft.__version__)
c = Config.load(os.environ['CONFIG'])
assert torch.cuda.device_count() == 5 and torch.cuda.is_bf16_supported()
assert all("A30" in torch.cuda.get_device_name(i) for i in range(5))
assert c.updates == 100 and c.rollouts_per_rank == 4
print("training attempts", torch.cuda.device_count()*c.updates*c.rollouts_per_rank)
PY
bash scripts/run.sh a30
# Prespecified final checkpoint for both splits. No model selection on test results.
launch=(python -m torch.distributed.run --standalone --nproc-per-node=5 -m geometry_ppo eval)
args=(--config "$CONFIG" --data "$OUT/prepared" --split validation --k "$K")
"${launch[@]}" "${args[@]}" --out "$OUT/validation-base"
"${launch[@]}" "${args[@]}" --adapter "$OUT/train/step-000100" --out "$OUT/validation-tuned"
python -m geometry_ppo compare "$OUT/validation-base" "$OUT/validation-tuned" --out "$OUT/validation-comparison.json"
date -u
