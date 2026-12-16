#!/usr/bin/env bash
#SBATCH --job-name=geo-study
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-8
#SBATCH --output=study-%A_%a.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
if [[ -f cluster-env.sh ]]; then source ./cluster-env.sh; else source .venv/bin/activate; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
methods=(sft ppo grpo)
seeds=(41 137 313)
method=${methods[SLURM_ARRAY_TASK_ID%3]}
seed=${seeds[SLURM_ARRAY_TASK_ID/3]}
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
printf "import Std\n#check True\n" | lean --stdin
python -m study.run --method "$method" --seed "$seed" --out "runs/study/$method-$seed"
date -u
