#!/usr/bin/env bash
#SBATCH --job-name=geo-replay
#SBATCH --partition=cpu-xeonv3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --array=0-7
#SBATCH --output=replay-%A_%a.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
if [[ -f cluster-env.sh ]]; then source ./cluster-env.sh; else source .venv/bin/activate; fi
printf "import Std\n#check True\n" | lean --stdin
phase=${PHASE:-primary}
opts=(--timeout "${REPLAY_TIMEOUT:-20}")
if [[ $phase == primary ]]; then opts+=(--training); fi
python -m study.replay --phase "$phase" --workers 6 --shards 8 --index "$SLURM_ARRAY_TASK_ID" \
    --out "results/replay/$phase-$SLURM_ARRAY_TASK_ID.json" "${opts[@]}"
