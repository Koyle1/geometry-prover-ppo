#!/usr/bin/env bash
#SBATCH --job-name=geometry-data
#SBATCH --partition=cpu-xeonv3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=prepare-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
if [[ -f cluster-env.sh ]]; then source ./cluster-env.sh; else source .venv/bin/activate; fi
python -m geometry_ppo prepare --source data/composition.jsonl --data prepared-study --workers 6 --timeout 120
