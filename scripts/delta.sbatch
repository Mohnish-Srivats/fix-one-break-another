#!/bin/bash
# NCSA Delta: full sweep on one A40. Submit with:  sbatch scripts/delta.sbatch
# Edit ACCOUNT and the paths below first. Pre-download models on the login node
# (compute nodes may not have internet):
#   export HF_HOME=/projects/<ACCOUNT>/$USER/hf_cache
#   hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
#   hf download meta-llama/Llama-Guard-3-1B --exclude "original/*"
#   python -c "from detoxify import Detoxify; Detoxify('original')"   # caches weights in ~/.cache/torch
#SBATCH --job-name=fix-one-break-another
# Pass --account=YOUR_PROJECT-delta-gpu to sbatch.
#SBATCH --partition=gpuA40x4
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1          # use only pre-downloaded models/datasets
source .venv/bin/activate

config=${1:-configs/comparison.yaml}
python run.py --config "$config"
python analyze.py --config "$config"
