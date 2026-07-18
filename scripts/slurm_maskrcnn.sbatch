#!/usr/bin/env bash
#SBATCH --job-name=maskrcnn-rd
#SBATCH --partition=gpu-8c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=runs/maskrcnn/slurm-%j.out

# Track C real training (C4) on the HPC. Submit from the repo root:
#
#   sbatch scripts/slurm_maskrcnn.sbatch                # both phases, one job
#   sbatch scripts/slurm_maskrcnn.sbatch --phase 1      # or split across jobs
#   sbatch --dependency=afterok:<phase1-jobid> scripts/slurm_maskrcnn.sbatch --phase 2
#
# Adjust the module load / venv activation lines to the cluster's setup before
# first submission — sites differ.
set -euo pipefail

# module load cuda/12.1        # example — match the cluster's CUDA module
source /application/miniconda/25.7.0/etc/profile.d/conda.sh
conda activate roaddamage

python scripts/check_gpu.py
python -m src.models.maskrcnn.training_cli --mode real "$@"
