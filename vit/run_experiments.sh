#!/bin/bash
#SBATCH --job-name=vit_exp
#SBATCH --output=vit_experiments.%j.out
#SBATCH --error=vit_experiments.%j.err
#SBATCH --partition=large  
#SBATCH --cpus-per-task=1       # adjust depending on how many CPU cores you want
#SBATCH --gres=gpu:1              # number of GPUs to use
#SBATCH --time=3-00:00:00           # max runtime
#SBATCH --mem=32G                        # Memory per node

# Load conda
module load tuni/miniforge3/24.9.0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate vit

# Move to your project folder
cd ~/tdropreg/vit

# Prevent picking up old user-site packages
export PYTHONNOUSERSITE=1

# Run the script
python modeling.py 0 inf