#!/bin/bash
#SBATCH --job-name=lora-vit
#SBATCH --output=lora-vit-%j.out       # the log file; %j becomes the job number
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1                   # one A100 GPU
#SBATCH --cpus-per-task=8               # CPU cores for loading and resizing images
#SBATCH --mem=32G
#SBATCH --time=02:00:00                 # hard stop after 2 hours

# Submit from the login node with:   sbatch train.sbatch

source /scratch/$USER/envs/lora/bin/activate   # activate the venv inside the batch file
export HF_HUB_OFFLINE=1                        # use the ViT weights downloaded on the login node
cd ~/lora_from_scratch
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u train.py --workers 8                 # -u: write to the log right away instead of in bursts
