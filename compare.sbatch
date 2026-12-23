#!/bin/bash
#SBATCH --job-name=compare
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=compare_%j.out

# Same environment as train.sbatch.
source /scratch/$USER/envs/lora/bin/activate
export HF_HUB_OFFLINE=1
cd ~/lora_from_scratch
nvidia-smi --query-gpu=name,memory.total --format=csv

run() { echo; echo "===== $* ====="; python -u compare.py "$@"; }

# Original model with no training at all, then the three reference points
run --method knn                      # untouched pretrained ViT, k-NN on its features (~2 min)
run --method probe                    # pretrained ViT frozen, only a new output layer trains
run --method full                     # full fine-tuning
run --method lora                     # LoRA on qkv, proj, fc1, fc2

# Cut half of the heads and MLP channels, three ways
run --method magnitude --ratio 0.5    # simple baseline: smallest weights go, then LoRA
run --method loraprune --ratio 0.5    # prune while fine-tuning (LoRA gradients)
run --method slimllm   --ratio 0.5    # prune first (forward passes), then LoRA

# Sanity check against your Oct 23 run (92.41 with LoRA on qkv only)
run --method lora --targets qkv

# Cut 30% instead, so you can show accuracy vs. size, not just one number
run --method magnitude --ratio 0.3
run --method loraprune --ratio 0.3
run --method slimllm   --ratio 0.3

echo; echo "===== results ====="
cat results.csv
