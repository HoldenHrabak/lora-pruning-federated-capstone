#!/bin/bash
#SBATCH --job-name=cmp_dn
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=compare_dn_%j.out

# The Oct 27 comparison again, on DomainNet (first 100 classes, all six domains mixed,
# one machine, NOT federated). Results go to results_domainnet.csv.
source /scratch/hhh58/envs/lora/bin/activate
export HF_HUB_OFFLINE=1
cd ~/lora_from_scratch
nvidia-smi --query-gpu=name,memory.total --format=csv

run() { echo; echo "===== $* ====="; python -u compare.py --dataset domainnet --data /scratch/hhh58/domainnet --out results_domainnet.csv "$@"; }

# Most important runs first, so a partial job still gives useful numbers.
run --method knn                      # untouched pretrained ViT, no training
run --method lora                     # LoRA on qkv, proj, fc1, fc2
run --method loraprune --ratio 0.3
run --method slimllm   --ratio 0.3
run --method magnitude --ratio 0.3
run --method loraprune --ratio 0.5
run --method slimllm   --ratio 0.5
run --method magnitude --ratio 0.5
run --method probe                    # only a new output layer trains
run --method full                     # full fine-tuning

echo; echo "===== results ====="
python compare.py --table --out results_domainnet.csv
