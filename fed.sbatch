#!/bin/bash
#SBATCH --job-name=fed
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=fed_%j.out

# One federated run per job. Whatever follows "fed.sbatch" is passed on to fed.py:
#   sbatch fed.sbatch --method fedlora
#   sbatch fed.sbatch --method fedra
#   sbatch fed.sbatch --method fedlora --prune loraprune --ratio 0.3
#   sbatch fed.sbatch --method fedlora --prune slimllm   --ratio 0.3
#   sbatch fed.sbatch --method fedlora --prune magnitude --ratio 0.3
# Each run appends one row to fed_results.csv.
source /scratch/$USER/envs/lora/bin/activate
export HF_HUB_OFFLINE=1
cd ~/lora_from_scratch
nvidia-smi --query-gpu=name,memory.total --format=csv
echo; echo "===== fed.py $* ====="
python -u fed.py --data /scratch/$USER/domainnet "$@"
