# LoRA + Structured Pruning in Federated Learning (ViT-B/16)

CS 485H Honors Capstone, Northern Arizona University, Fall 2026. Faculty mentor: Prof. Mayank Bakshi.

The project combines LoRA fine-tuning with structured pruning (removing whole attention heads and MLP channels) on a pretrained ViT-B/16, first on one machine (CIFAR-100, DomainNet) and then in federated learning with one client per DomainNet style. The full write-up is `docs/CS485H_Semester_Report.pdf`.

## Layout

| Path | What it is |
|---|---|
| `my_lora.py`, `test_my_lora.py`, `test_vit.py` | LoRA written from scratch (`LoRALinear`, `add_lora`) and its tests |
| `train.py`, `train.sbatch` | First Monsoon run: ViT-B/16 + LoRA on CIFAR-100 (job 33361178, 92.41%) |
| `compare.py`, `compare.sbatch` | One-machine benchmark: k-NN, probe, full fine-tuning, LoRA, and LoRA + magnitude / LoRAPrune / SlimLLM pruning |
| `domainnet.py`, `compare_domainnet.sbatch` | DomainNet loader (first 100 classes) and the DomainNet run of the benchmark |
| `fed.py`, `fed.sbatch` | Federated runs: plain federated LoRA, server-side pruning, federated LoRAPrune (first draft), FedRA-style |
| `submit_tonight.sh` | Helper that queued the first DomainNet jobs after the download |
| `server_taylor.py` | **New (Dec 15):** server-side Taylor score from the clients' LoRA updates, plus 8-bit send/receive. Not yet wired into `fed.py` |
| `results/` | Result tables (`results.csv`, `results_domainnet.csv`, `fed_*.csv`) and Monsoon job logs |
| `toy_experiment/` | Toy test of the server-side score and 8-bit uploads (small ViT, digit images, 6 clients, 4 seeds) |
| `docs/` | Semester report and the Dec 15 findings on the server-side score and smaller uploads |

## Main results (one seed)

| Setting | LoRA | LoRAPrune 30% | SlimLLM 30% | Magnitude 30% |
|---|---|---|---|---|
| CIFAR-100, one machine | 92.46 | 90.53 | 88.64 | 86.16 |
| DomainNet, one machine (pooled) | 84.51 | 82.97 | 81.21 | 77.53 |
| DomainNet, federated (6-style mean) | 80.40 | 78.89 | 75.29 | 67.76 |

## Running on Monsoon

Code runs from `~/lora_from_scratch` with the venv at `/scratch/hhh58/envs/lora` and DomainNet at `/scratch/hhh58/domainnet`. Examples:

```bash
sbatch compare.sbatch
sbatch compare_domainnet.sbatch
sbatch --time=04:00:00 fed.sbatch --method fedlora
sbatch --time=04:00:00 fed.sbatch --method fedlora --prune loraprune --ratio 0.3
sbatch --time=04:00:00 fed.sbatch --method fedra --momentum 0
```

## Server-side Taylor score (in progress)

The server estimates each head's and channel's importance from the A and B matrices that clients already upload:

```
W        = W0 + s * B_old @ A_old
change_k = s * (B_k @ A_k - B_old @ A_old)
score    = sum over clients of p_k * SUM over the head/channel of (W * change_k / steps_k)^2
```

Square per client before averaging; divide by each client's step count; after the moving average, call `lock_cut_parts` so parts already cut stay cut. Checks passed: matches LoRAPrune's formula on a real SGD step, head layout matches the network, uneven clients handled, 8-bit rounding within half a step. **Not yet run on DomainNet.** Details in `docs/server-taylor-and-upload-findings.md`.

## Next steps
1. Wire `server_taylor.py` into `fed.py`; log rank agreement with the client score in the same run.
2. 30% federated cut on DomainNet with the server score (compare: client LoRAPrune 78.89, magnitude 67.76).
3. Repeat with 8-bit uploads (9.74 MB to 2.44 MB per client per round, calculated).
4. Three seeds for every DomainNet number.
