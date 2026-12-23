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

**CIFAR-100, one machine** (full fine-tuning: 93.04%)

| LoRA target | Weights trained | Accuracy |
|---|---|---|
| `qkv` only | 0.78% | 92.53 |
| `qkv`, `proj`, `fc1`, `fc2` | 2.84% | 92.46 |

**Accuracy after structured pruning** (LoRA on `qkv`, `proj`, `fc1`, `fc2`)

| Setting | No pruning | LoRAPrune | SlimLLM | Magnitude |
|---|---|---|---|---|
| CIFAR-100, 30% cut | 92.46 | 90.53 | 88.64 | 86.16 |
| CIFAR-100, 50% cut | 92.46 | 88.22 | 82.06 | 68.83 |
| DomainNet pooled, 30% cut | 84.51 | 82.97 | 81.21 | 77.53 |
| DomainNet federated, 30% cut (6-style mean) | 80.40 | 78.89 | 75.29 | 67.76 |

FedRA-style federated run: 68.65% without momentum. The run with momentum 0.9 diverged.

## Quick start

```bash
pip install torch torchvision timm pillow
python test_my_lora.py                                    # LoRA checks
python compare.py --quick --method slimllm --ratio 0.5    # short CPU smoke test, fake data
python train.py --download-only                           # CIFAR-100 and ViT weights
python compare.py --method lora
python compare.py --method loraprune --ratio 0.5
```

DomainNet runs need the dataset in the folder layout described at the top of `domainnet.py`:

```bash
python fed.py --method fedlora --prune loraprune --ratio 0.3 --data /path/to/domainnet
```

The `.sbatch` files are the Slurm scripts used on NAU's Monsoon cluster. Edit the environment and data paths before reuse.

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

## References

- LoRA: Hu et al., https://arxiv.org/abs/2106.09685
- LoRAPrune: Zhang et al., https://aclanthology.org/2024.findings-acl.178/
- SlimLLM: Guo et al., https://proceedings.mlr.press/v267/guo25a.html
- FedRA: Su et al., https://arxiv.org/abs/2311.11227
- DomainNet: Peng et al., https://arxiv.org/abs/1812.01754
- ViT: Dosovitskiy et al., https://arxiv.org/abs/2010.11929
- timm (model code and pretrained weights): https://github.com/huggingface/pytorch-image-models
