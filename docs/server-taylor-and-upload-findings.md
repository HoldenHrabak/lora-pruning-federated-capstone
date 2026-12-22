# Server-side Taylor score and smaller uploads (Dec 15, 2026)

Two questions: (1) how can the server compute the Taylor score from the clients' LoRA matrices, and (2) how can client uploads get smaller?

## Short answers
1. The Taylor score on the server is algebra, not hard math. LoRAPrune's own gradient formula is already "BA before minus BA after". The server holds both.
2. Send the change in A and B as 8-bit integers. Upload drops from 9.74 MB to 2.44 MB per client per round (calculated for ViT-B/16, r=16).
3. SeFoRA does not shrink uploads when every client uses the same rank. SeFoRA fixes the averaging of clients with different ranks. Prof. Bakshi is an author of SeFoRA.

## The math
LoRAPrune (arXiv 2305.18403, Eq. 7) treats training as a plain gradient step on BA:

    learning rate x gradient = (BA before the step) - (BA after the step)

The server version uses a whole round in place of one step:

    W        = W0 + s * B_old * A_old                (weight the server sent out; s = alpha/r)
    change_k = s * (B_k * A_k - B_old * A_old)       (how client k moved the weight)
    score(head or channel) = average over clients of  SUM of (W x change_k / steps_k)^2

- The minus sign and the learning rate do not matter: the score is squared, and the learning rate is the same for every group.
- Dividing by steps_k matters on DomainNet: one local epoch means more steps for clients with more images.
- Change needed in the semester report: Eq. 4 (Section 8) has no steps_k. If a client's weights keep moving the same way, 3x the images means about 3x the change, so about 9x the squared score, before the data share p_k is applied. The toy test used equal-size clients, so this correction is reasoned, not tested.
- The report's claim that momentum should keep the ranking held in the toy test: agreement was 0.73 heads / 0.89 channels with momentum 0.9, and 0.73 / 0.88 with momentum 0.
- Square each client first, then average the clients. Averaging first lets clients cancel each other.
- `server_taylor.py` has the function, checked against a brute-force sum at ViT-B/16 size and against the real LoRA gradients of one SGD training step.
- Bug fixed Dec 15 (afternoon): a part that is already cut still gets a nonzero score, because all heads and channels share A. Call `lock_cut_parts` after the moving average and before choosing what to cut. The toy test already kept cut parts cut, so the toy numbers stand.

### Where the score is only approximate
- The client adds up (each step)^2; the server only sees (sum of all steps)^2.
- LoRA shows the gradient only through A and B (r = 16 directions), so neither LoRAPrune nor the server sees the full gradient.
- Adam rescales each step, so the change is no longer proportional to the gradient. `fed.py` uses SGD, so this is fine today. SeFoRA's experiments use Adam.

## Toy test (not DomainNet)
Small ViT (3 blocks, 6 heads, 128 channels, r=4), 8x8 digit images, six clients with one image style each, 4 seeds. Unpruned federated accuracy about 81%. Code: `toy_experiment/toy_experiment.ipynb`; raw numbers: `toy_experiment/agree.csv`, `toy_experiment/prune.csv`.

Rank agreement with the client-computed LoRAPrune score (1.0 = same order; mean of rounds 2, 6, 12):

| Server score | Heads, SGD 0.9 | Channels, SGD 0.9 | Heads, Adam | Channels, Adam |
|---|---|---|---|---|
| Per client, then average | 0.73 | 0.89 | 0.20 | 0.60 |
| From the averaged update only | 0.55 | 0.72 | 0.08 | 0.44 |
| Update size only (no weight term) | 0.60 | 0.78 | -0.04 | 0.39 |
| Weight magnitude | 0.25 | 0.60 | 0.35 | 0.59 |

A "projection-corrected" score, which undoes LoRA's distortion of the gradient, agreed better with the full-gradient Taylor score (heads 0.45 vs 0.30, channels 0.65 vs 0.51, SGD 0.9). Possible version 2.

Accuracy after gradually cutting 50% (mean of 4 seeds, SD in brackets):

| Score and upload | Accuracy |
|---|---|
| No pruning, full upload | 81.4 (0.8) |
| No pruning, alternate A/B + 8-bit | 80.9 (1.2) |
| Server score, averaged update only | 48.7 (2.3) |
| Server score, projection-corrected | 48.7 (3.2) |
| Client LoRAPrune score | 47.1 (3.3) |
| Server score, per client | 46.9 (5.6) |
| Server score + 8-bit upload | 46.9 (5.5) |
| Server score + top 25% upload | 45.4 (3.0) |
| Magnitude | 45.4 (1.6) |
| Random | 45.3 (5.7) |
| Server score + alternate A/B | 43.6 (2.6) |
| Server score + alternate A/B + 8-bit | 43.0 (2.8) |

**Limit:** random cutting did about as well as every score, so the toy model cannot show which score prunes best. The toy test supports two things only: the server score ranks parts much like the client score under SGD, and 8-bit uploads do not disturb the score. DomainNet can separate the scores (30% cut: LoRAPrune 78.89, magnitude 67.76).

## Upload size per client per round (calculated, ViT-B/16, r=16, 100 classes)

Counting: A and B are 2,359,296 numbers, the head 76,900, total 2,436,196. At 4 bytes each that is 9.74 MB (matches the 9.7 MB in the report); at 1 byte, 2.44 MB. A saved test message of the same size went from 9.77 MB to 2.49 MB with `to_int8`.

| What the client sends | MB | Times smaller |
|---|---|---|
| A, B and head, 32-bit (now) | 9.74 | 1.0 |
| SeFoRA sketches, same rank for all | 10.26 | 0.9 |
| A, B and head, 16-bit | 4.87 | 2.0 |
| Alternate A and B rounds (average) | 5.03 | 1.9 |
| Top 25% of entries + bitmask | 2.96 | 3.3 |
| **A, B and head, 8-bit** | **2.44** | **4.0** |
| Model cut about 30% (8 of 12 heads, 70% of channels) | 7.54 | 1.3 |
| Cut about 30% + 8-bit | 1.89 | 5.2 |
| Fed-SB (r x r matrix only) | 0.36 | 27 |

The client score vector is only 0.15 MB, so moving the score to the server saves almost no upload. The gain is that clients need no scoring code.

## 2026 papers (searched Dec 15, 2026)
- SeFoRA (Xia, Jahani-Nezhad, Bitar, Bakshi; arXiv 2608.10144, Aug 2026): sketches of the change in BA; correct averaging with mixed ranks. No pruning.
- REP-LIE (arXiv 2608.24973, Aug 2026): prunes heads and FFN units with a score built only from LoRA gradients, the same formula as LoRAPrune. Language models, one machine, no federated test. Closest 2026 paper on the score.
- SpecTraL (arXiv 2607.21074, Jul 2026): federated LoRA on ViT-B/16, DomainNet first 100 classes, SGD lr 0.01, batch 128 (but 100 clients, 10 per round, 75 rounds, r=32). Averages: SpecTraL 76.21, FlexLoRA 76.04, FedIT 75.77. No pruning.
- Fed-FSTQ (arXiv 2604.25421, Apr 2026): clients send LoRA changes at 0, 2, 4 or 16 bits by importance. Llama models.
- Franklin (arXiv 2609.13512, Sep 2026): measures upload against quality for FedIT, FLoRA, FFA-LoRA and switching to B-only. 8-bit is listed as future work.
- LBAT (arXiv 2609.39646, Sep 2026): picks rank and bit width per layer under a byte budget. Tabular data only.
- FedLoVA (arXiv 2611.10248, Nov 2026): clients send only the value-matrix LoRA, half the upload. RoBERTa and Llama.
- FraQ (arXiv 2608.03605, Aug 2026): shrinks the download, not the upload.
- None of these has the server score heads or channels from LoRA updates.

## Earlier papers
- FedIT (Zhang et al.; arXiv 2305.05644): plain federated LoRA, the baseline. No pruning.
- LoRAPrune (arXiv 2305.18403): source of the score formula.
- RoLoRA (arXiv 2502.01755): alternate A and B rounds; half the upload.
- FLASC (arXiv 2406.05233): send only the largest entries; includes ViT-B/16 on CIFAR-10.
- FLoCoRA (arXiv 2406.14082): quantized LoRA messages for small vision models.
- FedSRD (arXiv 2510.04601): server rebuilds each client's BA, then averages. Prunes messages, not the model.
- Fed-SB (arXiv 2502.15436): trains only an r x r matrix.
- LoRA-Pro (arXiv 2407.18242): basis for the projection-corrected score.
- Federated Pruning (Lin et al., Interspeech 2022): server-side weight x gradient score, no LoRA. The paper does not say where the gradient comes from.

## SeFoRA link
- A client's BA has rank at most r, so a rank-r sketch pair is enough to rebuild it. Toy check: the recovered change was off by at most 0.005%. The SeFoRA paper does not claim this.
- So the server could score from SeFoRA uploads if the server sees each client's sketch. If the server sees only the sum (secure aggregation), only the weaker "averaged update" score is possible.

## Next
1. Add the server score to `fed.py` and log rank agreement with the client score in the same run.
2. 30% cut on DomainNet with the server score. Compare with client LoRAPrune 78.89, magnitude 67.76, no pruning 80.40.
3. Repeat with 8-bit uploads.
4. Delete cut parts during the rounds, so upload and client memory both drop.
5. Ask Prof. Bakshi: does the server see each client's update, or only the sum?
