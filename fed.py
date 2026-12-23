"""
fed.py: FEDERATED fine-tuning of a pretrained ViT-B/16 on DomainNet, simulated on one GPU.

Federated learning in one paragraph: six "clients" each hold one DomainNet domain
(clipart, infograph, painting, quickdraw, real, sketch) and never share images.
Every round, each client downloads the current LoRA numbers (A, B and the head),
trains them on its own images, and uploads them. The server averages the uploads.
The frozen ViT weights W0 never travel, which is why LoRA makes federated learning cheap.
Here the six clients are simulated by a loop that trains one client after another.

  --method fedlora   plain federated LoRA: every client holds the full 12-block ViT
  --method fedra     FedRA-style: weak clients hold fewer blocks (12, 10, 8, 6, 4, 3).
                     Every round each client gets a RANDOM set of blocks of that size.
  --prune magnitude | slimllm | loraprune   with   --ratio 0.3   (only with fedlora)
        magnitude, slimllm: the SERVER prunes once before round 1, then plain federated LoRA
        loraprune:          pruning happens DURING the rounds. Clients score heads/channels
                            with their LoRA gradients and upload the scores; the server
                            averages the scores and cuts the lowest ones.

Examples
  python fed.py --quick --method fedlora                         # CPU smoke test, fake data
  python fed.py --method fedlora --data /scratch/$USER/domainnet
  python fed.py --method fedra   --data /scratch/$USER/domainnet
  python fed.py --method fedlora --prune loraprune --ratio 0.3 --data /scratch/$USER/domainnet

Every run appends one row to fed_results.csv. All the LoRA and pruning code is imported
from compare.py, so the federated runs use exactly the code behind the Oct 27 results.
"""
import argparse
import csv
import os
import random
import time

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from compare import (Masks, add_lora, autocast, block_scores, count, cut, evaluate, images_per_second,
                     keep_everything, magnitude_prune, set_trainable, shrink, slimllm_prune)
from domainnet import DOMAINS, DomainNet, domainnet_transforms

FEDRA_DEPTHS = [12, 10, 8, 6, 4, 3]      # blocks held by clipart ... sketch (the FedRA paper's setting)


# ---------------------------------------------------------------------------
# 1. What travels between the server and a client
# ---------------------------------------------------------------------------
def get_state(model):
    """Everything that trains: every A, every B, and the head. This is what gets uploaded."""
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def set_state(model, state):
    """Load the server's numbers into the model. This is the download."""
    for n, p in model.named_parameters():
        if n in state:
            p.copy_(state[n])


def megabytes(state):
    return 4 * sum(t.numel() for t in state.values()) / 1e6      # 4 bytes per number


def average(global_state, uploads, sizes):
    """FedAvg: a weighted average of the clients' uploads, bigger clients counting more.
    Each tensor is averaged over the clients that actually trained it. In FedRA a block's
    A and B are only averaged over the clients that held that block this round; if nobody
    held a block, the server keeps its old numbers for that block."""
    new = {}
    for name, old in global_state.items():
        parts = [(up[name], n) for up, n in zip(uploads, sizes) if name in up]
        total = sum(n for _, n in parts)
        new[name] = sum(t * (n / total) for t, n in parts) if parts else old
    return new


# ---------------------------------------------------------------------------
# 2. LoRAPrune, split between the clients and the server
# ---------------------------------------------------------------------------
class FedLoRAPrune:
    """compare.py's LoRAPrune scores heads and channels on one machine. Here:
      clients: after every backward pass, score each head and MLP channel from the LoRA
               gradients (compare.block_scores) and average the scores over the round.
               Only the scores are uploaded: about 37,000 numbers, far less than A and B.
      server:  averages the clients' scores (weighted by data size), blends them into a
               moving average over rounds, and cuts the lowest-scoring heads/channels.
    Pruning runs between 10% and 70% of the rounds; the target rises along the same cubic
    curve as in compare.py until it reaches --ratio. The masks (1 = keep, 0 = cut) are the
    same for every client, so every client always trains the same pruned model."""

    def __init__(self, blocks, masks, ratio, rounds, lam):
        self.blocks, self.masks, self.ratio, self.lam = blocks, masks, ratio, lam
        self.first = int(0.1 * rounds)
        self.last = max(int(0.7 * rounds), self.first + 1)
        self.avg = None                                    # server: moving average over rounds
        self.round_sum, self.round_weight = None, 0        # server: this round's weighted sum
        self.client_sum, self.steps = None, 0              # client: this round's running sum

    def active(self, rnd):
        return self.first <= rnd <= self.last

    def target(self, rnd):
        p = min(max((rnd - self.first + 1) / (self.last - self.first + 1), 0.0), 1.0)
        return self.ratio * (1 - (1 - p) ** 3)

    @torch.no_grad()
    def after_backward(self):                              # client, every training step
        scores = [block_scores(b) for b in self.blocks]
        if self.client_sum is None:
            self.client_sum = [[h.clone(), c.clone()] for h, c in scores]
        else:
            for s, (h, c) in zip(self.client_sum, scores):
                s[0] += h
                s[1] += c
        self.steps += 1

    @torch.no_grad()
    def client_done(self, n_images):                       # client uploads its average scores
        if self.round_sum is None:
            self.round_sum = [[torch.zeros_like(h), torch.zeros_like(c)] for h, c in self.client_sum]
        for r, (h, c) in zip(self.round_sum, self.client_sum):
            r[0] += n_images * h / self.steps
            r[1] += n_images * c / self.steps
        self.round_weight += n_images
        self.client_sum, self.steps = None, 0

    @torch.no_grad()
    def server_step(self, rnd):                            # server, once per round
        new = [(h / self.round_weight, c / self.round_weight) for h, c in self.round_sum]
        if self.avg is None:
            self.avg = new
        else:
            self.avg = [(self.lam * ah + (1 - self.lam) * h, self.lam * ac + (1 - self.lam) * c)
                        for (ah, ac), (h, c) in zip(self.avg, new)]
        self.round_sum, self.round_weight = None, 0
        r = self.target(rnd)
        for i, (h, c) in enumerate(self.avg):
            H = len(self.masks.heads[i])
            cut(self.masks.heads[i], h, min(round(r * H), H - 1))
            cut(self.masks.chans[i], c, round(r * len(self.masks.chans[i])))


# ---------------------------------------------------------------------------
# 3. Data, one client's local training, testing
# ---------------------------------------------------------------------------
def make_data(args, model):
    cfg = timm.data.resolve_data_config({}, model=model)
    if args.quick:                                         # six small fake "domains"
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(cfg["mean"], cfg["std"])])
        trains = [datasets.FakeData(64 + 16 * k, (3, 32, 32), 100, transform=tf, random_offset=1000 * k)
                  for k in range(6)]
        tests = [datasets.FakeData(32, (3, 32, 32), 100, transform=tf, random_offset=50_000 + 1000 * k)
                 for k in range(6)]
        plain = trains
    else:
        train_tf, test_tf = domainnet_transforms(cfg["input_size"][-1], cfg["mean"], cfg["std"])
        trains = [DomainNet(args.data, d, "train", train_tf) for d in DOMAINS]
        tests = [DomainNet(args.data, d, "test", test_tf) for d in DOMAINS]
        plain = [DomainNet(args.data, d, "train", test_tf) for d in DOMAINS]
    kw = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available())
    clients = [(DOMAINS[k], DataLoader(trains[k], args.batch, shuffle=True, drop_last=True, **kw), len(trains[k]))
               for k in range(6)]
    test_dls = [DataLoader(t, 256, **kw) for t in tests]
    for name, _, n in clients:
        print(f"client {name:10s} {n:7,} training images")
    return clients, test_dls, plain


def calibration_images(plain, n, seed):
    """SlimLLM needs a few images to watch the model on. The server has no private data, so
    this stands in for a small PUBLIC sample: about n images, the same number from each domain."""
    g = torch.Generator().manual_seed(seed)
    per = max(1, n // len(plain))
    return torch.stack([ds[i][0] for ds in plain for i in torch.randperm(len(ds), generator=g)[:per].tolist()])


def train_client(model, loader, args, dev, pruner=None):
    """One client's local training: --local-epochs passes over its own images."""
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr, momentum=args.momentum)
    model.train()
    step = 0
    for _ in range(args.local_epochs):
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with autocast(dev):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if pruner:
                pruner.after_backward()
            opt.step()
            step += 1
            if args.local_steps and step == args.local_steps:
                return loss.item()
    return loss.item()


def test_all(model, test_dls, dev):
    """Test accuracy on each domain, plus the plain average of the six (what the papers report)."""
    accs = [evaluate(model, dl, dev) for dl in test_dls]
    return accs, sum(accs) / len(accs)


FIELDS = ["method", "prune", "ratio", "rounds", "local_epochs", "lr", "avg_acc"] + DOMAINS + [
    "params_M", "params_pct", "client_params_M", "trainable", "MB_up_per_client", "total_GB_sent",
    "client_mem_GB", "min_per_round", "imgs_per_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["fedlora", "fedra"], required=True)
    ap.add_argument("--prune", choices=["none", "magnitude", "slimllm", "loraprune"], default="none")
    ap.add_argument("--ratio", type=float, default=0.0, help="fraction of heads/MLP channels to prune")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--local-steps", type=int, default=0, help="stop each client after N steps (0 = full epochs)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--targets", default="qkv,proj,fc1,fc2", help="layers that get LoRA")
    ap.add_argument("--model", default="vit_base_patch16_224")
    ap.add_argument("--data", default=os.path.expandvars("/scratch/$USER/domainnet"))
    ap.add_argument("--calib", type=int, default=32, help="SlimLLM calibration images")
    ap.add_argument("--lam", type=float, default=0.5, help="FedLoRAPrune moving-average weight over rounds")
    ap.add_argument("--eval-every", type=int, default=5, help="test every N rounds (testing takes a while)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="fed_results.csv")
    ap.add_argument("--quick", action="store_true", help="tiny model + fake data smoke test")
    args = ap.parse_args()

    if args.prune != "none" and not 0 < args.ratio < 1:
        ap.error("--ratio must be between 0 and 1 when --prune is used")
    if args.prune != "none" and args.method != "fedlora":
        ap.error("--prune only works with --method fedlora")
    if args.prune == "none":
        args.ratio = 0.0
    targets = args.targets.split(",")
    if args.prune == "loraprune" and set(targets) != {"qkv", "proj", "fc1", "fc2"}:
        ap.error("loraprune scores heads/channels from LoRA on qkv, proj, fc1 and fc2")
    if args.quick:
        args.model, args.rounds, args.batch, args.calib, args.workers, args.eval_every = \
            "vit_tiny_patch16_224", 3, 16, 12, 0, 1

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extra = dict(img_size=32) if args.quick else {}
    model = timm.create_model(args.model, pretrained=not args.quick, num_classes=100, **extra).to(dev)
    size = 32 if args.quick else timm.data.resolve_data_config({}, model=model)["input_size"][-1]
    dense_params = count(model.parameters())
    clients, test_dls, plain = make_data(args, model)
    sizes = [n for _, _, n in clients]

    # Step 1 (optional): the server prunes ONCE, before any training.
    if args.prune == "magnitude":
        magnitude_prune(model, args.ratio)
    if args.prune == "slimllm":
        ratios = slimllm_prune(model, calibration_images(plain, args.calib, args.seed).to(dev), args.ratio)
        print("SlimLLM per-block ratios:", [round(r, 2) for r in ratios.tolist()])
    if args.prune in ("magnitude", "slimllm"):
        print("Heads kept per block:", [b.attn.num_heads for b in model.blocks])

    # Step 2: LoRA on every block. Only A, B and the head train and travel.
    add_lora(model, targets, args.r, args.alpha)
    set_trainable(model, "lora")
    all_blocks = model.blocks                              # the full stack of 12 blocks
    L = len(all_blocks)
    masks = pruner = None
    if args.prune == "loraprune":
        masks = Masks(model)
        pruner = FedLoRAPrune(list(all_blocks), masks, args.ratio, args.rounds, args.lam)
    depths = FEDRA_DEPTHS if args.method == "fedra" else [L] * len(clients)

    global_state = get_state(model)                        # the server's copy of A, B and the head
    n_train = count(global_state.values())
    print(f"{args.method} prune={args.prune} ratio={args.ratio} | trainable {n_train:,} of {count(model.parameters()):,}"
          f" | {megabytes(global_state):.1f} MB per full upload")

    # Step 3: the rounds.
    mb_sent, minutes, accs, avg = 0.0, [], None, float("nan")
    for rnd in range(args.rounds):
        t = time.time()
        scoring = pruner if pruner and pruner.active(rnd) else None
        uploads, mem, client_params, losses = [], [], [], []
        for (name, loader, n), depth in zip(clients, depths):
            set_state(model, global_state)                                 # download
            layers = sorted(random.sample(range(L), depth))                # FedRA: random blocks. Otherwise: all 12
            model.blocks = nn.Sequential(*[all_blocks[i] for i in layers]) # this client's (maybe smaller) model
            client_params.append(count(model.parameters()))
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            losses.append(train_client(model, loader, args, dev, scoring))
            mem.append(torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan"))
            model.blocks = all_blocks
            state = get_state(model)                                       # upload: only what this client trained
            upload = {k: v for k, v in state.items()
                      if not k.startswith("blocks.") or int(k.split(".")[1]) in layers}
            uploads.append(upload)
            mb_sent += 2 * megabytes(upload)                               # the same numbers go down and come up
            if scoring:
                scoring.client_done(n)
        global_state = average(global_state, uploads, sizes)               # the server averages
        set_state(model, global_state)
        if scoring:
            scoring.server_step(rnd)
        minutes.append((time.time() - t) / 60)

        line = f"round {rnd + 1}/{args.rounds}: loss {sum(losses) / len(losses):.3f}  {minutes[-1]:.1f} min"
        if pruner:
            cut_now = sum(int((m == 0).sum()) for m in masks.chans) / sum(len(m) for m in masks.chans)
            line += f"  channels cut {cut_now:.0%}"
        if (rnd + 1) % args.eval_every == 0 or rnd + 1 == args.rounds:
            accs, avg = test_all(model, test_dls, dev)
            line += "  test acc " + " ".join(f"{a:.1f}" for a in accs) + f"  | average {avg:.2f}"
        print(line, flush=True)

    # Step 4: turn the result into a plain ViT (merge LoRA, delete pruned parts) and measure it.
    if masks:
        keep = masks.kept()
        masks.remove()
        print("Heads kept per block:", [len(h) for h in keep[0]])
    else:
        keep = keep_everything(model)
    shrink(model, *keep)
    accs, avg = test_all(model, test_dls, dev)
    print(f"After merging/deleting: average test acc {avg:.2f} (should match the last round)")
    n_params = count(model.parameters())

    row = dict(method=args.method, prune=args.prune, ratio=args.ratio, rounds=args.rounds,
               local_epochs=args.local_epochs, lr=args.lr, avg_acc=f"{avg:.2f}",
               params_M=f"{n_params / 1e6:.1f}", params_pct=f"{100 * n_params / dense_params:.0f}",
               client_params_M="/".join(f"{p / 1e6:.0f}" for p in client_params),
               trainable=n_train, MB_up_per_client=f"{megabytes(uploads[0]):.1f}",
               total_GB_sent=f"{mb_sent / 1000:.2f}",
               client_mem_GB="/".join(f"{m:.1f}" for m in mem),
               min_per_round=f"{sum(minutes) / len(minutes):.1f}",
               imgs_per_s=f"{images_per_second(model, dev, size):.0f}")
    row.update({d: f"{a:.2f}" for d, a in zip(DOMAINS, accs)})
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
