"""
compare.py: five ways to adapt a pretrained ViT-B/16 to CIFAR-100, all run with
the SAME data, epochs and optimizer so the numbers can be compared fairly.

  --method knn        original model, NO training at all: each test image gets the label
                      most common among its 20 most similar training images (k-NN)
  --method probe      original model frozen, only a new classifier head trains
  --method full       full fine-tuning: every weight trains
  --method lora       LoRA: backbone frozen, only A, B (and the head) train
  --method magnitude  simple pruning baseline: cut the heads/channels with the smallest
                      weights (no data needed), then LoRA fine-tuning to recover
  --method loraprune  LoRAPrune: prune WHILE fine-tuning, using LoRA's gradients to score
  --method slimllm    SlimLLM: prune BEFORE fine-tuning with forward passes only,
                      then LoRA fine-tuning to recover

Pruning is structured: whole attention heads and whole MLP channels are cut, and at
the end they are physically deleted, so the pruned model really is smaller and faster.
--ratio 0.5 means about half of the heads and MLP channels are removed.

Examples
  python compare.py --method lora
  python compare.py --method loraprune --ratio 0.5
  python compare.py --quick --method slimllm --ratio 0.5   # 1-minute CPU smoke test, fake data
  python compare.py --table                                # print results.csv as a table
  python compare.py --method lora --dataset domainnet --data /scratch/$USER/domainnet --out results_domainnet.csv

Every run appends one row to results.csv (or the file named by --out).
"""
import argparse
import csv
import math
import os
import time

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

LORA_METHODS = ("lora", "magnitude", "loraprune", "slimllm")
PRUNE_METHODS = ("magnitude", "loraprune", "slimllm")


# ---------------------------------------------------------------------------
# 1. LoRA  (same math as my_lora.py: h = W0 x + (alpha/r) * B(A x), B starts at 0)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base                                   # W0 (and bias): frozen
        d, k = base.out_features, base.in_features         # d = outputs, k = inputs
        self.A = nn.Parameter(torch.empty(r, k, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(d, r, device=base.weight.device))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)

    def merged(self):
        """The one weight matrix this layer acts like: W0 + (alpha/r) * B A."""
        return self.base.weight + self.scale * (self.B @ self.A), self.base.bias


def add_lora(model, targets, r, alpha):
    """Wrap the chosen linear layers of every transformer block in LoRA."""
    for block in model.blocks:
        for parent, name in [(block.attn, "qkv"), (block.attn, "proj"),
                             (block.mlp, "fc1"), (block.mlp, "fc2")]:
            if name in targets:
                setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha))


def weight_and_bias(layer):
    return layer.merged() if isinstance(layer, LoRALinear) else (layer.weight, layer.bias)


def out_features(layer):
    return (layer.base if isinstance(layer, LoRALinear) else layer).out_features


def head_dim(attn):
    return getattr(attn, "head_dim", None) or out_features(attn.qkv) // (3 * attn.num_heads)


def set_trainable(model, method):
    for p in model.parameters():
        p.requires_grad = (method == "full")
    for p in model.head.parameters():                      # the new 100-class head always trains
        p.requires_grad = True
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.A.requires_grad = m.B.requires_grad = True


# ---------------------------------------------------------------------------
# 2. Physically deleting heads and channels
# ---------------------------------------------------------------------------
class SmallAttention(nn.Module):
    """timm's attention, but allowed to have any number of heads (after pruning)."""
    def __init__(self, qkv, proj, num_heads, head_dim):
        super().__init__()
        self.qkv, self.proj = qkv, proj
        self.num_heads, self.head_dim = num_heads, head_dim

    def forward(self, x, *args, **kwargs):
        B, N, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)        # softmax(q k^T / sqrt(head_dim)) v
        return self.proj(x.transpose(1, 2).reshape(B, N, -1))


def sliced_linear(W, b, rows=None, cols=None):
    """A plain nn.Linear holding only the chosen output rows / input columns of W."""
    if rows is not None:
        W, b = W[rows], (b[rows] if b is not None else None)
    if cols is not None:
        W = W[:, cols]
    lin = nn.Linear(W.shape[1], W.shape[0], bias=b is not None, device=W.device, dtype=W.dtype)
    lin.weight.data.copy_(W)
    if b is not None:
        lin.bias.data.copy_(b)
    return lin


def head_slots(kept_heads, H, hd, device):
    """Which qkv rows / proj columns belong to the kept heads.
    timm lays qkv's 3*H*hd outputs out as [q heads | k heads | v heads]."""
    kh = torch.tensor(kept_heads, device=device)
    cols = (kh[:, None] * hd + torch.arange(hd, device=device)).flatten()
    rows = torch.cat([s * H * hd + cols for s in range(3)])
    return rows, cols


@torch.no_grad()
def shrink(model, keep_heads, keep_chans):
    """Delete pruned heads/channels for real. LoRA is merged into W first, so the
    result is a plain, smaller ViT with no extra inference cost."""
    for block, kh, kc in zip(model.blocks, keep_heads, keep_chans):
        attn, mlp = block.attn, block.mlp
        H, hd = attn.num_heads, head_dim(attn)
        rows, cols = head_slots(kh, H, hd, next(block.parameters()).device)
        Wq, bq = weight_and_bias(attn.qkv)
        Wp, bp = weight_and_bias(attn.proj)
        block.attn = SmallAttention(sliced_linear(Wq, bq, rows=rows),
                                    sliced_linear(Wp, bp, cols=cols), len(kh), hd)
        kc = torch.tensor(kc, device=rows.device)
        W1, b1 = weight_and_bias(mlp.fc1)
        W2, b2 = weight_and_bias(mlp.fc2)
        mlp.fc1 = sliced_linear(W1, b1, rows=kc)
        mlp.fc2 = sliced_linear(W2, b2, cols=kc)


def keep_everything(model):
    return ([list(range(b.attn.num_heads)) for b in model.blocks],
            [list(range(out_features(b.mlp.fc1))) for b in model.blocks])


# ---------------------------------------------------------------------------
# 3. LoRAPrune: prune while fine-tuning, scored with LoRA gradients only
# ---------------------------------------------------------------------------
class Masks:
    """1 = keep, 0 = pruned, for every head and MLP channel of every block.
    Multiplying qkv's and fc1's outputs by the mask is the same as deleting those
    heads/channels: a head with v = 0 outputs 0, and GELU(0) = 0 feeds nothing to fc2."""
    def __init__(self, model):
        self.heads, self.chans, self.hooks = [], [], []
        for block in model.blocks:
            dev = next(block.parameters()).device
            hm = torch.ones(block.attn.num_heads, device=dev)
            cm = torch.ones(out_features(block.mlp.fc1), device=dev)
            self.heads.append(hm)
            self.chans.append(cm)
            hd = head_dim(block.attn)
            self.hooks.append(block.attn.qkv.register_forward_hook(
                lambda m, i, out, hm=hm, hd=hd: out * hm.repeat_interleave(hd).repeat(3).to(out.dtype)))
            self.hooks.append(block.mlp.fc1.register_forward_hook(
                lambda m, i, out, cm=cm: out * cm.to(out.dtype)))

    def kept(self):
        return ([m.nonzero().flatten().tolist() for m in self.heads],
                [m.nonzero().flatten().tolist() for m in self.chans])

    def remove(self):
        for h in self.hooks:
            h.remove()


def lora_importance(layer):
    """LoRAPrune's trick: score every weight WITHOUT the huge gradient of W0.
        G ~ dL/d(BA) = gB A + B gA - gB gA        (paper's gradient estimate, eta = 1)
        I = (G * (W0 + s BA))^2                    (first-order Taylor: loss change if w is cut)
    Uses only A, B and their gradients. Returns a d x k matrix of scores."""
    A, B, gA, gB = layer.A, layer.B, layer.A.grad, layer.B.grad
    G = gB @ A + B @ gA - gB @ gA
    W, _ = layer.merged()
    return (G * W).pow(2)


def block_scores(block):
    """Add up weight scores into one score per head and one per MLP channel.
    A head owns its rows in q, k and v and its columns in proj; a channel owns
    its row in fc1 and its column in fc2."""
    H, hd = block.attn.num_heads, head_dim(block.attn)
    head = (lora_importance(block.attn.qkv).sum(1).view(3, H, hd).sum((0, 2))
            + lora_importance(block.attn.proj).sum(0).view(H, hd).sum(1))
    chan = lora_importance(block.mlp.fc1).sum(1) + lora_importance(block.mlp.fc2).sum(0)
    return head, chan


class LoRAPrune:
    """Between 10% and 70% of training (the paper leaves the first 10% and last 30%
    unpruned), update a moving average of the scores every step, and every `every`
    steps cut the lowest-scoring heads/channels in each block until this step's
    target is met. The target rises along a cubic curve to --ratio."""
    def __init__(self, model, masks, ratio, total_steps, lam, every):
        self.model, self.masks, self.ratio = model, masks, ratio
        self.lam, self.every = lam, every
        self.t0, self.t1 = int(0.1 * total_steps), max(int(0.7 * total_steps), int(0.1 * total_steps) + 1)
        n = len(model.blocks)
        self.avg_h, self.avg_c = [None] * n, [None] * n

    def target(self, step):
        p = min(max((step - self.t0) / (self.t1 - self.t0), 0.0), 1.0)
        return self.ratio * (1 - (1 - p) ** 3)

    @torch.no_grad()
    def after_backward(self, step):
        if not (self.t0 <= step <= self.t1):
            return
        for i, block in enumerate(self.model.blocks):
            h, c = block_scores(block)
            self.avg_h[i] = h if self.avg_h[i] is None else self.lam * self.avg_h[i] + (1 - self.lam) * h
            self.avg_c[i] = c if self.avg_c[i] is None else self.lam * self.avg_c[i] + (1 - self.lam) * c
        if (step - self.t0) % self.every == 0 or step == self.t1:
            r = self.target(step)
            for i in range(len(self.model.blocks)):
                H = len(self.masks.heads[i])
                cut(self.masks.heads[i], self.avg_h[i], min(round(r * H), H - 1))
                cut(self.masks.chans[i], self.avg_c[i], round(r * len(self.masks.chans[i])))


def cut(mask, score, n_target):
    """Zero the lowest-scoring entries of `mask` until n_target are pruned (never un-prune)."""
    n_new = n_target - int((mask == 0).sum())
    if n_new > 0:
        s = score.clone().float()
        s[mask == 0] = float("inf")
        mask[torch.topk(s, n_new, largest=False).indices] = 0


# ---------------------------------------------------------------------------
# 4. SlimLLM: prune before fine-tuning, forward passes only
# ---------------------------------------------------------------------------
def pearson(a, b):
    a, b = a.flatten() - a.mean(), b.flatten() - b.mean()
    return (a @ b) / (a.norm() * b.norm() + 1e-12)


def choose_heads(contrib, y, n):
    """Pick n heads to remove so the attention output stays as close as possible
    (Pearson) to the original. Start from the single-head scores (paper Eq. 4),
    then keep swapping a removed head for a kept one while that helps (Alg. 1)."""
    if n == 0:
        return set()
    H = contrib.shape[0]
    sim = lambda S: pearson(y, y - contrib[sorted(S)].sum(0)).item()
    single = torch.tensor([sim({h}) for h in range(H)])
    S = set(torch.topk(single, n).indices.tolist())       # removal barely changes output = unimportant
    best = sim(S)
    for _ in range(100):
        swaps = [((S - {i}) | {j}) for i in S for j in range(H) if j not in S]
        scored = [(sim(T), T) for T in swaps]
        if not scored:
            break
        v, T = max(scored, key=lambda t: t[0])
        if v <= best + 1e-7:
            break
        best, S = v, T
    return S


def layer_ratios(cos, ratio, cap=0.9):
    """Blocks that barely change their input (high cos similarity) get pruned more:
    r_i proportional to softmax(alpha * cos_i) (paper Eq. 11). First and last blocks are
    never pruned; the rest share the budget so the average over ALL blocks = ratio."""
    L = len(cos)
    alpha = min(max(12 - 10 * ratio, 5.0), 12.0)          # paper: 10 at 20%, 7 at 50%
    w = torch.softmax(alpha * cos[1:-1], 0)
    r_mid, free = torch.zeros(L - 2), torch.ones(L - 2, dtype=torch.bool)
    for _ in range(L):                                      # cap any block at 90%, share the excess
        left = ratio * L - r_mid[~free].sum()
        r_mid[free] = left * w[free] / w[free].sum()
        over = free & (r_mid > cap)
        if not over.any():
            break
        r_mid[over] = cap
        free &= ~over
    return torch.cat([torch.zeros(1), r_mid, torch.zeros(1)])


def fit_scale_shift(y_pruned, y_full):
    """Per output dimension, least squares  y_full ~ a * y_pruned + b  (paper Eq. 9)."""
    mp, mf = y_pruned.mean(0), y_full.mean(0)
    dp = y_pruned - mp
    a = (dp * (y_full - mf)).sum(0) / (dp.pow(2).sum(0) + 1e-8)
    return a, mf - a * mp


@torch.no_grad()
def slimllm_prune(model, images, ratio):
    # One forward pass of the dense model, recording what goes in and out of each part.
    store = [dict() for _ in model.blocks]
    hooks = []
    for i, b in enumerate(model.blocks):
        hooks += [
            b.register_forward_hook(lambda m, inp, out, i=i: store[i].update(x_in=inp[0], x_out=out)),
            b.attn.proj.register_forward_hook(lambda m, inp, out, i=i: store[i].update(p_in=inp[0], p_out=out)),
            b.mlp.fc1.register_forward_hook(lambda m, inp, out, i=i: store[i].update(f1_in=inp[0])),
            b.mlp.fc2.register_forward_hook(lambda m, inp, out, i=i: store[i].update(f2_in=inp[0], f2_out=out)),
        ]
    model.eval()
    model(images)
    for h in hooks:
        h.remove()

    cos = torch.stack([F.cosine_similarity(s["x_in"], s["x_out"], dim=-1).mean() for s in store]).cpu()
    ratios = layer_ratios(cos, ratio)

    keep_heads, keep_chans, fixes = [], [], []
    for b, s, r in zip(model.blocks, store, ratios.tolist()):
        # Heads: each head's own contribution to the attention output, then choose_heads.
        H, hd = b.attn.num_heads, head_dim(b.attn)
        P, y_attn = s["p_in"].flatten(0, 1), s["p_out"].flatten(0, 1)      # tokens x (H*hd), tokens x D
        Wp = b.attn.proj.weight
        contrib = torch.stack([P[:, h*hd:(h+1)*hd] @ Wp[:, h*hd:(h+1)*hd].T for h in range(H)])
        gone_h = choose_heads(contrib, y_attn, min(round(r * H), H - 1))
        keep_heads.append([h for h in range(H) if h not in gone_h])

        # MLP channels: how much each channel writes along the output's main PCA directions
        # (paper Eq. 5-7), times how active it is, plus its fc1 weight x input size (Eq. 8).
        X2, Y = s["f2_in"].flatten(0, 1), s["f2_out"].flatten(0, 1)
        Yc = Y - Y.mean(0)
        M, Q = torch.linalg.eigh(Yc.T @ Yc / (len(Yc) - 1))
        C = torch.sigmoid(M / M.mean())
        direction = ((b.mlp.fc2.weight.T @ Q) * C).norm(dim=1)
        x1 = s["f1_in"].flatten(0, 1).norm(dim=0)
        score = X2.norm(dim=0) * direction + (b.mlp.fc1.weight * x1).norm(dim=1)
        n_c = round(r * len(score))
        gone_c = set(torch.topk(score, n_c, largest=False).indices.tolist()) if n_c else set()
        keep_chans.append([c for c in range(len(score)) if c not in gone_c])

        # Linear-regression fix for both output layers (paper Eq. 9-10).
        y_attn_pruned = y_attn - contrib[sorted(gone_h)].sum(0) if gone_h else y_attn
        drop = sorted(gone_c)
        Y_pruned = Y - X2[:, drop] @ b.mlp.fc2.weight[:, drop].T if drop else Y
        fixes.append((fit_scale_shift(y_attn_pruned, y_attn), fit_scale_shift(Y_pruned, Y)))

    shrink(model, keep_heads, keep_chans)
    for b, ((a1, c1), (a2, c2)) in zip(model.blocks, fixes):
        for lin, a, c in ((b.attn.proj, a1, c1), (b.mlp.fc2, a2, c2)):
            lin.bias.data = a * lin.bias.data + c
            lin.weight.data *= a[:, None]
    return ratios


# ---------------------------------------------------------------------------
# 4b. The simple baselines: magnitude pruning, and k-NN with no training at all
# ---------------------------------------------------------------------------
@torch.no_grad()
def magnitude_prune(model, ratio):
    """Cut the heads/channels whose weights are smallest (sum of squares), the same
    fraction in every block. Uses no data and no gradients: the 'dumb' baseline that
    LoRAPrune and SlimLLM have to beat to be worth their extra work."""
    keep_heads, keep_chans = [], []
    for b in model.blocks:
        H, hd = b.attn.num_heads, head_dim(b.attn)
        head = (b.attn.qkv.weight.pow(2).sum(1).view(3, H, hd).sum((0, 2))
                + b.attn.proj.weight.pow(2).sum(0).view(H, hd).sum(1))
        chan = b.mlp.fc1.weight.pow(2).sum(1) + b.mlp.fc2.weight.pow(2).sum(0)
        n_h, n_c = min(round(ratio * H), H - 1), round(ratio * len(chan))
        keep_heads.append(sorted(torch.topk(head, H - n_h).indices.tolist()))
        keep_chans.append(sorted(torch.topk(chan, len(chan) - n_c).indices.tolist()))
    shrink(model, keep_heads, keep_chans)


@torch.no_grad()
def knn_accuracy(model, train_dl, test_dl, dev, k=20, T=0.07):
    """No training at all: describe every image with the pretrained ViT's features, then
    label each test image by a vote of the k training images most similar to it (cosine),
    closer neighbours counting more. This is the k-NN test used in the DINO paper."""
    def embed(loader):
        model.eval()
        feats, labels = [], []
        with autocast(dev):
            for x, y in loader:
                f = model.forward_head(model.forward_features(x.to(dev, non_blocking=True)), pre_logits=True)
                feats.append(F.normalize(f.float(), dim=1))
                labels.append(y.to(dev))
        return torch.cat(feats), torch.cat(labels)

    f_train, y_train = embed(train_dl)
    f_test, y_test = embed(test_dl)
    correct = 0
    for i in range(0, len(f_test), 1024):
        sim, idx = (f_test[i:i + 1024] @ f_train.T).topk(k, dim=1)
        votes = torch.zeros(len(sim), 100, device=dev).scatter_add_(1, y_train[idx], (sim / T).exp())
        correct += (votes.argmax(1) == y_test[i:i + 1024]).sum().item()
    return 100.0 * correct / len(f_test)


# ---------------------------------------------------------------------------
# 5. Data, training, measuring
# ---------------------------------------------------------------------------
def loaders(args, model):
    cfg = timm.data.resolve_data_config({}, model=model)
    norm = transforms.Normalize(cfg["mean"], cfg["std"])
    if args.quick:
        tf = transforms.Compose([transforms.ToTensor(), norm])
        train = datasets.FakeData(256, (3, 32, 32), 100, transform=tf)
        test = datasets.FakeData(128, (3, 32, 32), 100, transform=tf, random_offset=10_000)
        calib_set = train
    elif args.dataset == "domainnet":
        # DomainNet, first 100 classes, all six domains mixed together (one machine, not federated).
        from torch.utils.data import ConcatDataset
        from domainnet import DOMAINS, DomainNet, domainnet_transforms
        train_tf, test_tf = domainnet_transforms(cfg["input_size"][-1], cfg["mean"], cfg["std"])
        train = ConcatDataset([DomainNet(args.data, d, "train", train_tf) for d in DOMAINS])
        test = ConcatDataset([DomainNet(args.data, d, "test", test_tf) for d in DOMAINS])
        calib_set = ConcatDataset([DomainNet(args.data, d, "train", test_tf) for d in DOMAINS])
        print(f"DomainNet (first 100 classes): {len(train):,} training images, {len(test):,} test images")
    else:
        size = cfg["input_size"][-1]
        train_tf = transforms.Compose([transforms.Resize(size), transforms.RandomHorizontalFlip(),
                                       transforms.ToTensor(), norm])
        test_tf = transforms.Compose([transforms.Resize(size), transforms.ToTensor(), norm])
        train = datasets.CIFAR100(args.data, train=True, transform=train_tf)
        test = datasets.CIFAR100(args.data, train=False, transform=test_tf)
        calib_set = datasets.CIFAR100(args.data, train=True, transform=test_tf)
    g = torch.Generator().manual_seed(args.seed)
    calib_idx = torch.randperm(len(calib_set), generator=g)[:args.calib].tolist()
    kw = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(train, args.batch, shuffle=True, drop_last=True, **kw),
            DataLoader(test, 256, **kw),
            DataLoader(Subset(calib_set, calib_idx), args.calib, **kw),
            DataLoader(calib_set, 256, **kw))           # all training images, no flipping (k-NN)


def autocast(dev):
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    correct = n = 0
    with autocast(dev):
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            correct += (model(x).argmax(1) == y).sum().item()
            n += len(y)
    return 100.0 * correct / n


@torch.no_grad()
def images_per_second(model, dev, size):
    model.eval()
    bs, reps = (256, 20) if dev.type == "cuda" else (16, 3)
    x = torch.randn(bs, 3, size, size, device=dev)
    with autocast(dev):
        for _ in range(3):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        for _ in range(reps):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return bs * reps / (time.time() - t)


def count(params):
    return sum(p.numel() for p in params)


FIELDS = ["method", "ratio", "targets", "epochs", "lr", "test_acc", "best_epoch_acc",
          "params_M", "params_pct", "trainable", "trainable_pct", "peak_mem_GB",
          "train_min", "imgs_per_s"]


def print_table(path):
    if not os.path.exists(path):
        print(f"No {path} yet.")
        return
    rows = list(csv.DictReader(open(path)))
    cols = ["method", "ratio", "targets", "test_acc", "params_M", "params_pct",
            "trainable_pct", "peak_mem_GB", "train_min", "imgs_per_s"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(r[c] for c in cols) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["knn", "probe", "full", "lora", "magnitude", "loraprune", "slimllm"])
    ap.add_argument("--ratio", type=float, default=0.0, help="fraction of heads/MLP channels to prune")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None, help="default: 3e-5 for full, 1e-3 otherwise")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--targets", default="qkv,proj,fc1,fc2", help="layers that get LoRA")
    ap.add_argument("--model", default="vit_base_patch16_224")
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", choices=["cifar100", "domainnet"], default="cifar100",
                    help="domainnet needs --data /scratch/$USER/domainnet")
    ap.add_argument("--calib", type=int, default=32, help="SlimLLM calibration images")
    ap.add_argument("--lam", type=float, default=0.9, help="LoRAPrune moving-average weight")
    ap.add_argument("--every", type=int, default=10, help="LoRAPrune: prune every N steps")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--quick", action="store_true", help="tiny model + fake data smoke test")
    ap.add_argument("--table", action="store_true", help="just print results.csv as a table")
    args = ap.parse_args()

    if args.table:
        return print_table(args.out)
    if args.method is None:
        ap.error("--method is required")
    if args.method in PRUNE_METHODS and not 0 < args.ratio < 1:
        ap.error("--ratio must be between 0 and 1 for pruning methods")
    targets = args.targets.split(",")
    if args.method == "loraprune" and set(targets) != {"qkv", "proj", "fc1", "fc2"}:
        ap.error("loraprune scores heads/channels from LoRA on qkv, proj, fc1 and fc2")
    if args.method not in PRUNE_METHODS:
        args.ratio = 0.0
    if args.lr is None:
        args.lr = 3e-5 if args.method == "full" else 1e-3
    if args.quick:
        args.model, args.epochs, args.batch, args.calib, args.workers = "vit_tiny_patch16_224", 1, 32, 8, 0

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extra = dict(img_size=32) if args.quick else {}
    model = timm.create_model(args.model, pretrained=not args.quick, num_classes=100, **extra).to(dev)
    size = 32 if args.quick else timm.data.resolve_data_config({}, model=model)["input_size"][-1]
    dense_params = count(model.parameters())
    train_dl, test_dl, calib_dl, plain_train_dl = loaders(args, model)

    if args.method == "knn":                                # no training: benchmark the original model
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        acc = knn_accuracy(model, plain_train_dl, test_dl, dev)
        print(f"k-NN with the untouched pretrained ViT: test acc {acc:.2f}")
        peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")
        shrink(model, *keep_everything(model))
        return save_row(args, dict(
            method="knn", ratio=0.0, targets="-", epochs=0, lr="-", test_acc=f"{acc:.2f}",
            best_epoch_acc=f"{acc:.2f}", params_M=f"{dense_params / 1e6:.1f}", params_pct="100",
            trainable=0, trainable_pct="0.00", peak_mem_GB=f"{peak:.1f}",
            train_min=f"{(time.time() - t) / 60:.1f}", imgs_per_s=f"{images_per_second(model, dev, size):.0f}"))

    # Build the model for this method.
    if args.method == "magnitude":
        magnitude_prune(model, args.ratio)
    if args.method == "slimllm":
        images = next(iter(calib_dl))[0].to(dev)
        ratios = slimllm_prune(model, images, args.ratio)
        print("SlimLLM per-block ratios:", [round(r, 2) for r in ratios.tolist()])
        print("Heads kept per block:", [b.attn.num_heads for b in model.blocks])
    if args.method in LORA_METHODS:
        add_lora(model, targets, args.r, args.alpha)
    set_trainable(model, args.method)
    masks = pruner = None
    steps = args.epochs * len(train_dl)
    if args.method == "loraprune":
        masks = Masks(model)
        pruner = LoRAPrune(model, masks, args.ratio, steps, args.lam, args.every)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = count(trainable)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.wd)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))))
    print(f"{args.method} ratio={args.ratio} | trainable {n_train:,} of {count(model.parameters()):,}")

    # Train.
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start, step, best = time.time(), 0, 0.0
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with autocast(dev):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if pruner:
                pruner.after_backward(step)
            opt.step()
            sched.step()
            step += 1
        acc = evaluate(model, test_dl, dev)
        best = max(best, acc)
        note = f" | pruned {pruner.target(step):.0%}" if pruner else ""
        print(f"epoch {epoch + 1}: loss {loss.item():.3f}  test acc {acc:.2f}{note}", flush=True)
    train_min = (time.time() - t_start) / 60
    peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")

    # Turn every model into a plain ViT (merge LoRA, delete pruned parts) and measure it.
    if masks:
        keep = masks.kept()
        masks.remove()
        print("Heads kept per block:", [len(h) for h in keep[0]])
    else:
        keep = keep_everything(model)
    shrink(model, *keep)
    final_acc = evaluate(model, test_dl, dev)
    print(f"After merging/deleting: test acc {final_acc:.2f} (should match the last epoch)")
    n_params = count(model.parameters())

    row = dict(method=args.method, ratio=args.ratio, targets=args.targets if args.method in LORA_METHODS else "-",
               epochs=args.epochs, lr=args.lr, test_acc=f"{final_acc:.2f}", best_epoch_acc=f"{best:.2f}",
               params_M=f"{n_params / 1e6:.1f}", params_pct=f"{100 * n_params / dense_params:.0f}",
               trainable=n_train, trainable_pct=f"{100 * n_train / dense_params:.2f}",
               peak_mem_GB=f"{peak:.1f}", train_min=f"{train_min:.1f}",
               imgs_per_s=f"{images_per_second(model, dev, size):.0f}")
    save_row(args, row)


def save_row(args, row):
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
