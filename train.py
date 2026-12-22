"""Fine-tune a pretrained ViT-B/16 on CIFAR-100 with LoRA on every qkv layer.

  python train.py --quick           # 20 small steps, just to check everything runs (Mac)
  python train.py --download-only   # download CIFAR-100 and the ViT weights, then stop (Monsoon login node)
  python train.py                   # the full run (Monsoon, inside the batch job)
"""
import argparse
import contextlib
import time

import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from my_lora import add_lora


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)       # passes through all 50,000 training images
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)      # learning rate: how big each nudge is
    p.add_argument("--batch", type=int, default=128)      # images per step
    p.add_argument("--workers", type=int, default=8)      # CPU helpers that load and resize images
    p.add_argument("--data", default="data")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--download-only", action="store_true")
    return p.parse_args()


def evaluate(model, loader, device, amp, max_batches=None):
    """Fraction of test images the model labels correctly."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            if max_batches and i == max_batches:
                break
            images, labels = images.to(device), labels.to(device)
            with amp():
                preds = model(images).argmax(dim=1)       # highest of the 100 scores = the model's answer
            correct += (preds == labels).sum().item()
            total += labels.numel()
    model.train()
    return correct / total


def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if args.quick:
        args.batch, args.workers = 16, 0

    # Data. CIFAR-100 images are 32x32, but ViT-B/16 expects 224x224, so each one is resized.
    # Mean = std = 0.5 is the normalization these ViT weights were trained with.
    norm = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    train_tf = transforms.Compose([transforms.Resize(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    test_tf = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), norm])
    train_set = datasets.CIFAR100(args.data, train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR100(args.data, train=False, download=True, transform=test_tf)

    # Model: pretrained ViT with a new 100-class head, then LoRA on every qkv layer.
    model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=100)
    if args.download_only:
        print("Downloaded CIFAR-100 and the ViT weights. Ready for the batch job.")
        return
    add_lora(model, targets=("qkv",), r=args.r, alpha=args.alpha)
    model.to(device)

    pin = device == "cuda"
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=args.batch, num_workers=args.workers, pin_memory=pin)

    trainable = [p for p in model.parameters() if p.requires_grad]       # only A, B and the head
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    total_steps = 20 if args.quick else args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)  # nudges shrink toward 0 by the end

    # On newer GPUs (A100, H200), bfloat16 math is about 2x faster and uses half the memory.
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else contextlib.nullcontext

    print(f"device={device}  bf16={use_bf16}  trainable={sum(p.numel() for p in trainable):,}  "
          f"r={args.r}  alpha={args.alpha}  lr={args.lr}  batch={args.batch}  steps={total_steps}", flush=True)

    step = 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            with amp():
                loss = F.cross_entropy(model(images), labels)  # 1. forward pass + error
            loss.backward()                                    # 2. backprop: nudges for A, B and the head
            opt.step()                                         # 3. update: move A, B and the head
            opt.zero_grad()
            sched.step()
            step += 1
            if args.quick or step % 50 == 0:
                print(f"epoch {epoch}  step {step}/{total_steps}  loss {loss.item():.3f}", flush=True)
            if step == total_steps:
                break

        if args.quick:
            acc = evaluate(model, test_loader, device, amp, max_batches=5)
            print(f"Quick check done: {step} steps ran without errors. "
                  f"Accuracy on 80 test images: {acc:.0%} (meaningless after only {step} steps).")
            return
        acc = evaluate(model, test_loader, device, amp)
        print(f"== epoch {epoch} done in {(time.time() - start) / 60:.1f} min | test accuracy {acc:.2%}", flush=True)

    # Only the learned part is saved: A, B and the head. About 2.7 MB, versus 346 MB for all of ViT.
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, f"lora_r{args.r}.pt")
    print(f"Saved the trained A, B and head to lora_r{args.r}.pt")


if __name__ == "__main__":
    main()
