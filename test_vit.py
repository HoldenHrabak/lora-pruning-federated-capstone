"""Puts LoRA on a real pretrained ViT-B/16 and checks it.
Needs add_lora in my_lora.py. Run:   python test_vit.py
The first run downloads the ViT weights (about 350 MB), so it takes a minute.
"""
import torch
import timm
from my_lora import LoRALinear, add_lora

torch.manual_seed(0)
passed = 0


def check(name, ok, detail=""):
    global passed
    passed += ok
    print(("PASS  " if ok else "FAIL  ") + name + (f"   ({detail})" if detail and not ok else ""))


# Pretrained ViT-B/16 with a new head for CIFAR-100's 100 classes
model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=100).eval()
images = torch.randn(2, 3, 224, 224)  # 2 fake 224x224 color images
with torch.no_grad():
    before = model(images)

add_lora(model, targets=("qkv",), r=16, alpha=32)

with torch.no_grad():
    after = model(images)

wrapped = sum(isinstance(m, LoRALinear) for m in model.modules())
lora = sum(p.numel() for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B"))
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())

print("Block 0's qkv layer is now:", model.blocks[0].attn.qkv, "\n")
check("1. One qkv layer wrapped in each of the 12 blocks", wrapped == 12, f"got {wrapped}")
check("2. LoRA numbers = 12 blocks x 16 x (768 + 2304) = 589,824", lora == 589_824, f"got {lora:,}")
check("3. Trainable = LoRA + new head (76,900) = 666,724", trainable == 666_724, f"got {trainable:,}")
check("4. Same predictions before and after adding LoRA (B = 0)", torch.allclose(before, after, atol=1e-5))

print(f"\n{passed} / 4 passed")
print(f"Training {trainable:,} of {total:,} numbers ({100 * trainable / total:.2f}%). The other {total - trainable:,} stay frozen.")
