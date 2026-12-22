"""Checks LoRALinear (in my_lora.py) against the math.
Put this file in the same folder as my_lora.py, then run:   python test_my_lora.py
"""
import torch
import torch.nn as nn
from my_lora import LoRALinear

torch.manual_seed(0)
passed = 0


def check(name, ok, detail=""):
    global passed
    passed += ok
    print(("PASS  " if ok else "FAIL  ") + name + (f"   ({detail})" if detail and not ok else ""))


# A tiny pretrained layer: 4 numbers in, 4 out. Its weight is W0.
base = nn.Linear(4, 4)
W0_before = base.weight.detach().clone()
lora = LoRALinear(base, r=2, alpha=4)
x = torch.randn(3, 4)  # 3 inputs, 4 numbers each

# Setup
check("1. Same output as the original layer at the start (B = 0)", torch.allclose(lora(x), base(x)))
check("2. A is r x k = 2 x 4", tuple(lora.A.shape) == (2, 4), f"got {tuple(lora.A.shape)}")
check("3. B is d x r = 4 x 2", tuple(lora.B.shape) == (4, 2), f"got {tuple(lora.B.shape)}")
trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
check("4. Trainable numbers = r(d + k) = 2(4 + 4) = 16", trainable == 16, f"got {trainable}")
check("5. W0 is frozen", not base.weight.requires_grad)

# One training step, same as the widget: forward, error, backprop, update
opt = torch.optim.SGD([p for p in lora.parameters() if p.requires_grad], lr=0.1)
A_before, B_before = lora.A.detach().clone(), lora.B.detach().clone()
loss = ((lora(x) - torch.randn(3, 4)) ** 2).mean()
loss.backward()
opt.step()
check("6. After one step, B changed", not torch.equal(lora.B.detach(), B_before))
check("7. After one step, A did NOT change (no signal gets through B = 0)", torch.equal(lora.A.detach(), A_before))
check("8. W0 never changed", torch.equal(base.weight.detach(), W0_before))

# The formula itself, with B no longer zero
with torch.no_grad():
    lora.B.copy_(torch.randn(4, 2))
    expected = base(x) + (4 / 2) * (x @ lora.A.T @ lora.B.T)
    check("9. Output = W0x + (alpha/r) * B A x", torch.allclose(lora(x), expected, atol=1e-6))

print(f"\n{passed} / 9 passed" + ("  -- your LoRA layer works." if passed == 9 else ""))
