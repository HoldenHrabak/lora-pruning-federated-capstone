import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """One LoRA layer:  h = W0x + (alpha/r) * B A x
    W0 = pretrained weights (frozen). A and B = small learned correction.
    """

    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()

        # W0: keep the pretrained layer and freeze it, so it never changes during training
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        # A: r x k (k = numbers in). Starts random. If A and B both started at 0, nothing would ever learn.
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        # B: d x r (d = numbers out). Starts at zero, so B A = 0 and the model starts as the pretrained one.
        # Side effect: A gets no gradient on step 1 (B^T g = 0), so B learns first, then A.
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

        # alpha / r: fixed scale on the correction (32/16 = 2). Keeps it the same size if r changes. Not learned.
        self.scale = alpha / r

    def forward(self, x):
        # h = W0x + (alpha/r) * B A x
        #   self.base(x)  -> W0x                  (pretrained output)
        #   x @ A.T       -> A x                  (squeeze to r numbers)
        #   ... @ B.T     -> B A x                (expand back: the correction)
        # .T is only because PyTorch stores x as a row. Doing A x first means B A is never built.
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

def add_lora(model, targets=("qkv",), r=16, alpha=32, head="head"):
    """Put LoRA into any model by layer name. The model's own code is never edited.
    targets: ViT ("qkv",), BERT ("query", "value"), Llama ("q_proj", "v_proj")
    """
    # Loop 1: look at every layer. If it's a linear layer with a target name, wrap it in LoRALinear.
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(module, name, LoRALinear(child, r, alpha))
                
    # Loop 2: only A, B and the new head learn. Everything else, including every W0, is frozen
    for n, p in model.named_parameters():
        p.requires_grad = n.endswith(".A") or n.endswith(".B") or n.startswith(head)
    return model


# LoRALinear = LoRA itself: h = W0 x + (alpha/r) * B A x
#   W0 is frozen. A and B are a small learned correction.
# add_lora = the modular part: plugs LoRALinear into any model by layer name.
#   For a different model, just change targets (and head if it's named differently).
# On ViT: 12 qkv layers wrapped, 0.77% of the model trained.
