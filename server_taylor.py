import torch

def server_taylor_scores(W0, s, A_old, B_old, clients, p, steps, heads=12):
    """One ViT block. W0, A_old, B_old: dicts with keys qkv, proj, fc1, fc2.
    clients: list of (A_k, B_k) dicts as uploaded. p: client weights (sum to 1).
    steps: local steps each client took (clients with more data take more steps)."""
    head_score, chan_score = 0, 0
    for (A_k, B_k), p_k, t_k in zip(clients, p, steps):
        T = {}
        for n in W0:
            W = W0[n] + s * B_old[n] @ A_old[n]                  # weight before the round
            dW = s * (B_k[n] @ A_k[n] - B_old[n] @ A_old[n])     # this client's change
            T[n] = (W * dW / t_k) ** 2                           # squared Taylor term
        D = W0["proj"].shape[0]
        h = T["qkv"].reshape(3, heads, -1, D).sum((0, 2, 3)) \
          + T["proj"].reshape(D, heads, -1).sum((0, 2))          # one number per head
        c = T["fc1"].sum(1) + T["fc2"].sum(0)                    # one number per MLP channel
        head_score = head_score + p_k * h                        # square first, average after
        chan_score = chan_score + p_k * c
    return head_score, chan_score

def lock_cut_parts(score, kept):
    """Call AFTER the moving average, right before choosing what to cut.
    kept: 1 = still in the model, 0 = already cut. A cut part still gets a nonzero
    score, because all heads and channels share A, so without this it could come back."""
    return torch.where(kept.bool(), score, torch.full_like(score, -1.0))

def to_int8(M_new, M_old):
    """Client side: send the CHANGE as 8-bit integers plus one scale number."""
    d = M_new - M_old
    scale = d.abs().max().clamp(min=1e-12) / 127
    return (d / scale).round().to(torch.int8), scale

def from_int8(q, scale, M_old):
    """Server side: rebuild the client's matrix."""
    return M_old + q.float() * scale
