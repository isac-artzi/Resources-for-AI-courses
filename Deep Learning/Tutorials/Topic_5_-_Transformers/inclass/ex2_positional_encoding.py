"""
AIT-204 · Topic 5 · In-class Exercise 2 — Where am I? Positional encodings
Time: ~15–20 min   |   Needs: torch (matplotlib optional)

    Sinusoidal:  PE[pos, 2i] = sin(pos / 10000^(2i/d)),   PE[pos, 2i+1] = cos(pos / 10000^(2i/d))
    Rotary:      rotate each (q_2i, q_2i+1) pair by angle  pos · θ_i,   θ_i = 10000^(−2i/d)

Fill in every "TODO". The permutation check you write here is pytest
requirement (d) of the TrioFormer build steps.
"""
import math

import torch
import torch.nn as nn

torch.set_printoptions(precision=3, sci_mode=False)


# ---- Given: multi-head attention from Exercise 1 (compact version) --------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.h = n_heads
        self.W_q, self.W_k, self.W_v, self.W_o = (nn.Linear(d_model, d_model) for _ in range(4))

    def forward(self, x_q, x_kv=None, mask=None):
        x_kv = x_q if x_kv is None else x_kv
        B, Tq, D = x_q.shape
        split = lambda t: t.view(B, -1, self.h, D // self.h).transpose(1, 2)
        q, k, v = split(self.W_q(x_q)), split(self.W_k(x_kv)), split(self.W_v(x_kv))
        s = q @ k.transpose(-2, -1) / math.sqrt(D // self.h)
        if mask is not None:
            s = s.masked_fill(~mask, float("-inf"))
        w = s.softmax(-1)
        return self.W_o((w @ v).transpose(1, 2).reshape(B, Tq, D)), w


# ---------------------------------------------------------------------------
# TODO 1 — sinusoidal positional encoding
# ---------------------------------------------------------------------------
def sinusoidal_positional_encoding(T, d_model):
    """Returns PE of shape (T, d_model). Even columns = sin, odd columns = cos."""
    pos = torch.arange(T, dtype=torch.float32).unsqueeze(1)            # (T, 1)
    i2 = torch.arange(0, d_model, 2, dtype=torch.float32)               # 0, 2, 4, …  (= 2i)
    # TODO 1a: inverse frequencies 1 / 10000^(2i/d)   → shape (d/2,)
    inv_freq = None  # ← your code here
    pe = torch.zeros(T, d_model)
    # TODO 1b: fill the even columns with sin(pos·inv_freq), the odd ones with cos(pos·inv_freq)
    pass  # ← your code here (two lines: pe[:, 0::2] = …, pe[:, 1::2] = …)
    return pe


# ---------------------------------------------------------------------------
# TODO 3 — rotary positional embedding (RoPE), applied to q or k
# ---------------------------------------------------------------------------
def apply_rope(x, positions):
    """x: (T, d) with d even, positions: (T,) ints.  Rotates every pair (x_2i, x_2i+1)
    by angle positions·θ_i with θ_i = 10000^(−2i/d)."""
    d = x.size(-1)
    theta = 10000 ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)   # (d/2,)
    ang = positions.float().unsqueeze(-1) * theta                         # (T, d/2)
    cos, sin = torch.cos(ang), torch.sin(ang)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    # TODO 3: 2-D rotation of each pair:  [e', o'] = [e·cos − o·sin,  e·sin + o·cos]
    rot_even = None  # ← your code here
    rot_odd = None   # ← your code here
    out = torch.empty_like(x)
    out[..., 0::2], out[..., 1::2] = rot_even, rot_odd
    return out


if __name__ == "__main__":
    torch.manual_seed(0)

    # ---- Hand-worked example (Part B) -----------------------------------
    pe = sinusoidal_positional_encoding(4, 4)
    print("PE (T=4, d=4) =\n", pe)
    assert torch.allclose(pe[0], torch.tensor([0.0, 1.0, 0.0, 1.0])), "PE(0) should be [0, 1, 0, 1]"
    assert torch.allclose(pe[1], torch.tensor([0.841, 0.540, 0.010, 1.000]), atol=1e-3), "Compare with Part B"
    print("✓ TODO 1: PE[0] and PE[1] match the hand calculation")

    # ---- TODO 2 — permutation equivariance (pytest requirement d) ---------
    T, D = 6, 32
    mha = MultiHeadAttention(D, 4)
    x = torch.randn(1, T, D)
    perm = torch.randperm(T)
    # TODO 2a: without positional encoding, attention is permutation-EQUIVARIANT:
    #          shuffling the tokens just shuffles the outputs the same way.
    #          Set `equivariant` to True if  mha(x[:, perm])  equals  mha(x)[:, perm]  (use torch.allclose, atol=1e-6)
    equivariant = None  # ← your code here
    # TODO 2b: same test AFTER adding the PE (add PE to the shuffled sequence, as a real model would)
    x_pe = x + sinusoidal_positional_encoding(T, D)
    still_equivariant = None  # ← your code here
    assert equivariant is True and still_equivariant is False
    print("✓ TODO 2: no PE → order is invisible (equivariant); with PE → order matters")

    # ---- TODO 3/4 — RoPE scores depend only on relative position -----------
    q = torch.tensor([[1.0, 0.0]]); k = torch.tensor([[1.0, 0.0]])
    print("q rotated to pos 1 (d=2, θ=1 rad):", apply_rope(q, torch.tensor([1])))
    assert torch.allclose(apply_rope(q, torch.tensor([1])), torch.tensor([[math.cos(1), math.sin(1)]]))
    print("✓ TODO 3: a 2-D vector rotates by pos·θ")

    d = 16
    q, k = torch.randn(1, d), torch.randn(1, d)

    def rope_score(m, n):
        return (apply_rope(q, torch.tensor([m])) * apply_rope(k, torch.tensor([n]))).sum().item()

    # TODO 4: compute the score for (m, n) = (5, 2) and for the SAME offset shifted by 100: (105, 102)
    s_near, s_far = None, None  # ← your code here
    print(f"score(5,2) = {s_near:.4f}   score(105,102) = {s_far:.4f}   score(5,4) = {rope_score(5, 4):.4f}")
    assert abs(s_near - s_far) < 1e-3
    print("✓ TODO 4: RoPE score depends only on m − n")

    # ---- Learned PE cannot extrapolate ------------------------------------
    learned = nn.Embedding(512, D)            # a (max_len, d_model) table, like BERT / GPT-2
    try:
        learned(torch.tensor([600]))
    except IndexError as e:
        print("Learned PE at position 600 with max_len 512 →", type(e).__name__)

    # ---- Experiment: how similar are the PE vectors of nearby positions? ----
    pe = sinusoidal_positional_encoding(256, 64)
    sim = pe @ pe[100]                         # dot product of every position with position 100
    for off in [0, 1, 2, 5, 10, 25, 50, 100]:
        print(f"offset {off:>3}: PE[100]·PE[100+{off:<3}] = {sim[100 + off].item():6.2f}   "
              f"PE[100]·PE[100-{off:<3}] = {sim[100 - off].item():6.2f}")
    # QUESTION (handout): is the similarity symmetric in the offset? Roughly how
    # does it change as tokens get farther apart? Why is that useful to attention?
