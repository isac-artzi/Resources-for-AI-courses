"""
AIT-204 · Topic 5 · In-class Exercise 1 — Multi-head attention, with shapes
Time: ~15–20 min   |   Needs: torch (CPU is fine)

    Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V
    MultiHead(x)       = Concat(head_1, …, head_H) W_O,   head_h = Attention(x W_Q^h, x W_K^h, x W_V^h)

Fill in every "TODO". Run the file after each TODO — the checks tell you
when you are right. These functions go straight into src/transformer.py
for the TrioFormer product (Topic 5 CLC).
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=3, sci_mode=False)


# ---------------------------------------------------------------------------
# TODO 1 — scaled dot-product attention (one head, or many heads at once)
# ---------------------------------------------------------------------------
def scaled_dot_product_attention(q, k, v, mask=None):
    """q: (..., T_q, d_k)  k: (..., T_k, d_k)  v: (..., T_k, d_v)
    mask: bool, broadcastable to (..., T_q, T_k); True = "may attend".
    Returns (out: (..., T_q, d_v), weights: (..., T_q, T_k))."""
    d_k = q.size(-1)
    # TODO 1a: scores = q kᵀ / √d_k   (hint: k.transpose(-2, -1))
    scores = None  # ← your code here
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    # TODO 1b: softmax over the KEY axis, then weight the values
    weights = None  # ← your code here
    out = None      # ← your code here
    return out, weights


# ---------------------------------------------------------------------------
# TODO 2 / 3 — split d_model into H heads, and merge them back
# ---------------------------------------------------------------------------
def split_heads(x, n_heads):
    """(B, T, d_model) -> (B, H, T, d_k)"""
    B, T, D = x.shape
    # TODO 2: reshape to (B, T, H, d_k), then swap the T and H axes
    return None  # ← your code here


def merge_heads(x):
    """(B, H, T, d_k) -> (B, T, H·d_k)"""
    B, H, T, d_k = x.shape
    # TODO 3: undo split_heads (transpose back, then .reshape)
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 4 — the multi-head attention module
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h = n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x_q, x_kv=None, mask=None):
        """Self-attention when x_kv is None; cross-attention otherwise (Exercise 4)."""
        x_kv = x_q if x_kv is None else x_kv
        # TODO 4: project → split_heads → attention → merge_heads → W_o
        q = k = v = None  # ← your code here (three lines)
        out, weights = None, None  # ← your code here
        out = None  # ← your code here
        return out, weights          # (B, T_q, d_model), (B, H, T_q, T_k)


if __name__ == "__main__":
    torch.manual_seed(0)

    # ---- The hand-worked example (Part B on the handout) -----------------
    Q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    K = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    V = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    out, w = scaled_dot_product_attention(Q, K, V)
    print("weights =\n", w, "\nout =\n", out)
    assert torch.allclose(w, torch.tensor([[0.5, 0.5], [0.330, 0.670]]), atol=2e-3), "Compare with Part B, row by row"
    assert torch.allclose(out, torch.tensor([[2.0, 3.0], [2.340, 3.340]]), atol=2e-3)
    print("✓ TODO 1: matches the hand calculation")

    x = torch.arange(8.0).view(1, 2, 4)              # B=1, T=2, d_model=4
    assert split_heads(x, 2).shape == (1, 2, 2, 2)
    assert torch.equal(split_heads(x, 2)[0, 1], torch.tensor([[2.0, 3.0], [6.0, 7.0]]))
    assert torch.equal(merge_heads(split_heads(x, 2)), x)
    print("✓ TODO 2–3: split/merge are exact inverses; head 1 sees features 2–3")

    B, T, D, H = 2, 10, 64, 8
    mha = MultiHeadAttention(D, H)
    x = torch.randn(B, T, D)
    out, w = mha(x)
    assert out.shape == (B, T, D) and w.shape == (B, H, T, T)
    assert torch.allclose(w.sum(-1), torch.ones(B, H, T)), "rows of each head's weights must sum to 1"
    print(f"✓ TODO 4: out {tuple(out.shape)}, weights {tuple(w.shape)}, every row sums to 1")

    # Same result as PyTorch's fused kernel (what nn.MultiheadAttention calls)
    q = split_heads(mha.W_q(x), H); k = split_heads(mha.W_k(x), H); v = split_heads(mha.W_v(x), H)
    ref = mha.W_o(merge_heads(F.scaled_dot_product_attention(q, k, v)))
    assert torch.allclose(out, ref, atol=1e-5)
    print("✓ matches torch.nn.functional.scaled_dot_product_attention")

    # Parameter count: does it depend on H?
    for h in [1, 2, 8, 16]:
        n = sum(p.numel() for p in MultiHeadAttention(512, h).parameters())
        print(f"   d_model=512, H={h:>2}: {n:,} parameters")

    # ---- Experiment: the O(T²) term the Honors addendum asks you to measure ----
    print("\nT      score-matrix entries   time (ms)")
    mha = MultiHeadAttention(256, 8).eval()
    with torch.no_grad():
        for T in [128, 256, 512, 1024, 2048]:
            x = torch.randn(1, T, 256)
            mha(x)                                    # warm-up
            t0 = time.perf_counter()
            for _ in range(3):
                mha(x)
            ms = (time.perf_counter() - t0) / 3 * 1000
            print(f"{T:<6} {8 * T * T:>20,}   {ms:8.1f}")
    # QUESTION (write your answer on the handout): when T doubles, by what factor
    # does the number of score entries grow? Does the time grow by the same factor?
    # Which part of the layer is O(T·d²) and which part is O(T²·d)?
