"""
AIT-204 · Topic 5 · In-class Exercise 3 — Build one encoder block (and prove it matches PyTorch)
Time: ~15–20 min   |   Needs: torch

    pre-norm:   x_mid = x  + MHA(LN₁(x))          x_out = x_mid + MLP(LN₂(x_mid))
    post-norm:  x_mid = LN₁(x + MHA(x))           x_out = LN₂(x_mid + MLP(x_mid))
    MLP(x) = Linear(d → 4d) → GELU → Linear(4d → d)

Fill in every "TODO". This is the `TransformerEncoderBlock` of src/transformer.py,
and the last check is the TrioFormer "benchmark vs torch.nn.TransformerEncoderLayer
under matched initialization" in miniature.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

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
# TODO 1 — layer normalization by hand
# ---------------------------------------------------------------------------
def layer_norm(x, gamma, beta, eps=1e-5):
    """Normalize over the LAST axis (the features of each token), then scale and shift."""
    # TODO 1: mean and (biased) variance over dim=-1 with keepdim=True, then γ·x̂ + β
    return None  # ← your code here (2–3 lines)


# ---------------------------------------------------------------------------
# TODO 2 / 3 — the block
# ---------------------------------------------------------------------------
class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, norm_first=True):
        super().__init__()
        self.norm_first = norm_first
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.fc1, self.fc2 = nn.Linear(d_model, 4 * d_model), nn.Linear(4 * d_model, d_model)

    def mlp(self, x):
        # TODO 2: position-wise feed-forward  fc1 → GELU → fc2
        return None  # ← your code here

    def forward(self, x, mask=None):
        sa = lambda t: self.attn(t, mask=mask)[0]
        if self.norm_first:
            # TODO 3a: pre-norm — two lines, each "residual + sublayer(LayerNorm(·))"
            pass  # ← your code here
        else:
            # TODO 3b: post-norm — two lines, each "LayerNorm(residual + sublayer(·))"
            pass  # ← your code here
        return x


# ---------------------------------------------------------------------------
# TODO 4 — parameter count formula
# ---------------------------------------------------------------------------
def block_param_count(d):
    # TODO 4: attention (4 weight matrices + 4 biases) + MLP (2 weights + 2 biases) + 2 LayerNorms (γ, β)
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 5 — copy our weights into PyTorch's layer (matched initialization)
# ---------------------------------------------------------------------------
def to_torch_layer(block, d_model, n_heads):
    ref = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model, dropout=0.0,
                                     activation="gelu", batch_first=True, norm_first=True)
    a = block.attn
    with torch.no_grad():
        # TODO 5: PyTorch packs W_q, W_k, W_v into ONE (3d × d) matrix: in_proj_weight / in_proj_bias.
        #         Fill them with torch.cat([...], dim=0). The rest is given.
        pass  # ← your code here (two lines)
        ref.self_attn.out_proj.load_state_dict(a.W_o.state_dict())
        ref.linear1.load_state_dict(block.fc1.state_dict()); ref.linear2.load_state_dict(block.fc2.state_dict())
        ref.norm1.load_state_dict(block.ln1.state_dict()); ref.norm2.load_state_dict(block.ln2.state_dict())
    return ref


if __name__ == "__main__":
    torch.manual_seed(0)

    # ---- Hand-worked example (Part B) -----------------------------------
    x = torch.tensor([1.0, 2.0, 3.0, 6.0])
    y = layer_norm(x, torch.ones(4), torch.zeros(4))
    print("LN([1,2,3,6]) =", y)
    assert torch.allclose(y, torch.tensor([-1.069, -0.535, 0.0, 1.604]), atol=1e-3), "Compare with Part B"
    X = torch.randn(2, 5, 16); g, b = torch.randn(16), torch.randn(16)
    assert torch.allclose(layer_norm(X, g, b), F.layer_norm(X, (16,), g, b), atol=1e-5)
    print("✓ TODO 1: matches the hand calculation and F.layer_norm")

    B, T, D, H = 2, 7, 32, 4
    blk = TransformerEncoderBlock(D, H)
    x = torch.randn(B, T, D, requires_grad=True)
    out = blk(x)
    assert out.shape == x.shape, "pytest (a): output shape must equal input shape"
    out.pow(2).mean().backward()
    assert x.grad is not None and all(p.grad is not None and p.grad.abs().sum() > 0 for p in blk.parameters())
    print("✓ TODO 2–3: shape preserved (test a) and gradients reach every parameter (test c)")

    n = sum(p.numel() for p in blk.parameters())
    assert block_param_count(D) == n, f"formula gives {block_param_count(D)}, the module has {n}"
    print(f"✓ TODO 4: block params = 12d² + 13d = {n:,} for d={D};  d=768 → {block_param_count(768):,}")

    blk.eval()
    ref = to_torch_layer(blk, D, H).eval()
    x = torch.randn(B, T, D)
    with torch.no_grad():
        diff = (blk(x) - ref(x)).abs().max().item()
    print(f"max |ours − nn.TransformerEncoderLayer| = {diff:.2e}")
    assert diff < 1e-4
    print("✓ TODO 5: your block IS PyTorch's pre-norm encoder layer")

    # ---- Experiment: pre-norm vs post-norm at initialization -------------
    # Gradient norm reaching the FIRST and LAST block of a deep stack.
    torch.manual_seed(1)
    print("\ndepth  norm   ‖∇ first block‖  ‖∇ last block‖  ratio first/last")
    for depth in [2, 6, 12, 24]:
        for nf in [False, True]:
            stack = nn.Sequential(*[TransformerEncoderBlock(D, H, norm_first=nf) for _ in range(depth)])
            x, target = torch.randn(8, 16, D), torch.randn(8, 16, D)
            (stack(x) - target).pow(2).mean().backward()      # regression to a random target
            gn = [math.sqrt(sum(p.grad.pow(2).sum().item() for p in b.parameters())) for b in stack]
            print(f"{depth:>5}  {'pre ' if nf else 'post'}   {gn[0]:14.4f}  {gn[-1]:14.4f}  {gn[0] / gn[-1]:10.2f}")
    # QUESTION (handout): in which variant does the FIRST block get clearly less gradient
    # than the LAST block (ratio well below 1)? Use the "identity highway" picture from
    # the diagram to explain why, and say what that means for learning-rate warm-up.
