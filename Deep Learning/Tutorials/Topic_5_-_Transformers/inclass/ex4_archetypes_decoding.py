"""
AIT-204 · Topic 5 · In-class Exercise 4 — Three archetypes: masks, the KV cache, and decoding
Time: ~15–20 min (+ optional Part D at home)   |   Needs: torch  (Part D: transformers)

    encoder (BERT)  : bidirectional self-attention      — every token sees every token
    decoder (GPT)   : causal self-attention              — token t sees tokens 0 … t
    enc–dec (T5)    : causal self-attn + CROSS-attention — Q from decoder, K and V from encoder

Fill in every "TODO". Part D times the three Hugging Face pipelines exactly the way the
TrioFormer FastAPI endpoints should before logging latency_ms to Supabase.
"""
import math
import statistics
import time

import torch
import torch.nn as nn

torch.set_printoptions(precision=3, sci_mode=False)


# ---- Given: multi-head attention from Exercise 1 (compact version) --------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.h = n_heads
        self.W_q, self.W_k, self.W_v, self.W_o = (nn.Linear(d_model, d_model) for _ in range(4))

    def split(self, t):
        B, T, D = t.shape
        return t.view(B, T, self.h, D // self.h).transpose(1, 2)

    def attend(self, q, k, v, mask=None):
        s = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        if mask is not None:
            s = s.masked_fill(~mask, float("-inf"))
        w = s.softmax(-1)
        B, H, Tq, dk = q.shape
        return self.W_o((w @ v).transpose(1, 2).reshape(B, Tq, H * dk)), w

    def forward(self, x_q, x_kv=None, mask=None):
        x_kv = x_q if x_kv is None else x_kv
        return self.attend(self.split(self.W_q(x_q)), self.split(self.W_k(x_kv)),
                           self.split(self.W_v(x_kv)), mask)


# ---------------------------------------------------------------------------
# TODO 1 — the causal mask
# ---------------------------------------------------------------------------
def causal_mask(T):
    """Bool (T, T); entry [i, j] is True when query i may attend to key j (j ≤ i)."""
    # TODO 1: one line with torch.tril and torch.ones(..., dtype=torch.bool)
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 3 — one decoding step with a KV cache
# ---------------------------------------------------------------------------
def step_with_cache(mha, x_t, cache):
    """x_t: (B, 1, d) — the ONE new token.  cache: dict with 'k', 'v' of shape (B, H, t, d_k) or None.
    Computes q, k, v for the new token only, appends k, v to the cache, attends over the cache."""
    q, k, v = mha.split(mha.W_q(x_t)), mha.split(mha.W_k(x_t)), mha.split(mha.W_v(x_t))
    # TODO 3: append the new k and v to the cache along the TIME axis (dim=2), then attend.
    #         No mask is needed — the cache only holds the past and present.
    pass  # ← your code here (two lines: update cache["k"], cache["v"])
    out, _ = mha.attend(q, cache["k"], cache["v"])
    return out


# ---------------------------------------------------------------------------
# TODO 4 — turning logits into a token: temperature, top-k, top-p
# ---------------------------------------------------------------------------
def next_token_probs(logits, temperature=1.0, top_k=None, top_p=None):
    """logits: (V,).  Returns the probability vector actually sampled from."""
    # TODO 4a: temperature — divide the logits, then softmax
    probs = None  # ← your code here
    if top_k is not None:
        kth = torch.topk(probs, top_k).values[-1]
        probs = torch.where(probs >= kth, probs, torch.zeros_like(probs))
    if top_p is not None:
        sorted_p, idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=0)
        # TODO 4b: keep the SMALLEST prefix whose cumulative probability reaches top_p.
        #          A token is kept if the mass BEFORE it is still < top_p:  (cum − sorted_p) < top_p
        keep_sorted = None  # ← your code here
        keep = torch.zeros_like(probs, dtype=torch.bool)
        keep[idx[keep_sorted]] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
    return probs / probs.sum()


if __name__ == "__main__":
    torch.manual_seed(0)
    D, H, T = 32, 4, 6
    mha = MultiHeadAttention(D, H).eval()

    # ---- TODO 1 ------------------------------------------------------------
    print("causal_mask(4) =\n", causal_mask(4).int())
    assert torch.equal(causal_mask(4).int(), torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]))
    print("✓ TODO 1: lower-triangular, matches Part B")

    # ---- TODO 2 — encoder vs decoder: can position 2 "see" token 4? -------------
    x = torch.randn(1, T, D)
    x_edit = x.clone(); x_edit[0, 4] += 5.0           # change ONE future token
    with torch.no_grad():
        # TODO 2: run mha on x and x_edit, once bidirectionally (mask=None) and once causally
        #         (mask=causal_mask(T)). Set each flag to True if output position 2 changed.
        enc_changed = None  # ← your code here
        dec_changed = None  # ← your code here
    assert enc_changed is True and dec_changed is False
    print("✓ TODO 2: BERT-style position 2 sees the future; GPT-style position 2 does not")

    # Cross-attention (T5 decoder): queries from 3 decoder positions, keys/values from 6 encoder positions
    with torch.no_grad():
        out, w = mha(torch.randn(1, 3, D), x_kv=x)
    print(f"cross-attention: out {tuple(out.shape)}, weights {tuple(w.shape)}  (B, H, T_dec, T_enc)")

    # ---- TODO 3 — KV cache gives the SAME answer as full causal attention ------
    with torch.no_grad():
        full, _ = mha(x, mask=causal_mask(T))
        cache = {"k": None, "v": None}
        inc = torch.cat([step_with_cache(mha, x[:, t:t + 1], cache) for t in range(T)], dim=1)
    assert cache["k"].shape == (1, H, T, D // H)
    assert torch.allclose(full, inc, atol=1e-5)
    print("✓ TODO 3: token-by-token with a KV cache == full causal attention")

    # ---- TODO 4 — decoding knobs on the Part B logits ---------------------------
    z = torch.tensor([2.0, 1.0, 0.0, -1.0])
    for kw in [dict(), dict(temperature=0.5), dict(top_k=2), dict(top_p=0.9)]:
        print(f"{str(kw):<22} → {next_token_probs(z, **kw)}")
    assert torch.allclose(next_token_probs(z), torch.tensor([0.644, 0.237, 0.087, 0.032]), atol=1e-3)
    assert torch.allclose(next_token_probs(z, temperature=0.5), torch.tensor([0.865, 0.117, 0.016, 0.002]), atol=1e-3)
    assert torch.allclose(next_token_probs(z, top_p=0.9), torch.tensor([0.665, 0.245, 0.090, 0.0]), atol=1e-3)
    print("✓ TODO 4: matches the hand calculation (greedy would always pick token 0)")

    # ---- Part D (optional, needs `pip install transformers` + ~1.2 GB download) --
    RUN_HF = False
    if RUN_HF:
        from transformers import pipeline
        text = ("Transformers replaced recurrence with attention, letting every token look at "
                "every other token in parallel. This made training on huge corpora practical.")
        lanes = {
            "bert_fillmask": (pipeline("fill-mask", model="bert-base-uncased"),
                              "Transformers replaced recurrence with [MASK]."),
            "gpt2_continue": (pipeline("text-generation", model="gpt2"), text),
            "t5_summarize": (pipeline("summarization", model="t5-small"), text),
        }
        for name, (pipe, inp) in lanes.items():
            pipe(inp)                                  # warm-up: first call is never representative
            ms = []
            for _ in range(5):
                t0 = time.perf_counter()
                result = pipe(inp, max_new_tokens=30) if name == "gpt2_continue" else pipe(inp)
                ms.append((time.perf_counter() - t0) * 1000)
            print(f"{name:<14} median latency_ms = {statistics.median(ms):7.1f}   → {str(result[0])[:70]}…")
    # QUESTION (handout): which lane is slowest, and which architectural fact from
    # today (bidirectional single pass vs. one decoder pass per generated token)
    # explains it? That sentence belongs in your TrioFormer engineering report.
