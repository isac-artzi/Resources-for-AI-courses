"""
AIT-204 · Topic 4 · In-class Exercise 3 — The LSTM cell: three gates
Time: ~15–20 min   |   Needs: numpy

All four gate pre-activations come from ONE matrix multiply on [h_{t-1}; x_t]:
    z = W @ [h_prev; x_t] + b        W: (4H, H+d)   z: (4H,)
    z is split in the order  [ i | f | g | o ]   (the same order PyTorch uses)
    i = σ(z_i)   f = σ(z_f)   ĉ = tanh(z_g)   o = σ(z_o)
    c_t = f ⊙ c_prev + i ⊙ ĉ
    h_t = o ⊙ tanh(c_t)

Fill in every "TODO". Run the file after each TODO.
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# TODO 1–4 — one LSTM step
#   z = W @ [h_prev; x_t] + b,  W: (4H, H+d);  z is split in the order [ i | f | g | o ]
# ---------------------------------------------------------------------------
def lstm_step(x_t, h_prev, c_prev, W, b):
    H = h_prev.shape[0]
    # TODO 1: concatenate [h_prev; x_t] and compute z = W @ v + b
    z = None  # ← your code here
    # TODO 2: split z into four chunks of size H (hint: np.split(z, 4))
    z_i, z_f, z_g, z_o = None, None, None, None  # ← your code here
    # TODO 3: apply the right nonlinearity to each chunk
    i = None  # ← your code here
    f = None  # ← your code here
    c_hat = None  # ← your code here
    o = None  # ← your code here
    # TODO 4: new cell state and new hidden state (element-wise products: *)
    c_t = None  # ← your code here
    h_t = None  # ← your code here
    return h_t, c_t, dict(i=i, f=f, c_hat=c_hat, o=o)


# ---------------------------------------------------------------------------
# TODO 5 — parameter counts
# ---------------------------------------------------------------------------
def lstm_params(d, H):
    # TODO 5a: entries of W (4H x (H+d)) plus b (4H)
    return None  # ← your code here


def rnn_params(d, H):
    # TODO 5b: vanilla RNN from Exercise 1
    return None  # ← your code here


def logit(p):
    """Inverse of the sigmoid: σ(logit(p)) = p."""
    return np.log(p / (1 - p))


if __name__ == "__main__":
    # ---- Check 1: reproduce the hand calculation (Part B) ----------------
    # With W = 0 the gates are set purely by the bias, so we can dial in
    # exactly the gate values used on the handout.
    H, d = 1, 1
    W = np.zeros((4 * H, H + d))
    b = np.array([logit(0.2), logit(0.9), np.arctanh(0.8), logit(0.7)])  # i, f, g, o
    h, c, g = lstm_step(np.array([0.0]), np.array([0.0]), np.array([0.5]), W, b)
    print("gates:", {k: float(v[0]) for k, v in g.items()})
    print("c_t =", c, " h_t =", h)
    assert np.allclose(c, 0.61) and np.allclose(h, 0.3809, atol=1e-3)
    print("✓ TODO 1–4: matches the hand calculation  c_t = 0.61, h_t ≈ 0.381")

    # ---- Check 2: parameter counts ---------------------------------------
    assert lstm_params(3, 2) == 48 and rnn_params(3, 2) == 12
    print(f"✓ TODO 5: d=3,H=2 → LSTM {lstm_params(3, 2)} vs RNN {rnn_params(3, 2)} parameters;"
          f"  d=300,H=512 → LSTM {lstm_params(300, 512):,}")

    # ---- Check 3: shapes with a real-sized cell --------------------------
    rng = np.random.default_rng(0)
    H, d = 4, 3
    W = rng.normal(0, 0.5, (4 * H, H + d)); b = np.zeros(4 * H)
    h, c = np.zeros(H), np.zeros(H)
    for t in range(5):
        h, c, g = lstm_step(rng.normal(size=d), h, c, W, b)
    assert h.shape == (H,) and c.shape == (H,) and np.all(np.abs(h) < 1)
    print("✓ shapes OK — h:", h, " c:", c)

    # ---- Experiment: what do the gates DO? --------------------------------
    # TODO 6: choose bias values (keep W = 0) that make the cell
    #   (a) COPY:  keep c_prev exactly, ignore the new candidate
    #   (b) RESET: throw away c_prev, store the candidate ĉ = 0.8
    # Order is [b_i, b_f, b_g, b_o]. Use large magnitudes (e.g. ±10) to push σ to ≈0 or ≈1.
    W = np.zeros((4, 2))
    b_copy = None  # ← your code here
    b_reset = None  # ← your code here
    for name, bb in [("COPY ", b_copy), ("RESET", b_reset)]:
        _, c, _ = lstm_step(np.zeros(1), np.zeros(1), np.array([0.5]), W, bb)
        print(f"{name}: c_prev = 0.5  →  c_t = {c[0]:.4f}")
    # QUESTION (handout): which gate decides the COPY behaviour, and why does
    # a value of f ≈ 1 matter so much for gradients (Exercise 2)?
