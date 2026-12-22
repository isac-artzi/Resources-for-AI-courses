"""
AIT-204 · Topic 4 · In-class Exercise 1 — A vanilla RNN, unrolled
Time: ~15–20 min   |   Needs: numpy (matplotlib optional)

Model:  h_t = tanh(W_xh @ x_t + W_hh @ h_{t-1} + b)

Fill in every "TODO". Run the file after each TODO — the checks tell you
when you are right.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)


# ---------------------------------------------------------------------------
# TODO 1 — one time step of the recurrence
# ---------------------------------------------------------------------------
def rnn_step(x_t, h_prev, W_xh, W_hh, b):
    """x_t: (d,), h_prev: (H,), W_xh: (H,d), W_hh: (H,H), b: (H,)  ->  h_t: (H,)"""
    # TODO 1: apply the affine map, then tanh (one line)
    h_t = None  # ← your code here
    return h_t


# ---------------------------------------------------------------------------
# TODO 2 — unroll over the whole sequence (the SAME weights at every step)
# ---------------------------------------------------------------------------
def rnn_forward(X, h0, W_xh, W_hh, b):
    """X: (T,d) sequence, h0: (H,)  ->  Hs: (T,H), row t = h_{t+1}"""
    h = h0
    states = []
    for x_t in X:
        # TODO 2a: update h with rnn_step
        h = None  # ← your code here
        # TODO 2b: store a copy of h in `states`
        pass  # ← your code here
    return np.array(states)


# ---------------------------------------------------------------------------
# TODO 3 — parameter count (should NOT depend on T)
# ---------------------------------------------------------------------------
def count_params(d, H):
    # TODO 3: entries in W_xh + W_hh + b
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 4 — block-matrix view: one matrix acting on [h_{t-1}; x_t]
# ---------------------------------------------------------------------------
def rnn_step_concat(x_t, h_prev, W_xh, W_hh, b):
    # TODO 4a: build W = [W_hh  W_xh]  (shape H x (H+d)) with np.hstack
    W = None  # ← your code here
    # TODO 4b: build v = [h_prev; x_t]  (shape H+d) with np.concatenate
    v = None  # ← your code here
    return np.tanh(W @ v + b)


if __name__ == "__main__":
    # ---- The hand-worked example (Part B on the handout) -----------------
    W_xh = np.array([[1.0], [0.5]])          # H=2, d=1
    W_hh = np.array([[0.5, -1.0], [1.0, 0.5]])
    b = np.zeros(2)
    h0 = np.zeros(2)
    X = np.array([[1.0], [0.0], [0.0]])      # x1 = 1, then silence

    Hs = rnn_forward(X, h0, W_xh, W_hh, b)
    print("h1, h2, h3 =\n", Hs)
    hand = np.array([[0.762, 0.462], [-0.081, 0.759]])
    assert np.allclose(Hs[:2], hand, atol=2e-3), "Compare with your hand calculation for h1 and h2"
    print("✓ TODO 1–2: matches the hand calculation")

    assert count_params(3, 4) == 32 and count_params(1, 2) == 8
    print("✓ TODO 3: params(d=3,H=4) =", count_params(3, 4), "for ANY sequence length T")

    assert np.allclose(rnn_step_concat(X[0], h0, W_xh, W_hh, b), Hs[0])
    print("✓ TODO 4: [W_hh W_xh]·[h; x] gives the same h_t")

    # ---- Experiment: how much does h_T still "remember" x_1? -------------
    # Perturb x_1 by eps and measure ||Δh_T|| for growing T.
    rng = np.random.default_rng(0)
    d, H, eps = 3, 8, 1e-4
    W_xh = rng.normal(0, 0.5, (H, d))
    b = np.zeros(H)
    for scale in [0.5, 1.0, 2.0]:
        W_hh = scale * np.linalg.qr(rng.normal(size=(H, H)))[0]   # orthogonal × scale
        row = []
        for T in [1, 5, 10, 20, 40]:
            X = rng.normal(size=(T, d))
            Xp = X.copy(); Xp[0] += eps
            dh = np.linalg.norm(rnn_forward(Xp, np.zeros(H), W_xh, W_hh, b)[-1]
                                - rnn_forward(X, np.zeros(H), W_xh, W_hh, b)[-1]) / eps
            row.append(f"T={T:>2}: {dh:9.2e}")
        print(f"‖W_hh‖ scale {scale}:  " + "  ".join(row))
    # QUESTION (write your answer on the handout): what happens to the
    # influence of x_1 on h_T as T grows? Does the scale of W_hh matter?
