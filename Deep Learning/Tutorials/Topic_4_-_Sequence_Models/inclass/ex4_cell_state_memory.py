"""
AIT-204 · Topic 4 · In-class Exercise 4 — Cell state flowing through time
Time: ~15–20 min   |   Needs: numpy, matplotlib

A "key" value ĉ = 1 is written into the cell at t = 3 (input gate i = 1).
Afterwards the input gate (mostly) closes and the forget gate f decides how
long the key survives:      c_t = f * c_{t-1} + i_t * ĉ_t

Fill in every "TODO". Run the file after each TODO.
"""
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# TODO 1 — simulate the scalar cell state
# ---------------------------------------------------------------------------
def simulate_cell(f, T=40, key_t=3, leak_i=0.0, seed=0):
    """Returns c[0..T]. At t == key_t: i = 1, ĉ = 1.  Other steps: i = leak_i,
    ĉ = random noise in (-1, 1) (distractor inputs)."""
    rng = np.random.default_rng(seed)
    c = np.zeros(T + 1)
    for t in range(1, T + 1):
        if t == key_t:
            i, c_hat = 1.0, 1.0
        else:
            i, c_hat = leak_i, rng.uniform(-1, 1)
        # TODO 1: the LSTM cell-state update
        c[t] = 0.0  # ← your code here (replace 0.0)
    return c


# ---------------------------------------------------------------------------
# TODO 2 — half-life of the memory: smallest n with f**n = 1/2
# ---------------------------------------------------------------------------
def half_life(f):
    # TODO 2: solve f**n = 0.5 for n (use np.log)
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 3 — forget gate needed to keep fraction r after n steps
# ---------------------------------------------------------------------------
def required_f(r, n):
    # TODO 3: solve f**n >= r for f
    return None  # ← your code here


def vanilla_rnn_memory(w=0.6, u=1.5, T=40, key_t=3):
    """Scalar RNN h = tanh(w*h + u*x) with x = 1 only at the key step."""
    h = np.zeros(T + 1)
    for t in range(1, T + 1):
        h[t] = np.tanh(w * h[t - 1] + u * (1.0 if t == key_t else 0.0))
    return h


if __name__ == "__main__":
    c = simulate_cell(0.9)
    print("c_10 with f = 0.9:", round(c[10], 4), "  (hand answer: 0.9**7)")
    assert np.isclose(c[10], 0.9 ** 7)
    print("✓ TODO 1")

    assert np.isclose(half_life(0.9), 6.579, atol=1e-3) and np.isclose(half_life(0.99), 68.97, atol=1e-2)
    print(f"✓ TODO 2: half-life f=0.90 → {half_life(0.9):.2f} steps,  f=0.99 → {half_life(0.99):.1f} steps")

    assert np.isclose(required_f(0.5, 100), 0.99309, atol=1e-5)
    print(f"✓ TODO 3: keep ≥ 50% after 100 steps → f ≥ {required_f(0.5, 100):.5f}")

    # ---- The gradient is the same factor (numerical check) ---------------
    # TODO 4: estimate ∂c_T/∂c_3 by finite differences: nudge c[3] by eps and
    # re-run the recurrence from t = 4 to T with i = 0. Compare with f**(T-3).
    f, T, eps = 0.95, 30, 1e-6
    def run_from(c3):
        c = c3
        for _ in range(4, T + 1):
            c = f * c          # i = 0 after the key
        return c
    grad_fd = None  # ← your code here  (use run_from and eps)
    print(f"✓ TODO 4: finite-difference ∂c_T/∂c_3 = {grad_fd:.5f}   f**(T-3) = {f ** (T - 3):.5f}")

    # ---- Experiment: plot memory for several gate settings ---------------
    t = np.arange(41)
    plt.figure(figsize=(11, 4.5))
    for f in [0.99, 0.9, 0.6]:
        plt.plot(t, simulate_cell(f), lw=2, label=f"LSTM f = {f}, input gate closed")
    plt.plot(t, simulate_cell(0.99, leak_i=0.2), lw=2, ls=":", label="LSTM f = 0.99, input gate leaks (i = 0.2)")
    plt.plot(t, vanilla_rnn_memory(), "k--", lw=1.5, label="vanilla RNN  h = tanh(0.6h + 1.5x)")
    plt.axvline(3, color="g", ls=":", lw=1)
    plt.xlabel("time step t"); plt.ylabel("stored value"); plt.grid(alpha=.3)
    plt.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.title("How long does the key written at t = 3 survive?")
    plt.tight_layout(); plt.savefig("ex4_cell_state.png", dpi=120)
    print("saved ex4_cell_state.png")
    # QUESTIONS (handout):
    #  1. Why is the dotted curve (leaky input gate) noisy even though f = 0.99?
    #  2. In one sentence: why is the LSTM's memory easier to control than the RNN's?
