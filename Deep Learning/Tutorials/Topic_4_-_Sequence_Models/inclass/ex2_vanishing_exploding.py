"""
AIT-204 · Topic 4 · In-class Exercise 2 — Vanishing and exploding gradients
Time: ~15–20 min   |   Needs: numpy, matplotlib

Backprop through time multiplies one Jacobian per step:
    J_t = dh_t/dh_{t-1} = diag(1 - h_t**2) @ W_hh
    dL/dh_k = (J_{k+1} J_{k+2} ... J_T)^T  dL/dh_T

Fill in every "TODO". Run the file after each TODO.
"""
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)


# ---------------------------------------------------------------------------
# TODO 1 — spectral radius = largest |eigenvalue|
# ---------------------------------------------------------------------------
def spectral_radius(W):
    # TODO 1: use np.linalg.eigvals and take the max absolute value
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 2 — the one-step Jacobian of h_t = tanh(W_xh x_t + W_hh h_{t-1})
# ---------------------------------------------------------------------------
def step_jacobian(h_t, W_hh):
    """h_t: (H,) the NEW state (already passed through tanh). Returns (H,H)."""
    # TODO 2: diag(1 - h_t**2) @ W_hh      (hint: np.diag)
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 3 — gradient-norm clipping
# ---------------------------------------------------------------------------
def clip_grad_norm(g, tau):
    """If ||g||_2 > tau, rescale g so its norm is exactly tau. Keep direction."""
    norm = np.linalg.norm(g)
    # TODO 3: return the clipped gradient (one or two lines)
    return None  # ← your code here


def gradient_norms(W_hh, T=40, use_tanh=True, seed=0):
    """Run T steps forward, then backprop a unit gradient from h_T to every h_k.
    Returns a list: norms[n] = ||dL/dh_{T-n}||  for n = 0..T."""
    rng = np.random.default_rng(seed)
    H = W_hh.shape[0]
    W_xh = rng.normal(0, 0.3, (H, 2))
    h, hs = np.zeros(H), []
    for _ in range(T):
        z = W_xh @ rng.normal(size=2) + W_hh @ h
        h = np.tanh(z) if use_tanh else z
        hs.append(h)
    g = np.ones(H) / np.sqrt(H)            # dL/dh_T with norm 1
    norms = [np.linalg.norm(g)]
    for h_t in reversed(hs):
        J = step_jacobian(h_t, W_hh) if use_tanh else W_hh
        g = J.T @ g                         # one step back in time
        norms.append(np.linalg.norm(g))
    return norms


if __name__ == "__main__":
    # ---- Part B check: the hand-worked example ---------------------------
    W = np.diag([0.5, 1.5])
    g10 = np.linalg.matrix_power(W, 10).T @ np.array([1.0, 1.0])
    print("Linear case, 10 steps back: g_0 =", g10, "  (compare with your hand answer)")

    assert np.isclose(spectral_radius(np.array([[0.5, -1.0], [1.0, 0.5]])), np.sqrt(1.25))
    print("✓ TODO 1: spectral radius works (rotation-and-scale matrix → |0.5 ± i| = 1.118)")

    h = np.array([0.0, 0.9])
    assert np.allclose(step_jacobian(h, np.eye(2)), np.diag([1.0, 0.19]))
    print("✓ TODO 2: Jacobian works — note a saturated unit (h=0.9) passes only 19% of the gradient")

    assert np.allclose(clip_grad_norm(np.array([30.0, 40.0]), 5.0), [3.0, 4.0])
    assert np.allclose(clip_grad_norm(np.array([0.3, 0.4]), 5.0), [0.3, 0.4])
    print("✓ TODO 3: clipping [30, 40] with τ=5 → [3, 4]")

    # ---- Experiment: gradient norm vs. distance back in time -------------
    rng = np.random.default_rng(1)
    H = 16
    Q = np.linalg.qr(rng.normal(size=(H, H)))[0]     # orthogonal: all |λ| = 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, use_tanh in zip(axes, [False, True]):
        for rho in [0.7, 1.0, 1.4]:
            W_hh = rho * Q
            ax.semilogy(gradient_norms(W_hh, use_tanh=use_tanh),
                        label=f"ρ(W_hh) = {spectral_radius(W_hh):.2f}")
        ax.set_title("linear RNN (no tanh)" if not use_tanh else "tanh RNN")
        ax.set_xlabel("steps back in time  T − k"); ax.grid(alpha=.3); ax.legend()
    axes[0].set_ylabel("‖∂L/∂h_k‖")
    plt.tight_layout(); plt.savefig("ex2_gradient_norms.png", dpi=120)
    print("saved ex2_gradient_norms.png")
    # QUESTIONS (handout):
    #  1. In the linear panel, what slope does each line have on the log axis? Why?
    #  2. In the tanh panel, why does ρ = 1.4 explode much less (or not at all)?
    #  3. Which fix — clipping or gating — addresses which failure, and why?
