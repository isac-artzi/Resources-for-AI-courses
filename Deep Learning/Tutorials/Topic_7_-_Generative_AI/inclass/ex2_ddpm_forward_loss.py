"""
AIT-204 · Topic 7 · In-class Exercise 2 — DDPM, part 1: the noise schedule, the one-jump forward process, and the ε-prediction loss
Time: ~15–20 min   |   Needs: torch   |   Runs in ~25 s on a laptop CPU, downloads nothing

    The data   : 2-D points from a ring of 8 Gaussian "islands" (so you can see every distribution as a scatter plot)
    Forward    : x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε        (fixed, no parameters)
    Loss       : ‖ ε − ε_θ(x_t, t) ‖²                       (pick t, pick x_0, pick ε, predict ε)

Fill in every "TODO". The asserts check your code against the Part B hand calculations.
Exercise 3 uses exactly the same schedule and network to run the process in reverse.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

T = 1000


# ---- Given: the dataset -----------------------------------------------------
def make_ring(n, seed, radius=4.0, spread=0.25, k=8):
    """n points from k Gaussians placed evenly on a circle. Returns (points (n, 2), island index (n,))."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, k, (n,), generator=g)
    ang = 2 * math.pi * idx.float() / k
    centre = radius * torch.stack([torch.cos(ang), torch.sin(ang)], 1)
    return centre + spread * torch.randn(n, 2, generator=g), idx


# ---------------------------------------------------------------------------
# TODO 1 — the linear variance schedule and ᾱ_t
# ---------------------------------------------------------------------------
def linear_schedule(T=T, beta_1=1e-4, beta_T=0.02):
    """Return (betas, alpha_bar), both shape (T,). betas go linearly from beta_1 to beta_T (torch.linspace).
    alpha_bar[t] = ∏_{s ≤ t} (1 − betas[s])  → torch.cumprod.  Index t runs 0 … T−1."""
    # TODO 1: two lines
    betas = alpha_bar = None  # ← your code here
    return betas, alpha_bar


def cosine_schedule(T=T, s=0.008):
    """Given (Nichol & Dhariwal, 2021): ᾱ_t follows a squared cosine, so signal fades more evenly."""
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999).float()
    return betas, torch.cumprod(1 - betas, dim=0)


# ---------------------------------------------------------------------------
# TODO 2 — jump straight from x_0 to x_t
# ---------------------------------------------------------------------------
def q_sample(x0, t, eps, alpha_bar):
    """x0: (B, 2)   t: (B,) integer timesteps   eps: (B, 2) standard normal noise.
    Return x_t = √ᾱ_t · x0 + √(1 − ᾱ_t) · eps.  Tip: ab = alpha_bar[t][:, None] makes the shapes line up."""
    # TODO 2: two lines
    return None  # ← your code here


# ---- Given: the noise-prediction network ε_θ(x_t, t) -------------------------
def time_embedding(t, dim=32):
    """Sinusoidal embedding of the timestep, the same idea as Topic 5's positional encoding."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


class EpsNet(nn.Module):
    def __init__(self, n_classes=0, width=128):
        super().__init__()
        self.n_classes = n_classes
        self.cls = nn.Embedding(n_classes + 1, 32) if n_classes else None      # index n_classes = "no label" (∅)
        self.net = nn.Sequential(nn.Linear(2 + 32 + (32 if n_classes else 0), width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 2))

    def forward(self, x, t, c=None):
        h = [x, time_embedding(t)]
        if self.cls is not None:
            if c is None:
                c = torch.full((len(x),), self.n_classes, dtype=torch.long)
            h.append(self.cls(c))
        return self.net(torch.cat(h, dim=1))


# ---------------------------------------------------------------------------
# TODO 3 — the simple DDPM loss
# ---------------------------------------------------------------------------
def ddpm_loss(model, x0, alpha_bar, gen=None):
    """1) t ~ Uniform{0 … T−1} for each example (torch.randint(0, len(alpha_bar), (B,), generator=gen))
       2) eps ~ N(0, I)  (torch.randn(x0.shape, generator=gen))
       3) x_t = q_sample(x0, t, eps, alpha_bar)
       4) return F.mse_loss(model(x_t, t), eps)"""
    B = len(x0)
    # TODO 3: four lines
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 4 — when is the signal half gone?
# ---------------------------------------------------------------------------
def half_signal_step(alpha_bar):
    """SNR(t) = ᾱ_t / (1 − ᾱ_t). Return the first index t at which SNR(t) < 1 (i.e. ᾱ_t < 0.5), as an int.
    Tip: (alpha_bar < 0.5).nonzero()[0]"""
    # TODO 4: one line
    return None  # ← your code here


def train(model, alpha_bar, X, steps=3000, seed=0, labels=None, p_drop=0.1):
    """Given. With labels, drops the label 10% of the time (classifier-free guidance training, used in Exercise 3)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    log = []
    for step in range(steps):
        i = torch.randint(0, len(X), (512,), generator=gen)
        x0 = X[i]
        if labels is None:
            loss = ddpm_loss(model, x0, alpha_bar, gen)
        else:
            c = labels[i].clone()
            c[torch.rand(len(c), generator=gen) < p_drop] = model.n_classes          # the ∅ label
            t = torch.randint(0, len(alpha_bar), (len(x0),), generator=gen)
            eps = torch.randn(x0.shape, generator=gen)
            loss = F.mse_loss(model(q_sample(x0, t, eps, alpha_bar), t, c), eps)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == steps - 1:
            log.append(round(loss.item(), 3))
    return log


if __name__ == "__main__":
    # ---- TODO 1: the schedule --------------------------------------------------
    betas, ab = linear_schedule()
    print(f"β_1 = {betas[0]:.1e}   β_T = {betas[-1]:.3f}   ᾱ_T = {ab[-1]:.2e}")
    assert betas.shape == (T,) and abs(betas[0] - 1e-4) < 1e-9 and abs(betas[-1] - 0.02) < 1e-9
    assert abs(ab[-1].item() - math.exp(-10.05)) / math.exp(-10.05) < 0.1
    b3, ab3 = linear_schedule(T=3, beta_1=0.02, beta_T=0.02)
    assert abs(ab3[-1] - 0.98 ** 3) < 1e-6
    print("✓ TODO 1: ᾱ_T ≈ e^(−Σβ) ≈ e^(−10.05) ≈ 4e-5 → x_T is pure noise; constant β = 0.02 gives ᾱ_3 = 0.941")

    # ---- TODO 2: the Part B jump --------------------------------------------------
    xt = q_sample(torch.tensor([[2.0, 0.0]]), torch.tensor([2]), torch.tensor([[-1.0, 0.0]]), ab3)
    print(f"x_3 = {xt[0, 0].item():.3f}")
    assert abs(xt[0, 0].item() - 1.697) < 1e-3
    X, _ = make_ring(20000, seed=1)
    xT = q_sample(X, torch.full((len(X),), T - 1), torch.randn_like(X), ab)
    print(f"x_T over 20,000 points: mean ({xT.mean(0)[0]:+.3f}, {xT.mean(0)[1]:+.3f})   std ({xT.std(0)[0]:.3f}, {xT.std(0)[1]:.3f})")
    assert xT.mean(0).abs().max() < 0.05 and (xT.std(0) - 1).abs().max() < 0.05
    print("✓ TODO 2: one jump from x_0 to x_t; at t = T the ring is indistinguishable from N(0, I)")

    # ---- TODO 4: linear vs cosine --------------------------------------------
    _, ab_cos = cosine_schedule()
    h_lin, h_cos = half_signal_step(ab), half_signal_step(ab_cos)
    print(f"half the signal is gone at t = {h_lin} (linear)   t = {h_cos} (cosine)")
    assert 250 < h_lin < 300 and 480 < h_cos < 520
    print("✓ TODO 4: the linear schedule destroys the signal early and wastes its last ~400 steps on noise; cosine spreads it out")

    # ---- TODO 3: train ε_θ ---------------------------------------------------
    model = EpsNet()
    with torch.no_grad():
        base = ddpm_loss(model, X[:4096], ab, torch.Generator().manual_seed(5)).item()
    print(f"untrained loss {base:.3f}  (predicting ε = 0 would score E‖ε‖²/2 = 1.0)")
    print("training ε_θ for 3,000 steps (about 20 s) …")
    log = train(model, ab, X)
    print("loss every 500 steps:", log)
    with torch.no_grad():
        final = ddpm_loss(model, X[:4096], ab, torch.Generator().manual_seed(5)).item()
        # does the network actually know where the clean point is?  x̂_0 = (x_t − √(1−ᾱ) ε̂) / √ᾱ
        t = torch.full((4096,), 150)
        eps = torch.randn(4096, 2, generator=torch.Generator().manual_seed(6))
        x_t = q_sample(X[:4096], t, eps, ab)
        a = ab[150]
        x0_hat = (x_t - (1 - a).sqrt() * model(x_t, t)) / a.sqrt()
        err_naive = (x_t / a.sqrt() - X[:4096]).norm(dim=1).mean().item()
        err_model = (x0_hat - X[:4096]).norm(dim=1).mean().item()
    print(f"trained loss {final:.3f}")
    print(f"at t = 150: ‖x_t/√ᾱ − x_0‖ = {err_naive:.3f}    ‖x̂_0 − x_0‖ = {err_model:.3f}")
    assert final < 0.6 and err_model < 0.6 * err_naive
    print("✓ TODO 3: ε_θ learned the noise; subtracting it recovers a far better guess of the clean point")
    torch.save(model.state_dict(), "eps_net_ring.pt")
    print("saved eps_net_ring.pt (Exercise 3 can reuse it)")

    # ---- Part D (bridge to GenStudio) ----------------------------------------
    # QUESTION (handout): DQ 2 asks you to explain to a classmate why the DDPM loss "ends up" as a plain MSE on noise.
    # Write that explanation in four sentences, using the words: forward process, closed form, ε, and x̂_0.
    # Then: GenStudio's runs.hyperparameters for your DDPM must let someone rebuild THIS schedule exactly.
    # List the keys you would store (hint: at least four).
