"""
AIT-204 · Topic 7 · In-class Exercise 3 — DDPM, part 2: run it backwards. The DDPM step, the DDIM shortcut, classifier-free guidance, and a seed you can audit
Time: ~15–20 min   |   Needs: torch   |   Runs in ~30 s on a laptop CPU, downloads nothing

    DDPM step  : x_{t−1} = (x_t − β_t/√(1−ᾱ_t) · ε̂) / √α_t  +  √β_t · z          (1,000 network calls per sample)
    DDIM step  : x̂_0 = (x_t − √(1−ᾱ_t) ε̂)/√ᾱ_t ;   x_{t'} = √ᾱ_{t'} x̂_0 + √(1−ᾱ_{t'}) ε̂   (skip from t to any t' < t)
    Guidance   : ε̂ = (1 + w) · ε_θ(x, t, c) − w · ε_θ(x, t, ∅)

Fill in every "TODO". The schedule, network and training loop are the ones from Exercise 2,
copied here so this file runs on its own.
"""
import math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

T = 1000
CENTRES = 4.0 * torch.stack([torch.cos(2 * math.pi * torch.arange(8) / 8), torch.sin(2 * math.pi * torch.arange(8) / 8)], 1)


# ---- Given (from Exercise 2) --------------------------------------------------
def make_ring(n, seed, spread=0.25):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 8, (n,), generator=g)
    return CENTRES[idx] + spread * torch.randn(n, 2, generator=g), idx


def linear_schedule(T=T, beta_1=1e-4, beta_T=0.02):
    betas = torch.linspace(beta_1, beta_T, T)
    return betas, torch.cumprod(1 - betas, dim=0)


def time_embedding(t, dim=32):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


class EpsNet(nn.Module):
    def __init__(self, n_classes=0, width=128):
        super().__init__()
        self.n_classes = n_classes
        self.cls = nn.Embedding(n_classes + 1, 32) if n_classes else None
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


def train(model, alpha_bar, X, labels=None, steps=3000, seed=0, p_drop=0.1):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (512,), generator=gen)
        x0 = X[i]
        t = torch.randint(0, T, (len(x0),), generator=gen)
        eps = torch.randn(x0.shape, generator=gen)
        ab = alpha_bar[t][:, None]
        c = None
        if labels is not None:
            c = labels[i].clone()
            c[torch.rand(len(c), generator=gen) < p_drop] = model.n_classes    # drop the label 10% of the time
        loss = F.mse_loss(model(ab.sqrt() * x0 + (1 - ab).sqrt() * eps, t, c), eps)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model


# ---------------------------------------------------------------------------
# TODO 1 — classifier-free guidance: mix a conditional and an unconditional prediction
# ---------------------------------------------------------------------------
def guided_eps(model, x, t, c=None, w=0.0):
    """If c is None (unconditional model or no class asked for), return model(x, t).
    Otherwise return (1 + w) · model(x, t, c) − w · model(x, t, None).   (model(x, t, None) is the ∅ prediction.)"""
    if c is None:
        return model(x, t)
    # TODO 1: one line
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 2 — one ancestral DDPM step, t → t − 1
# ---------------------------------------------------------------------------
def ddpm_step(x_t, t, eps_hat, betas, alpha_bar, gen):
    """t is a Python int. α_t = 1 − β_t.
         mean = (x_t − β_t / √(1 − ᾱ_t) · eps_hat) / √α_t
         if t > 0: return mean + √β_t · z,  z = torch.randn(x_t.shape, generator=gen)
         else:     return mean            (the last step adds no noise)"""
    beta, ab = betas[t], alpha_bar[t]
    # TODO 2: three or four lines
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 3 — one deterministic DDIM step, t → t_prev (any earlier step; t_prev = −1 means "finish")
# ---------------------------------------------------------------------------
def ddim_step(x_t, t, t_prev, eps_hat, alpha_bar):
    """x̂_0 = (x_t − √(1 − ᾱ_t) · eps_hat) / √ᾱ_t
       if t_prev < 0: return x̂_0
       return √ᾱ_{t_prev} · x̂_0 + √(1 − ᾱ_{t_prev}) · eps_hat        (η = 0: no fresh noise at all)"""
    ab = alpha_bar[t]
    # TODO 3: three or four lines
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 4 — the DDIM sampler: which timesteps to visit, and a seed that makes it reproducible
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_ddim(model, alpha_bar, n, steps, seed, c=None, w=0.0, keep_every=None):
    """Visit `steps` timesteps from T−1 down to 0, evenly spaced:
           ts = torch.linspace(T − 1, 0, steps).round().long().tolist()
       Start from x = torch.randn(n, 2, generator=gen) with gen = torch.Generator().manual_seed(seed).
       For each position k: t = ts[k], t_prev = ts[k + 1] if there is one, else −1;
       eps = guided_eps(model, x, torch.full((n,), t), c, w);  x = ddim_step(x, t, t_prev, eps, alpha_bar).
       Returns x (and, if keep_every is set, the list of intermediate x every keep_every steps)."""
    gen = torch.Generator().manual_seed(seed)
    traj = []
    # TODO 4: build ts, draw x_T, loop
    x = None  # ← your code here
    return (x, traj) if keep_every else x


@torch.no_grad()
def sample_ddpm(model, betas, alpha_bar, n, seed, c=None, w=0.0):
    """Given: the full 1,000-step ancestral sampler, built on your ddpm_step."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=gen)
    for t in range(T - 1, -1, -1):
        x = ddpm_step(x, t, guided_eps(model, x, torch.full((n,), t), c, w), betas, alpha_bar, gen)
    return x


def score(x):
    """Given. precision = share of samples within 0.75 of an island centre (3 σ);
    coverage = islands holding at least 2% of samples; nearest = island index of each sample."""
    d = torch.cdist(x, CENTRES)
    near, idx = d.min(1)
    share = torch.bincount(idx, minlength=8).float() / len(x)
    return (near < 0.75).float().mean().item(), int((share >= 0.02).sum()), idx


if __name__ == "__main__":
    betas, ab = linear_schedule()

    # ---- Part B checks ---------------------------------------------------------
    abB = torch.tensor([0.81, 0.64])
    x0_hat = ddim_step(torch.tensor([[1.0]]), 1, -1, torch.tensor([[0.5]]), abB)
    x_prev = ddim_step(torch.tensor([[1.0]]), 1, 0, torch.tensor([[0.5]]), abB)
    print(f"DDIM: x̂_0 = {x0_hat.item():.3f}   x_t' = {x_prev.item():.3f}")
    assert abs(x0_hat.item() - 0.875) < 1e-6 and abs(x_prev.item() - 1.005) < 1e-3
    print("✓ TODO 3: (1 − 0.6·0.5)/0.8 = 0.875;  0.9·0.875 + 0.436·0.5 = 1.005")

    class Fixed(nn.Module):                                   # a fake network: 0.4 with a label, 1.0 without
        n_classes = 8
        def forward(self, x, t, c=None):
            return torch.full_like(x, 1.0 if c is None else 0.4)
    g = guided_eps(Fixed(), torch.zeros(1, 2), torch.zeros(1).long(), torch.zeros(1).long(), w=2.0)
    assert torch.allclose(g, torch.full((1, 2), -0.8))
    print("✓ TODO 1: (1 + 2)·0.4 − 2·1.0 = −0.8")

    # ---- Train (or reuse) the unconditional network ------------------------------
    X, labels = make_ring(20000, seed=1)
    model = EpsNet()
    try:
        model.load_state_dict(torch.load("eps_net_ring.pt"))
        print("loaded eps_net_ring.pt from Exercise 2")
    except (FileNotFoundError, RuntimeError):
        print("training ε_θ (about 10 s) …"); train(model, ab, X)

    # ---- TODO 2 + 4: DDPM (1,000 steps) against DDIM at 100, 20 and 5 steps -------
    print("\n sampler          steps   precision   islands covered   seconds")
    rows = {}
    for name, steps in [("DDPM", 1000), ("DDIM", 100), ("DDIM", 20), ("DDIM", 5)]:
        t0 = time.time()
        x = sample_ddpm(model, betas, ab, 2000, seed=0) if name == "DDPM" else sample_ddim(model, ab, 2000, steps, seed=0)
        sec = time.time() - t0
        p, cov, _ = score(x)
        rows[(name, steps)] = (p, cov, sec)
        print(f" {name:<15} {steps:>5}   {p:9.3f}   {cov:>15}   {sec:7.2f}")
    assert rows[("DDPM", 1000)][0] > 0.85 and rows[("DDPM", 1000)][1] == 8
    assert rows[("DDIM", 20)][0] > 0.8 and rows[("DDIM", 20)][1] == 8
    assert rows[("DDIM", 5)][0] < rows[("DDIM", 100)][0]
    assert rows[("DDIM", 20)][2] < rows[("DDPM", 1000)][2] / 10
    print("✓ TODO 2 + 4: DDIM at 20 steps keeps nearly all the quality at a fraction of the cost; 5 steps is too few")

    # ---- TODO 4: the determinism test GenStudio's pytest needs ------------------------
    a = sample_ddim(model, ab, 16, 50, seed=1234)
    b = sample_ddim(model, ab, 16, 50, seed=1234)
    c = sample_ddim(model, ab, 16, 50, seed=1235)
    assert torch.equal(a, b) and not torch.equal(a, c)
    print("✓ TODO 4: same seed → bit-identical samples; a different seed → different samples")

    # ---- TODO 1: classifier-free guidance on a class-conditional network ----------
    print("\ntraining a class-conditional ε_θ(x, t, c) with 10% label dropout (about 10 s) …")
    cmodel = train(EpsNet(n_classes=8), ab, X, labels=labels)
    print(" guidance w   inside island 0 (≤ 0.75)   spread   distance from origin  (island 0 sits at radius 4.0)")
    res = {}
    for w in (0.0, 0.5, 1.0, 3.0):
        x = sample_ddim(cmodel, ab, 1000, 50, seed=3, c=torch.zeros(1000, dtype=torch.long), w=w)
        inside = ((x - CENTRES[0]).norm(dim=1) < 0.75).float().mean().item()
        res[w] = (inside, x.std(0).mean().item(), x.norm(dim=1).mean().item())
        print(f"   {w:4.1f}       {res[w][0]:14.3f}            {res[w][1]:6.3f}   {res[w][2]:10.2f}")
    xu = sample_ddim(cmodel, ab, 2000, 50, seed=3)
    print(f"   no label ∅ → islands covered: {score(xu)[1]}  (the same network is also an unconditional model)")
    assert res[0.0][0] > 0.9 and res[0.5][1] < res[0.0][1], "a little guidance tightens the samples"
    assert res[3.0][0] < 0.5 and res[3.0][2] > res[0.0][2] + 1, "too much guidance overshoots past the data"
    assert score(xu)[1] == 8
    print("✓ TODO 1: w = 0 follows the label; a little w trades diversity for 'typicality';")
    print("          a large w extrapolates past the data (in images: over-saturated, cartoonish samples)")

    # ---- Part D (bridge to GenStudio) ----------------------------------------
    # QUESTION (handout): POST /sample_ddpm takes the number of denoising steps. Using YOUR table, pick a default
    # for the Streamlit slider and justify it in one sentence with two numbers (quality and seconds).
    # Then: which fields must the `samples` row store so that GET /provenance/{sample_id} lets an auditor
    # regenerate this exact sample? (hint: three of them are on this line of code: sample_ddim(model, ab, n, steps, seed))
