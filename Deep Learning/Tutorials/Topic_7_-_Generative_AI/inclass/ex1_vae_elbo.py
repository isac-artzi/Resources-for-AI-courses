"""
AIT-204 · Topic 7 · In-class Exercise 1 — Build a tiny VAE: reparameterize, the KL term, the ELBO, and a walk in latent space
Time: ~15–20 min   |   Needs: torch (matplotlib optional, for the picture)   |   Runs in ~20 s on a laptop CPU, downloads nothing

    The data   : 12×12 grayscale images of one soft blob at a random position (a "toy MNIST" with 2 true factors: x and y)
    The model  : encoder → (μ, log σ²) → z = μ + σ·ε → decoder → 144 pixel logits
    The loss   : negative ELBO = reconstruction (BCE) + β · KL( q(z|x) ‖ N(0, I) )

Fill in every "TODO". The asserts check your code against the Part B hand calculations,
then train three VAEs (β = 0, 1, 30) so you can SEE what the KL term does.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

S = 12            # image side
Z = 2             # latent dimensions (2, so we can draw the latent space)


# ---- Given: the dataset -----------------------------------------------------
def make_blobs(n, seed):
    """n images of one Gaussian blob, centred uniformly in [2.5, 9.5]². Pixel values in (0, 1]."""
    g = torch.Generator().manual_seed(seed)
    c = torch.rand(n, 2, generator=g) * 7 + 2.5
    yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing="ij")
    d2 = (xx[None] - c[:, 0, None, None]) ** 2 + (yy[None] - c[:, 1, None, None]) ** 2
    return torch.exp(-d2 / (2 * 1.4 ** 2)).reshape(n, -1)


# ---------------------------------------------------------------------------
# TODO 1 — the reparameterization trick
# ---------------------------------------------------------------------------
def reparameterize(mu, logvar, eps=None):
    """Return z = μ + σ·ε with σ = exp(½·logvar) and ε ~ N(0, I).
    If eps is given, use it (the asserts pass a fixed ε); otherwise draw it with torch.randn_like."""
    if eps is None:
        eps = torch.randn_like(mu)
    # TODO 1: one line. Remember: the network outputs log σ², not σ.
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 2 — KL( N(μ, σ²) ‖ N(0, 1) ), summed over latent dimensions
# ---------------------------------------------------------------------------
def kl_to_standard_normal(mu, logvar):
    """Closed form, per example:  KL = −½ · Σ_j (1 + log σ_j² − μ_j² − σ_j²).
    mu, logvar: shape (B, Z). Return shape (B,)."""
    # TODO 2: one line
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 3 — the negative ELBO (the loss you minimize)
# ---------------------------------------------------------------------------
def negative_elbo(logits, x, mu, logvar, beta=1.0):
    """Reconstruction: Bernoulli log-likelihood = binary cross-entropy, SUMMED over the 144 pixels.
    Return (loss, recon, kl): loss = mean over the batch of (recon + β·kl); recon and kl are batch means too.
    Use F.binary_cross_entropy_with_logits(logits, x, reduction="none")."""
    # TODO 3: per-example recon (shape B), per-example kl (shape B), then combine.
    return None, None, None  # ← your code here


# ---- Given: the model -------------------------------------------------------
class TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(S * S, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.to_mu, self.to_logvar = nn.Linear(64, Z), nn.Linear(64, Z)
        self.dec = nn.Sequential(nn.Linear(Z, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, S * S))

    def encode(self, x):
        h = self.enc(x)
        return self.to_mu(h), self.to_logvar(h)

    def decode(self, z):                       # returns LOGITS; torch.sigmoid gives pixel intensities
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


# ---------------------------------------------------------------------------
# TODO 4 — walk through latent space (this is GenStudio's "interpolate between two samples")
# ---------------------------------------------------------------------------
def interpolate(model, x_a, x_b, k=8):
    """Encode two images to their MEANS μ_a and μ_b (no sampling), make k evenly spaced points on the line
    from μ_a to μ_b (inclusive), decode them, and return pixel images of shape (k, 144)."""
    with torch.no_grad():
        mu_a, _ = model.encode(x_a[None])
        mu_b, _ = model.encode(x_b[None])
        # TODO 4: alphas = torch.linspace(0, 1, k)[:, None]; z = (1 − α)·μ_a + α·μ_b; decode; sigmoid
        return None  # ← your code here


# ---- Given: training and the three diagnostics -------------------------------
def centres(imgs):
    """Centre of mass (x, y) of each image."""
    yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing="ij")
    w = imgs / imgs.sum(1, keepdim=True)
    return torch.stack([(w * xx.reshape(-1)).sum(1), (w * yy.reshape(-1)).sum(1)], 1)


def train(beta, X, steps=2000, seed=0):
    torch.manual_seed(seed)
    model, history = TinyVAE(), []
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for step in range(steps):
        x = X[torch.randint(0, len(X), (128,))]
        logits, mu, logvar = model(x)
        loss, recon, kl = negative_elbo(logits, x, mu, logvar, beta)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            history.append(-(recon + kl).item())          # the ELBO itself (β = 1 form), to plot
    return model, history


def diagnose(model, X_test, beta):
    with torch.no_grad():
        logits, mu, logvar = model(X_test)
        mse = ((torch.sigmoid(logits) - X_test) ** 2).mean().item()
        kl = kl_to_standard_normal(mu, logvar).mean().item()
        samples = torch.sigmoid(model.decode(torch.randn(500, Z, generator=torch.Generator().manual_seed(9))))
        diversity = centres(samples).std(0).mean().item()   # real data: about 2.0
    print(f"   β = {beta:<3}  recon MSE {mse:.4f}   KL {kl:6.2f} nats   prior-sample diversity {diversity:.2f}")
    return mse, kl, diversity


if __name__ == "__main__":
    # ---- TODO 1 + 2: the Part B numbers ----------------------------------------
    mu, logvar = torch.tensor([[0.6]]), torch.tensor([[math.log(0.25)]])
    z = reparameterize(mu, logvar, eps=torch.tensor([[-1.2]]))
    kl = kl_to_standard_normal(mu, logvar)
    print(f"z = {z.item():.3f}    KL = {kl.item():.3f}")
    assert abs(z.item() - 0.0) < 1e-6 and abs(kl.item() - 0.498) < 1e-3
    assert abs(kl_to_standard_normal(torch.zeros(1, 2), torch.zeros(1, 2)).item()) < 1e-9
    print("✓ TODO 1 + 2: z = 0.6 + 0.5·(−1.2) = 0.000, KL = 0.498; q = N(0, I) has KL exactly 0")

    # ---- TODO 3: the loss on a hand-sized example ------------------------------
    x = torch.tensor([[1.0, 0.0]])
    logits = torch.logit(torch.tensor([[0.8, 0.1]]))
    loss, recon, klv = negative_elbo(logits, x, torch.zeros(1, 2), torch.zeros(1, 2))
    print(f"recon = {recon.item():.3f}   (−ln 0.8 − ln 0.9)")
    assert abs(recon.item() - (-math.log(0.8) - math.log(0.9))) < 1e-4 and abs(loss.item() - recon.item()) < 1e-6
    print("✓ TODO 3: BCE summed over pixels = 0.223 + 0.105 = 0.329")

    # ---- Train three VAEs: no KL, the real ELBO, and an overweighted KL -------
    X, X_test = make_blobs(4000, seed=1), make_blobs(1000, seed=2)
    print("training three VAEs (about 20 s) …")
    results, models, hists = {}, {}, {}
    for beta in (0, 1, 30):
        models[beta], hists[beta] = train(beta, X)
        results[beta] = diagnose(models[beta], X_test, beta)
    print("   ELBO every 200 steps (β = 1 run):", [round(h, 1) for h in hists[1]])
    (m0, k0, d0), (m1, k1, d1), (m30, k30, d30) = results[0], results[1], results[30]
    assert d1 > 1.5, "with β = 1, decoding z ~ N(0, I) should give blobs all over the image"
    assert d0 < d1 and k0 > 5 * k1, "without the KL term the codes drift far from N(0, I)"
    assert k30 < 0.1 and d30 < 0.3, "an overweighted KL collapses q(z|x) onto the prior"
    print("✓ β = 0 : sharp reconstructions, but N(0, I) covers only a corner of the codes → prior samples lack variety")
    print("✓ β = 1 : the ELBO balances both → reconstructions AND varied samples")
    print("✓ β = 30: posterior collapse → KL ≈ 0, every sample is the same blurry average")

    # ---- TODO 4: interpolate between two test images --------------------------
    c = centres(X_test)
    a, b = int((c[:, 0] + c[:, 1]).argmin()), int((c[:, 0] + c[:, 1]).argmax())   # top-left blob, bottom-right blob
    strip = interpolate(models[1], X_test[a], X_test[b], k=8)
    path = centres(strip)
    print("blob centre along the path:", [tuple(round(v, 1) for v in p) for p in path.tolist()])
    assert strip.shape == (8, S * S)
    steps = (path[1:] - path[:-1]).norm(dim=1)
    assert steps.max() < 3 * steps.mean() + 0.5, "a smooth latent space moves the blob in small, even steps"
    print("✓ TODO 4: the decoded blob slides smoothly from image A to image B")

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 8, figsize=(10, 2.8))
        for i in range(8):
            ax[0, i].imshow(strip[i].reshape(S, S), cmap="magma"); ax[0, i].axis("off")
            zz = torch.randn(1, Z, generator=torch.Generator().manual_seed(100 + i))
            ax[1, i].imshow(torch.sigmoid(models[1].decode(zz)).detach().reshape(S, S), cmap="magma"); ax[1, i].axis("off")
        ax[0, 0].set_title("interpolation A → B", loc="left", fontsize=9); ax[1, 0].set_title("random z ~ N(0, I)", loc="left", fontsize=9)
        plt.tight_layout(); plt.savefig("ex1_vae_samples.png", dpi=120); print("saved ex1_vae_samples.png")
    except ImportError:
        pass

    # ---- Part D (bridge to GenStudio) ----------------------------------------
    # QUESTION (handout): DQ 1 asks "what concrete thing goes wrong if you drop the KL term?"
    # Answer it with YOUR three printed rows (cite the KL and diversity numbers), in two or three sentences.
    # Then: which of the three runs would you persist to the `runs` table, and what would you put in
    # `hyperparameters` so a classmate can reproduce it exactly?
