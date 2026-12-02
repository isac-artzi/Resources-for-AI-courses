"""
AIT-204 · Topic 7 · In-class Exercise 4 — Judge a generator, then sign what it made: FID, Inception Score, mode collapse and a C2PA-style manifest
Time: ~15–20 min   |   Needs: numpy and cryptography (pip install cryptography)   |   Runs in a few seconds, downloads nothing

    FID   = ‖μ_r − μ_g‖² + Tr( Σ_r + Σ_g − 2 (Σ_r^½ Σ_g Σ_r^½)^½ )        lower is better, 0 = same Gaussian
    IS    = exp( E_x KL( p(y|x) ‖ p(y) ) )                                 higher is better, max = number of classes
    Sign  : Ed25519 over the canonical JSON of the manifest                 proves WHO asserted WHAT, not that it is true

Real FID uses 2,048-dimensional Inception-V3 features (torch-fidelity computes them for you). Here the "features" are
2-D points from the same 8-island ring as Exercises 2–3, so every number can be checked by eye and by hand.
Fill in every "TODO". The asserts check your code against the Part B hand calculations.
"""
import base64, hashlib, json, math
import numpy as np

CENTRES = 4.0 * np.stack([np.cos(2 * np.pi * np.arange(8) / 8), np.sin(2 * np.pi * np.arange(8) / 8)], 1)


# ---- Given: feature sets --------------------------------------------------------
def ring(n, seed, spread=0.25, islands=range(8), pull=1.0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(list(islands), size=n)
    return pull * CENTRES[idx] + spread * rng.standard_normal((n, 2))


def sqrtm_psd(A):
    """Given. Square root of a symmetric positive semi-definite matrix via its eigen-decomposition."""
    w, V = np.linalg.eigh((A + A.T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def class_probs(x, temp=0.5):
    """Given. A stand-in for the Inception classifier: p(y | x) = softmax over −distance² to the 8 island centres."""
    d2 = ((x[:, None, :] - CENTRES[None]) ** 2).sum(-1)
    logits = -d2 / (2 * temp ** 2)
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


# ---------------------------------------------------------------------------
# TODO 1 — the Fréchet distance between two Gaussians
# ---------------------------------------------------------------------------
def frechet_distance(mu1, S1, mu2, S2):
    """‖mu1 − mu2‖² + Tr(S1 + S2 − 2·C),  C = sqrtm_psd( sqrtm_psd(S1) @ S2 @ sqrtm_psd(S1) ).
    (C has the same trace as (S1·S2)^½, but stays symmetric, so the eigen-decomposition is safe.)"""
    # TODO 1: three lines
    return None  # ← your code here


def fid(real, gen):
    """Given. Fit a Gaussian to each feature set (mean, covariance) and compare."""
    return frechet_distance(real.mean(0), np.cov(real, rowvar=False), gen.mean(0), np.cov(gen, rowvar=False))


# ---------------------------------------------------------------------------
# TODO 2 — Inception Score
# ---------------------------------------------------------------------------
def inception_score(probs, eps=1e-12):
    """probs: (N, K), row i = p(y | x_i).  p(y) = probs.mean(0).
    IS = exp( mean_i Σ_k p_ik · (log p_ik − log p(y)_k) ).  Add eps inside the logs."""
    # TODO 2: three lines
    return None  # ← your code here


# ---------------------------------------------------------------------------
# TODO 3 — a bootstrap interval for FID
# ---------------------------------------------------------------------------
def bootstrap_fid(real, gen, n_boot=200, seed=0):
    """Resample the GENERATED set with replacement n_boot times, recompute fid(real, resample) each time,
    return (2.5th percentile, 97.5th percentile). Same recipe as Topic 6's bootstrap_ci."""
    rng, scores = np.random.default_rng(seed), []
    for _ in range(n_boot):
        # TODO 3: draw len(gen) indices with rng.integers, append fid(real, gen[idx])
        pass  # ← your code here
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


# ---------------------------------------------------------------------------
# TODO 4 — a C2PA-style provenance manifest: canonical bytes, then a signature
# ---------------------------------------------------------------------------
def canonical_bytes(manifest):
    """Every field EXCEPT "signature", serialized the same way every time:
    json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")"""
    fields = {k: v for k, v in manifest.items() if k != "signature"}
    # TODO 4a: one line
    return None  # ← your code here


def sign_manifest(manifest, private_key):
    """Return a copy of manifest with "signature" = base64 of private_key.sign(canonical_bytes(manifest))."""
    out = dict(manifest)
    # TODO 4b: one line (base64.b64encode(...).decode("ascii"))
    pass  # ← your code here
    return out


def verify_manifest(manifest, public_key):
    """Given. True if the signature matches the canonical bytes, False otherwise."""
    from cryptography.exceptions import InvalidSignature
    try:
        public_key.verify(base64.b64decode(manifest["signature"]), canonical_bytes(manifest))
        return True
    except (InvalidSignature, KeyError, ValueError):
        return False


if __name__ == "__main__":
    # ---- TODO 1: the Part B numbers ----------------------------------------------
    d1 = frechet_distance(np.array([0.0]), np.array([[1.0]]), np.array([1.0]), np.array([[4.0]]))
    d2 = frechet_distance(np.zeros(2), np.eye(2), np.zeros(2), 0.01 * np.eye(2))
    print(f"1-D FID N(0,1) vs N(1,4) = {d1:.3f}    2-D I vs 0.01·I = {d2:.3f}")
    assert abs(d1 - 2.0) < 1e-9 and abs(d2 - 1.62) < 1e-9
    print("✓ TODO 1: 1 + 1 + 4 − 2·2 = 2;  2·(1 + 0.01 − 2·0.1) = 1.62")

    # ---- TODO 2: the Part B numbers ----------------------------------------------
    is_a = inception_score(np.array([[1.0, 0.0], [0.0, 1.0]]))
    is_b = inception_score(np.array([[1.0, 0.0], [1.0, 0.0]]))
    is_c = inception_score(np.array([[0.5, 0.5], [0.5, 0.5]]))
    print(f"IS: confident + diverse {is_a:.3f}   confident, one class {is_b:.3f}   unsure {is_c:.3f}")
    assert abs(is_a - 2) < 1e-6 and abs(is_b - 1) < 1e-6 and abs(is_c - 1) < 1e-6
    print("✓ TODO 2: IS rewards confident AND varied; either failure alone drops it to 1")

    # ---- Four "generators" judged against the same real reference set ------------------
    train_set = ring(2000, seed=1)                      # what the model trained on
    real = ring(2000, seed=2)                           # held-out real reference
    gens = {
        "healthy (DDPM-like)": ring(2000, seed=3),
        "blurry (VAE-like)": ring(2000, seed=4, spread=0.7, pull=0.85),
        "collapsed (bad GAN)": ring(2000, seed=5, islands=[0]),
        "memorized training set": train_set.copy(),
    }
    print("\n generator                  FID     95% CI            IS    islands")
    res = {}
    for name, g in gens.items():
        f, ci, s = fid(real, g), bootstrap_fid(real, g), inception_score(class_probs(g))
        cov = len(np.unique(class_probs(g).argmax(1)))
        res[name] = (f, ci, s)
        print(f" {name:<24} {f:6.3f}   [{ci[0]:.3f}, {ci[1]:.3f}]   {s:5.2f}   {cov}")
    h, b, c, m = (res[k] for k in gens)
    assert h[0] < 0.1 and h[2] > 7.5
    assert c[0] > 10 and c[2] < 1.2, "mode collapse: huge FID, IS near 1"
    assert b[2] < h[2] and b[0] > 5 * h[0], "blur: lower IS, worse FID"
    assert b[1][0] > h[1][1], "the bootstrap intervals of healthy and blurry do not overlap"
    assert m[0] < 0.1, "a memorized copy of the training set gets a near-perfect FID"
    print("✓ TODO 1–3: collapse and blur are caught; a memorized training set looks PERFECT to FID (DQ 4)")

    # ---- TODO 4: sign a manifest, verify it, then tamper with it ---------------------
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError:
        raise SystemExit("pip install cryptography   (then run again)")
    key = Ed25519PrivateKey.generate()
    pixels = (gens["healthy (DDPM-like)"][:16] * 10).round().astype(np.int16).tobytes()   # stand-in for PNG bytes
    manifest = {
        "sample_id": "a3f1-0001",
        "sample_sha256": hashlib.sha256(pixels).hexdigest(),
        "generated_at": "2026-12-09T18:24:00Z",
        "model": {"family": "ddpm", "checkpoint_sha": "f2c4e1"},
        "params": {"seed": 1234, "denoising_steps": 50, "sampler": "ddim"},
        "signer": {"alg": "ed25519", "key_id": "AIT204-T7-demo"},
    }
    assert canonical_bytes(manifest) == canonical_bytes(dict(reversed(list(manifest.items()))))
    signed = sign_manifest(manifest, key)
    print(f"\nsignature (first 24 chars): {signed['signature'][:24]}…")
    assert verify_manifest(signed, key.public_key())
    forged = json.loads(json.dumps(signed)); forged["params"]["seed"] = 999
    other = Ed25519PrivateKey.generate()
    assert not verify_manifest(forged, key.public_key())
    assert not verify_manifest(signed, other.public_key())
    one_pixel = bytearray(pixels); one_pixel[0] ^= 1
    print("sha256 before / after changing one bit:", manifest["sample_sha256"][:16], hashlib.sha256(bytes(one_pixel)).hexdigest()[:16])
    print("✓ TODO 4: key order does not matter; the signature verifies; change one field or use another key → it fails")

    # ---- Part D (bridge to GenStudio) ----------------------------------------
    # QUESTION (handout): the README must say what your manifest proves and what it does NOT prove (DQ 5, rubric
    # "Provenance Manifest & C2PA Reasoning"). Using this exact manifest, write three bullets for each list.
    # Then: your Evaluation tab shows one FID per model. Which ONE extra check would you add so the
    # "memorized training set" row above could not fool a reader?
