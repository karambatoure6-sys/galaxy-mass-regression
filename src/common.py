"""Shared utilities: data loading, test-like noise model, CV folds."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Noise model estimated from the test images (see eda.py):
#   - white Gaussian background, sigma ~ 0.134 (border pixels, robust MAD)
#   - signal-dependent (Poisson-like) part, var = I / gain, gain ~ 25-50
SIGMA_TEST = 0.134
GAIN_TEST = 40.0
N_FOLDS = 5
CENTER = 31.5  # the lens sits at the image centre (between pixels 31 and 32)


def load_data():
    """Load the competition files from the repository root.

    Returns
    -------
    X : (2000, 64, 64) float32, clean training images.
    y : (2000,) float32, log10 of the lens mass (solar masses).
    Xt : (1036, 64, 64) float32, noisy and off-centre test images.
    """
    X = np.load(ROOT / "train_images.npy").astype(np.float32)
    y = pd.read_csv(ROOT / "train_labels.csv")["log10_mass"].to_numpy().astype(np.float32)
    Xt = np.load(ROOT / "test_images.npy").astype(np.float32)
    return X, y, Xt


def add_noise(X, rng, sigma=SIGMA_TEST, gain=GAIN_TEST):
    """Turn clean training images into test-like noisy images.

    sigma / gain may be scalars or per-image arrays; gain=None or inf disables the Poisson part.
    """
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float32), (n,)).reshape(n, 1, 1)
    var = sigma ** 2
    if gain is not None:
        g = np.broadcast_to(np.asarray(gain, dtype=np.float32), (n,)).reshape(n, 1, 1)
        var = var + np.clip(X, 0, None) / g
    return (X + np.sqrt(var) * rng.standard_normal(X.shape).astype(np.float32)).astype(np.float32)


def random_noise_params(n, rng):
    """Randomised noise parameters around the test estimate (robustness to mis-estimation)."""
    sigma = rng.uniform(0.115, 0.155, n)
    gain = np.exp(rng.uniform(np.log(15), np.log(120), n))
    gain[rng.random(n) < 0.15] = np.inf  # sometimes pure Gaussian
    return sigma, gain


def folds(n, k=N_FOLDS, seed=42, y=None):
    """Stratified (on binned target) K-fold indices."""
    rng = np.random.default_rng(seed)
    fold_id = np.empty(n, dtype=int)
    if y is None:
        fold_id[rng.permutation(n)] = np.arange(n) % k
    else:
        # sort by target, then spread every block of k consecutive targets over the k folds
        order = np.argsort(y + 1e-9 * rng.random(n))
        for start in range(0, n, k):
            blk = order[start:start + k]
            fold_id[blk] = rng.permutation(k)[: len(blk)]
    return fold_id


def noisy_validation_set(X, seed=1234):
    """Fixed noisy copy of the training images used for every validation score."""
    return add_noise(X, np.random.default_rng(seed))


def mae(a, b):
    """Mean absolute error in dex, the competition metric."""
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def write_submission(pred, name):
    """Write a Kaggle submission (columns id, log10_mass; ids 0..N-1) to outputs/ and return its path."""
    df = pd.DataFrame({"id": np.arange(len(pred)), "log10_mass": np.asarray(pred, dtype=float)})
    path = OUT / name
    df.to_csv(path, index=False, float_format="%.6f")
    return path
