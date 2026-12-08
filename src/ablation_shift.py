"""Domain-shift ablation with the LightGBM feature model.

Train-time simulation in {none, noise, noise+shift} x validation data in {clean, noisy, noisy+shifted}.
Shows that a CV score measured on clean / centred images is badly over-optimistic for the test set.
"""
import json

import lightgbm as lgb
import numpy as np
import torch

from cnn import ShiftSampler, translate
from common import OUT, add_noise, folds, load_data, mae, random_noise_params
from features import feature_matrix
from train_cnn import make_val_set


def main():
    """Fit LightGBM in 5-fold CV for each training simulation and score it on each validation
    domain; results go to outputs/results_ablation_shift.json."""
    X, y, _ = load_data()
    fid = folds(len(X), y=y)
    K = fid.max() + 1
    rng = np.random.default_rng(3)
    gen = torch.Generator().manual_seed(3)
    sampler = ShiftSampler(empirical=np.load(OUT / "test_offsets_loc.npy"), jitter=1.0, max_shift=16.0)

    def shifted(A):
        """Shift every image by an offset drawn from the test offset distribution."""
        s = sampler(len(A), gen)
        return translate(torch.as_tensor(A)[:, None], s[:, 0], s[:, 1])[:, 0].numpy()

    train_sets = {
        "none": [feature_matrix(X)[0]],
        "noise": [feature_matrix(add_noise(X, rng, *random_noise_params(len(X), rng)))[0] for _ in range(3)],
        "noise+shift": [feature_matrix(add_noise(shifted(X), rng, *random_noise_params(len(X), rng)))[0]
                        for _ in range(3)],
    }
    val_clean = feature_matrix(X)[0]
    val_noisy = feature_matrix(add_noise(X, np.random.default_rng(1234)))[0]
    val_shift = np.zeros_like(val_clean)
    for k in range(K):
        va = fid == k
        val_shift[va] = feature_matrix(make_val_set(X[va], sampler, 1000 + k)[0][:, 0].numpy())[0]
    vals = {"clean": val_clean, "noisy": val_noisy, "noisy+shifted": val_shift}

    res = {}
    for tname, Fs in train_sets.items():
        F = np.stack(Fs)
        oof = {v: np.zeros(len(X)) for v in vals}
        for k in range(K):
            tr, va = fid != k, fid == k
            m = lgb.LGBMRegressor(objective="l1", n_estimators=1500, learning_rate=0.02, num_leaves=31,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=2)
            m.fit(F[:, tr].reshape(-1, F.shape[-1]), np.tile(y[tr], len(Fs)))
            for v, Fv in vals.items():
                oof[v][va] = m.predict(Fv[va])
        res[tname] = {v: mae(p, y) for v, p in oof.items()}
        print(f"train sim = {tname:12s} " + "  ".join(f"{v}: {s:.4f}" for v, s in res[tname].items()), flush=True)
    json.dump(res, open(OUT / "results_ablation_shift.json", "w"), indent=2)


if __name__ == "__main__":
    main()
