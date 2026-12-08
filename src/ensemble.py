"""Blend out-of-fold predictions with non-negative weights summing to 1 (minimising MAE).

All OOF predictions were made on the *same* noisy + shifted validation images, so they are
directly comparable. The blend weights are themselves evaluated by a nested 5-fold CV over the OOF
rows to get an honest estimate of the blended score.

  python ensemble.py cnn_s0 cnn_s1 lgbm_center-cnn
"""
import json
import sys

import numpy as np
from scipy.optimize import minimize

from common import OUT, folds, load_data, mae, write_submission


def fit_weights(P, y):
    """Weights w >= 0, sum(w) = 1, minimising MAE(P @ w, y). P: (N, M) predictions of M models.

    The simplex constraint is handled with a softmax parametrisation; Nelder-Mead is run from two
    starting points and the best solution is kept.
    """
    k = P.shape[1]

    def loss(z):
        """MAE of the blend for softmax logits z."""
        w = np.exp(z) / np.exp(z).sum()
        return np.mean(np.abs(P @ w - y))

    best = min((minimize(loss, z0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5,
                                                                    "fatol": 1e-7})
                for z0 in [np.zeros(k), np.random.default_rng(0).normal(size=k)]), key=lambda r: r.fun)
    return np.exp(best.x) / np.exp(best.x).sum()


def main(names):
    """Blend the models whose outputs/oof_<name>.npy and test_<name>.npy exist; write
    outputs/submission_ensemble.csv."""
    _, y, _ = load_data()
    P = np.stack([np.load(OUT / f"oof_{n}.npy") for n in names], 1)
    T = np.stack([np.load(OUT / f"test_{n}.npy") for n in names], 1)
    for n, p in zip(names, P.T):
        print(f"{n:28s} OOF MAE {mae(p, y):.4f}")
    print(f"{'simple mean':28s} OOF MAE {mae(P.mean(1), y):.4f}")
    # nested CV for the blend
    fid = folds(len(y), seed=7)
    nested = np.zeros(len(y))
    for k in range(fid.max() + 1):
        w = fit_weights(P[fid != k], y[fid != k])
        nested[fid == k] = P[fid == k] @ w
    w = fit_weights(P, y)
    print(f"{'weighted blend (nested CV)':28s} OOF MAE {mae(nested, y):.4f}")
    print("weights", dict(zip(names, w.round(3))))
    test = T @ w
    path = write_submission(test, "submission_ensemble.csv")
    np.save(OUT / "oof_ensemble.npy", nested)
    np.save(OUT / "test_ensemble.npy", test)
    json.dump({"members": names, "weights": w.tolist(), "nested_cv_mae": mae(nested, y),
               "mean_cv_mae": mae(P.mean(1), y)}, open(OUT / "results_ensemble.json", "w"), indent=2)
    print("wrote", path, "test mean", test.mean().round(4), "std", test.std().round(4))


if __name__ == "__main__":
    main(sys.argv[1:])
