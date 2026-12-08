"""Approaches 1-2: physics features + linear model / LightGBM.

Validation images are the same noisy *and shifted* copies as for the CNN (make_val_set), so all
approaches are scored on the same test-like data.

--center none : features measured around the image centre (assumes a centred lens: naive)
--center cnn  : features measured around the lens position predicted by the CNN position head
                (train: true position + jitter of the CNN's localisation error;
                 val: out-of-fold CNN predictions; test: CNN predictions)
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cnn import ShiftSampler, translate
from common import OUT, add_noise, folds, load_data, mae, random_noise_params, write_submission
from features import feature_matrix
from train_cnn import make_val_set

N_COPIES = 4


def main():
    """Build train/validation/test feature matrices, fit the three models per fold, save OOF and
    test predictions (outputs/oof_*.npy, test_*.npy) and one submission per model."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--center", choices=["none", "cnn"], default="cnn")
    ap.add_argument("--cnn_tag", default="s0")
    ap.add_argument("--loc_jitter", type=float, default=0.5)
    args = ap.parse_args()

    X, y, Xte = load_data()
    fid = folds(len(X), y=y)
    K = fid.max() + 1
    rng = np.random.default_rng(0)
    gen = torch.Generator().manual_seed(0)
    sampler = ShiftSampler(empirical=np.load(OUT / "test_offsets_loc.npy"), jitter=1.0, max_shift=16.0)
    use_c = args.center == "cnn"

    # training copies: D4-free (features are rotation invariant), shifted + noisy
    Ftr = []
    for c in range(N_COPIES):
        s = sampler(len(X), gen)
        Xs = translate(torch.as_tensor(X)[:, None], s[:, 0], s[:, 1])[:, 0].numpy()
        sig, gain = random_noise_params(len(X), rng)
        cen = s.numpy() + args.loc_jitter * rng.standard_normal(s.shape) if use_c else None
        F, names = feature_matrix(add_noise(Xs, rng, sig, gain), cen)
        Ftr.append(F)
    Ftr = np.stack(Ftr)

    oof_off = np.load(OUT / f"oof_offsets_cnn_{args.cnn_tag}.npy") if use_c else None
    Fval = np.zeros((len(X), Ftr.shape[-1]), dtype=np.float32)
    for k in range(K):
        va = fid == k
        Xva, sva = make_val_set(X[va], sampler, 1000 + k)
        Fval[va], _ = feature_matrix(Xva[:, 0].numpy(), oof_off[va] if use_c else None)
    te_off = np.load(OUT / f"test_offsets_cnn_{args.cnn_tag}.npy") if use_c else None
    Fte, _ = feature_matrix(Xte, te_off)

    ilog = names.index("log_r_mean")
    models = {
        "linear_logR": (lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=[1e-3])), [ilog]),
        "ridge_all": (lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
                      list(range(len(names)))),
        "lgbm": (lambda: lgb.LGBMRegressor(objective="l1", n_estimators=1500, learning_rate=0.02,
                                           num_leaves=31, min_child_samples=20, subsample=0.8,
                                           subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                                           verbose=-1, n_jobs=8), list(range(len(names)))),
    }
    results = {}
    suffix = f"center-{args.center}"
    for name, (make, cols) in models.items():
        oof, test = np.zeros(len(X)), np.zeros(len(Xte))
        for k in range(K):
            tr, va = fid != k, fid == k
            m = make()
            m.fit(Ftr[:, tr][..., cols].reshape(-1, len(cols)), np.tile(y[tr], N_COPIES))
            oof[va] = m.predict(Fval[va][:, cols])
            test += m.predict(Fte[:, cols]) / K
        results[name] = mae(oof, y)
        print(f"{name:12s} [{suffix}] CV MAE (noisy+shifted val) = {results[name]:.4f}  "
              f"test pred mean {test.mean():.3f} std {test.std():.3f}", flush=True)
        np.save(OUT / f"oof_{name}_{suffix}.npy", oof)
        np.save(OUT / f"test_{name}_{suffix}.npy", test)
        write_submission(test, f"submission_{name}_{suffix}.csv")
    json.dump(results, open(OUT / f"results_gbm_{suffix}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
