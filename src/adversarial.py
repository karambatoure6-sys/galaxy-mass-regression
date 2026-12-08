"""Adversarial validation: can a classifier tell simulated test-like training images from the real
test images? AUC ~ 0.5 means our simulation (noise model + lens offsets) matches the test domain.

Compared settings: clean train / + noise / + noise + shifts.
Features are computed around the image centre in all cases (no model in the loop).
"""
import lightgbm as lgb
import numpy as np
import torch
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

from cnn import ShiftSampler, translate
from common import OUT, add_noise, load_data
from features import feature_matrix


def auc(Fa, Fb):
    """5-fold cross-validated ROC AUC of a LightGBM classifier separating feature sets Fa and Fb."""
    Xc = np.vstack([Fa, Fb])
    lab = np.r_[np.zeros(len(Fa)), np.ones(len(Fb))]
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1)
    p = cross_val_predict(clf, Xc, lab, cv=5, method="predict_proba")[:, 1]
    return roc_auc_score(lab, p)


def main():
    """Print and save (outputs/results_adversarial.json) the AUC for each simulation setting."""
    X, y, Xte = load_data()
    rng = np.random.default_rng(7)
    Fte, _ = feature_matrix(Xte)
    settings = {"clean": X, "noise": add_noise(X, rng)}
    s = ShiftSampler(empirical=np.load(OUT / "test_offsets_loc.npy"), jitter=1.0, max_shift=16.0)(
        len(X), torch.Generator().manual_seed(7))
    Xs = translate(torch.as_tensor(X)[:, None], s[:, 0], s[:, 1])[:, 0].numpy()
    settings["noise+shift"] = add_noise(Xs, rng)
    out = {}
    for k, A in settings.items():
        F, _ = feature_matrix(A)
        out[k] = auc(F, Fte)
        print(f"adversarial AUC train[{k}] vs test: {out[k]:.3f}", flush=True)
    import json
    json.dump(out, open(OUT / "results_adversarial.json", "w"), indent=2)


if __name__ == "__main__":
    main()
