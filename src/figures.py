"""Figures for the report (saved in outputs/fig_*.png)."""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

from common import OUT, load_data, mae

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def fig_domain(X, Xte, off):
    """Train vs test examples + estimated test lens offsets."""
    fig = plt.figure(figsize=(7.2, 1.85))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.5])
    flux = np.clip(Xte, 0, None).sum((1, 2))
    ex = [("train 1179", X[1179]), ("train 756", X[756]), ("test 109", Xte[109]), ("test 12", Xte[12])]
    for i, (t, im) in enumerate(ex):
        a = fig.add_subplot(gs[i])
        a.imshow(np.arcsinh(im / 0.2), cmap="magma")
        a.axhline(31.5, c="c", lw=0.5)
        a.axvline(31.5, c="c", lw=0.5)
        a.set_title(t)
        a.axis("off")
    a = fig.add_subplot(gs[4])
    a.scatter(off[:, 0], off[:, 1], s=2, alpha=0.4, c="#4a6fa5")
    a.set_aspect("equal")
    a.set_xlabel("dx (px)")
    a.set_ylabel("dy (px)")
    a.set_title("Décalages (test)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_domain.png", dpi=200)


def fig_results(y, members):
    """Left: ablation bar chart (results_ablation_shift.json). Right: OOF predictions of `members`
    (outputs/oof_<members>.npy) against the true masses."""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    abl = json.load(open(OUT / "results_ablation_shift.json"))
    names = list(abl)
    vals = ["clean", "noisy", "noisy+shifted"]
    w = 0.25
    for j, v in enumerate(vals):
        ax[0].bar(np.arange(len(names)) + (j - 1) * w, [abl[n][v] for n in names], w,
                  label=f"val {v}", color=["#9ab", "#58a", "#235"][j])
    ax[0].axhline(0.125, ls="--", c="gray", lw=0.8)
    ax[0].text(2.45, 0.127, "moyenne", fontsize=7, color="gray", ha="right")
    ax[0].set_xticks(range(len(names)), [f"sim. {n}" for n in names])
    ax[0].set_ylabel("MAE (dex)")
    ax[0].set_title("LightGBM : simulation à l'entraînement")
    ax[0].legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))
    p = np.load(OUT / f"oof_{members}.npy")
    ax[1].scatter(y, p, s=2, alpha=0.4, c="#4a6fa5")
    lim = [11.25, 11.87]
    ax[1].plot(lim, lim, c="k", lw=0.6)
    ax[1].set_xlim(lim)
    ax[1].set_ylim(lim)
    ax[1].set_xlabel("log10 M vrai")
    ax[1].set_ylabel("log10 M prédit (OOF)")
    ax[1].set_title(f"Ensemble, val. type test : MAE {mae(p, y):.4f}")
    fig.tight_layout()
    fig.savefig(OUT / "fig_results.png", dpi=200)


if __name__ == "__main__":
    import sys
    X, y, Xte = load_data()
    fig_domain(X, Xte, np.load(OUT / "test_offsets_loc.npy"))
    fig_results(y, sys.argv[1] if len(sys.argv) > 1 else "cnn_s0")
