"""Physics-motivated hand-crafted features for strong-lens images.

The lens sits at the image centre, so the geometry of the lensed light around the centre
(ring radius ~ Einstein radius, azimuthal coverage, ellipticity, multiplicity) carries the mass
information. Features are computed on a lightly smoothed, thresholded version of the noisy image
so that train (noise added) and test are processed identically.
"""
import numpy as np
from scipy import ndimage

from common import CENTER, SIGMA_TEST

YY, XX = np.mgrid[:64, :64]
R_EDGES = np.arange(0, 33, 1.5)
N_ANG = 16


def clean(img, smooth=1.0, k=1.5):
    """Smooth with a Gaussian (std `smooth` px) and zero every pixel below k noise std.

    Returns the thresholded image (used for flux-weighted statistics) and the smoothed image.
    """
    s = ndimage.gaussian_filter(img, smooth)
    # noise std after Gaussian smoothing (white noise): sigma / (2 sqrt(pi) smooth)
    thr = k * SIGMA_TEST / (2 * np.sqrt(np.pi) * smooth)
    return np.where(s > thr, s, 0.0), s


def image_features(img, offset=(0.0, 0.0)):
    """offset = (dx, dy) of the lens from the image centre (columns, rows)."""
    cx, cy = CENTER + offset[0], CENTER + offset[1]
    R = np.hypot(YY - cy, XX - cx)
    PHI = np.arctan2(YY - cy, XX - cx)
    ANG_BIN = ((PHI + np.pi) / (2 * np.pi) * N_ANG).astype(int) % N_ANG
    c, s = clean(img)
    tot = c.sum() + 1e-6
    f = {}
    f["log_flux"] = np.log10(tot)
    f["log_peak"] = np.log10(s.max() + 1e-3)
    f["n_pix"] = (c > 0).sum()
    w = c / tot
    r_mean = (w * R).sum()
    f["r_mean"] = r_mean
    f["log_r_mean"] = np.log10(r_mean + 0.5)
    f["r_std"] = np.sqrt((w * (R - r_mean) ** 2).sum())
    f["r2_mean_sqrt"] = np.sqrt((w * R ** 2).sum())
    # radial CDF quantiles
    order = np.argsort(R.ravel())
    cdf = np.cumsum(w.ravel()[order])
    rs = R.ravel()[order]
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        f[f"r_q{int(q*100)}"] = rs[min(np.searchsorted(cdf, q), rs.size - 1)]
    # radial profile (flux fractions)
    prof, _ = np.histogram(R, bins=R_EDGES, weights=w)
    for i, p in enumerate(prof):
        f[f"prof_{i}"] = p
    f["r_peak_prof"] = R_EDGES[np.argmax(prof)] + 0.75
    f["r_brightest"] = R.ravel()[np.argmax(s)]
    # weighted with squared flux (emphasises bright arcs / ring ridge)
    w2 = c ** 2 / ((c ** 2).sum() + 1e-9)
    f["r_mean_w2"] = (w2 * R).sum()
    # azimuthal structure
    ang = np.bincount(ANG_BIN.ravel(), weights=w.ravel(), minlength=N_ANG)
    f["ang_cover"] = (ang > 0.02).mean()
    f["ang_max"] = ang.max()
    z = (w * np.exp(1j * PHI)).sum()
    z2 = (w * np.exp(2j * PHI)).sum()
    f["ang_m1"] = np.abs(z)
    f["ang_m2"] = np.abs(z2)
    # second moments around the lens centre (shape of the image configuration)
    dy, dx = YY - cy, XX - cx
    qxx, qyy, qxy = (w * dx * dx).sum(), (w * dy * dy).sum(), (w * dx * dy).sum()
    tr = qxx + qyy + 1e-9
    f["ell"] = np.hypot(qxx - qyy, 2 * qxy) / tr
    # central image / central flux
    f["central_frac"] = w[R < 3].sum()
    # connected components (image multiplicity)
    lab, n = ndimage.label(c > 0)
    f["n_comp"] = n
    if n:
        sizes = ndimage.sum(c, lab, index=np.arange(1, n + 1))
        sizes = np.sort(sizes)[::-1] / tot
        f["comp1_frac"] = sizes[0]
        f["comp2_frac"] = sizes[1] if n > 1 else 0.0
        # radii of the two brightest components
        com = ndimage.center_of_mass(c, lab, index=np.arange(1, n + 1))
        sz = ndimage.sum(c, lab, index=np.arange(1, n + 1))
        top = np.argsort(sz)[::-1][:2]
        rad = [np.hypot(com[i][0] - cy, com[i][1] - cx) for i in top]
        f["comp1_r"] = rad[0]
        f["comp2_r"] = rad[1] if len(rad) > 1 else rad[0]
        f["comp_r_sum"] = f["comp1_r"] + f["comp2_r"]
    else:
        for k_ in ("comp1_frac", "comp2_frac", "comp1_r", "comp2_r", "comp_r_sum"):
            f[k_] = 0.0
    return f


def feature_matrix(images, offsets=None):
    """Compute image_features for every image.

    offsets: (N, 2) lens positions relative to the image centre, or None for a centred lens.
    Returns the (N, D) float32 matrix and the list of the D feature names.
    """
    if offsets is None:
        offsets = np.zeros((len(images), 2))
    rows = [image_features(im, o) for im, o in zip(images, offsets)]
    names = list(rows[0].keys())
    return np.array([[r[k] for k in names] for r in rows], dtype=np.float32), names
