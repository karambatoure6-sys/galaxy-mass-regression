"""Train the LensNet CNN with K-fold CV.

Stage `loc`  : one split, Gaussian shift prior; used to estimate the lens offsets of the test images.
Stage `mass` : K folds, shifts resampled from the estimated test offsets; OOF + test predictions.

Examples
  python train_cnn.py --stage loc  --epochs 40
  python train_cnn.py --stage mass --epochs 80 --seed 0 --tag s0
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from cnn import EMA, LensNet, ShiftSampler, augment, predict_tta, translate, add_noise_t
from common import OUT, folds, load_data, mae, write_submission

Y_MU, Y_SD = 11.5876, 0.146  # training mean / std of log10 M: the network predicts (y - mu) / sd
POS_SCALE = 5.0  # offsets (px) are divided by this so the two losses have similar magnitudes


def make_val_set(X, sampler, seed):
    """Fixed noisy + shifted copy (seeded) of the validation images, with true offsets."""
    g = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(X)[:, None]
    s = sampler(len(x), g)
    x = translate(x, s[:, 0], s[:, 1])
    sigma = torch.full((len(x),), 0.134)
    gain = torch.full((len(x),), 40.0)
    return add_noise_t(x, sigma, gain, g), s.numpy()


def train_one(Xtr, ytr, Xva, yva, sva, sampler, epochs, seed, width, lr, bs=64, pos_w=0.3, log_every=10):
    """Train one LensNet on clean images Xtr (augmented on the fly) and return its EMA copy.

    Loss = L1 on the standardised mass (the metric is MAE) + pos_w * smooth L1 on the lens offset.
    AdamW with a one-cycle schedule; every `log_every` epochs the EMA model is scored on the fixed
    validation set (Xva, yva, true offsets sva) with D4 test-time augmentation.
    Returns (model, history) with history = [(epoch, val MAE, mean position error in px), ...].
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = LensNet(width=width)
    ema = EMA(model, 0.995)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    steps_per_epoch = int(np.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch,
                                                pct_start=0.1, div_factor=20, final_div_factor=200)
    Xt = torch.as_tensor(Xtr)[:, None]
    yt = torch.as_tensor((ytr - Y_MU) / Y_SD, dtype=torch.float32)
    evaluator = LensNet(width=width)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        t0, tot = time.time(), 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs]
            xb, sb = augment(Xt[idx], sampler, g)
            m, p = model(xb)
            loss = F.l1_loss(m, yt[idx]) + pos_w * F.smooth_l1_loss(p / POS_SCALE, sb / POS_SCALE)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ema.update(model)
            tot += loss.item()
        if Xva is not None and ((ep + 1) % log_every == 0 or ep == epochs - 1):
            ema.copy_to(evaluator)
            mp, op = predict_tta(evaluator, Xva)
            pm = mp.mean(0) * Y_SD + Y_MU
            perr = np.sqrt(((op.mean(0) - sva) ** 2).sum(1)).mean()
            hist.append((ep + 1, mae(pm, yva), float(perr)))
            print(f"  ep {ep+1:3d} loss {tot/steps_per_epoch:.4f} val MAE {hist[-1][1]:.4f} "
                  f"pos err {perr:.2f}px ({time.time()-t0:.1f}s/ep)", flush=True)
    ema.copy_to(evaluator)
    return evaluator, hist


def main():
    """Command-line entry point; see the module docstring for the two stages."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["loc", "mass"], default="mass")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--folds", type=str, default="all")
    ap.add_argument("--tag", type=str, default="s0")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    X, y, Xte = load_data()
    if args.stage == "loc":
        sampler = ShiftSampler(std=5.0, max_shift=14.0)
        fid = folds(len(X), k=10, y=y)
        tr, va = fid != 0, fid == 0
        Xva, sva = make_val_set(X[va], sampler, 999)
        model, hist = train_one(X[tr], y[tr], Xva, y[va], sva, sampler, args.epochs, args.seed,
                                args.width, args.lr)
        mp, op = predict_tta(model, Xte)
        off = op.mean(0)
        np.save(OUT / "test_offsets_loc.npy", off)
        r = np.hypot(off[:, 0], off[:, 1])
        print("test offset |r| quantiles", np.quantile(r, [.1, .25, .5, .75, .9, .99]).round(2))
        print("test dx/dy std", off.std(0).round(2), "mean", off.mean(0).round(2))
        return

    # stage `mass`: training shifts follow the offsets the `loc` model predicted on the test set
    emp = np.load(OUT / "test_offsets_loc.npy")
    sampler = ShiftSampler(empirical=emp, jitter=1.0, max_shift=16.0)
    fid = folds(len(X), y=y)
    fold_list = range(fid.max() + 1) if args.folds == "all" else [int(f) for f in args.folds.split(",")]
    oof = np.full(len(X), np.nan)
    oof_off = np.full((len(X), 2), np.nan)
    test_m = []
    test_o = []
    for k in fold_list:
        tr, va = fid != k, fid == k
        Xva, sva = make_val_set(X[va], sampler, 1000 + k)  # identical across seeds/tags
        print(f"[fold {k}] train {tr.sum()} val {va.sum()}", flush=True)
        model, hist = train_one(X[tr], y[tr], Xva, y[va], sva, sampler, args.epochs,
                                args.seed * 100 + k, args.width, args.lr)
        mp, op = predict_tta(model, Xva)
        oof[va] = mp.mean(0) * Y_SD + Y_MU
        oof_off[va] = op.mean(0)
        mt, ot = predict_tta(model, Xte)
        test_m.append(mt.mean(0) * Y_SD + Y_MU)
        test_o.append(ot.mean(0))
        torch.save(model.state_dict(), OUT / f"cnn_{args.tag}_fold{k}.pt")
        print(f"[fold {k}] MAE {mae(oof[va], y[va]):.4f}", flush=True)
    done = ~np.isnan(oof)
    test = np.mean(test_m, 0)
    res = {"cv_mae": mae(oof[done], y[done]), "folds": list(fold_list), "epochs": args.epochs,
           "width": args.width, "seed": args.seed}
    print(res)
    np.save(OUT / f"oof_cnn_{args.tag}.npy", oof)
    np.save(OUT / f"test_cnn_{args.tag}.npy", test)
    np.save(OUT / f"oof_offsets_cnn_{args.tag}.npy", oof_off)
    np.save(OUT / f"test_offsets_cnn_{args.tag}.npy", np.mean(test_o, 0))
    json.dump(res, open(OUT / f"results_cnn_{args.tag}.json", "w"), indent=2)
    if done.all():
        write_submission(test, f"submission_cnn_{args.tag}.csv")


if __name__ == "__main__":
    main()
