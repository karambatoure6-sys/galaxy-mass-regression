# Galaxy Mass Regression (compétition Kaggle 2, IFT3395/IFT6390)

Régression : prédire log10 de la masse d'une galaxie qui agit comme lentille gravitationnelle forte, à partir d'une image 64×64. La métrique est la MAE en dex.

## Le piège : le test ne ressemble pas au train

- Bruit : les images de train sont sans bruit (57 % des pixels valent exactement 0). Celles du test ont un fond gaussien σ ≈ 0.134 plus une part poissonienne (variance ≈ I / 40).
- Position : dans le train la lentille est toujours au centre de l'image. Dans le test elle est décalée jusqu'à environ ±10 px, ce qu'on a estimé avec un CNN de localisation.

Un modèle entraîné sur les images telles quelles obtient 0.023 en validation croisée, mais environ 0.15 sur des images de type test, soit pire que prédire la moyenne (0.125). Tous les modèles sont donc entraînés sur des copies du train bruitées et décalées à la volée, et validés sur une copie bruitée et décalée fixe, la même pour tous. Un classifieur qui doit distinguer ces copies des vraies images de test atteint une AUC de 0.55 : la simulation est proche du vrai test.

## Résultats

MAE hors-fold (5 folds) sur la validation bruitée et décalée :

| Approche | MAE (dex) |
|---|---|
| Moyenne d'entraînement | 0.125 |
| Régression linéaire sur log(rayon de l'anneau) | 0.113 |
| LightGBM, 48 features physiques recentrées sur la lentille | 0.033 |
| CNN ResNet avec tête de position (2 graines) | 0.0264 |
| Ensemble pondéré (soumission finale) | 0.0264 |

Soumission finale : `outputs/submission_ensemble.csv`. Rapport : `report/rapport.pdf`.

## Reproduire

```
python -m venv .venv
.venv/Scripts/pip install numpy pandas scipy scikit-learn lightgbm matplotlib torch
```

Mettre `train_images.npy`, `train_labels.csv` et `test_images.npy` (Kaggle) à la racine. Ils ne sont pas versionnés. Tout tourne sur CPU. Depuis `src/` :

```
python train_cnn.py --stage loc  --epochs 40                   # ~10 min, décalages des lentilles du test
python train_cnn.py --stage mass --epochs 80 --seed 0 --tag s0  # ~1h45
python train_cnn.py --stage mass --epochs 80 --seed 1 --tag s1  # ~1h45
python train_gbm.py --center cnn --cnn_tag s0
python ensemble.py cnn_s0 cnn_s1 lgbm_center-cnn               # -> outputs/submission_ensemble.csv
```

Analyses du rapport : `adversarial.py`, `ablation_shift.py`, `train_gbm.py --center none`, `figures.py`.

| Fichier | Contenu |
|---|---|
| `src/common.py` | chargement, modèle de bruit, folds, écriture de la soumission |
| `src/features.py` | features physiques : rayon d'Einstein, profil radial, azimut, composantes |
| `src/cnn.py` | augmentations (D4, translation, bruit), ResNet, EMA, TTA |
| `src/train_cnn.py` | entraînement du CNN en 5 folds |
| `src/train_gbm.py` | régression linéaire, Ridge et LightGBM sur les features |
| `src/ensemble.py` | mélange pondéré des prédictions hors-fold |
| `src/adversarial.py` | validation adversariale train simulé contre test |
| `src/ablation_shift.py` | effet de la simulation du bruit et du décalage |

---

# Galaxy Mass Regression (Kaggle competition 2, IFT3395/IFT6390)

Regression: predict log10 of the mass of a galaxy acting as a strong gravitational lens, from a 64×64 image. The metric is MAE in dex.

## The catch: test images don't look like training images

- Noise: training images are noiseless (57 % of pixels are exactly 0). Test images have a Gaussian background σ ≈ 0.134 plus a Poisson part (variance ≈ I / 40).
- Position: in training the lens is always at the image centre. In test it is shifted by up to about ±10 px, which we estimated with a localisation CNN.

A model trained on the raw images scores 0.023 in cross-validation but about 0.15 on test-like images, worse than predicting the mean (0.125). So every model is trained on noisy, shifted copies of the training set generated on the fly, and validated on one fixed noisy, shifted copy shared by all models. A classifier asked to tell these copies from real test images reaches an AUC of 0.55: the simulation is close to the real test set.

## Results

Out-of-fold MAE (5 folds) on the noisy, shifted validation set:

| Approach | MAE (dex) |
|---|---|
| Training mean | 0.125 |
| Linear regression on log(ring radius) | 0.113 |
| LightGBM, 48 physics features re-centred on the lens | 0.033 |
| ResNet CNN with a position head (2 seeds) | 0.0264 |
| Weighted ensemble (final submission) | 0.0264 |

Final submission: `outputs/submission_ensemble.csv`. Report (in French): `report/rapport.pdf`.

## Reproducing

```
python -m venv .venv
.venv/Scripts/pip install numpy pandas scipy scikit-learn lightgbm matplotlib torch
```

Put `train_images.npy`, `train_labels.csv` and `test_images.npy` (from Kaggle) at the repo root. They are not tracked. Everything runs on CPU. From `src/`:

```
python train_cnn.py --stage loc  --epochs 40                   # ~10 min, test lens offsets
python train_cnn.py --stage mass --epochs 80 --seed 0 --tag s0  # ~1h45
python train_cnn.py --stage mass --epochs 80 --seed 1 --tag s1  # ~1h45
python train_gbm.py --center cnn --cnn_tag s0
python ensemble.py cnn_s0 cnn_s1 lgbm_center-cnn               # -> outputs/submission_ensemble.csv
```

Analyses used in the report: `adversarial.py`, `ablation_shift.py`, `train_gbm.py --center none`, `figures.py`.
