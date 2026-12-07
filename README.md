# Galaxy mass regression (IFT3395/IFT6390, compétition 2)

Prédiction de log10(M) de la lentille à partir d'images 64×64.

## Constat principal
Le jeu de test n'est **pas** distribué comme le train :
1. **Bruit** : le train est sans bruit (57 % des pixels valent exactement 0) ; le test contient un bruit
   blanc gaussien σ ≈ 0.134 plus une composante poissonienne (variance ≈ I / 40).
2. **Décalage** : dans le train la lentille est toujours au centre (31.5, 31.5) ; dans le test elle est
   décalée d'environ ±10 px (distribution ≈ uniforme, estimée par un CNN de localisation).

Tous les modèles sont donc entraînés sur des copies du train **bruitées et décalées à la volée**, et
validés sur une copie bruitée + décalée fixe (même pour tous les modèles). La validation adversariale
(AUC train simulé vs test = 0.55) confirme que cette simulation reproduit le domaine de test.

## Résultats (MAE hors-fold, 5 folds, validation bruitée + décalée)
| Approche | MAE (dex) |
|---|---|
| Moyenne d'entraînement | 0.125 |
| A. Linéaire sur log(rayon) | 0.113 |
| B. LightGBM, 48 features physiques recentrées | 0.033 |
| C. CNN ResNet + tête de position (×2 graines) | 0.0264 |
| **Ensemble (soumission finale)** | **0.0264** |

Soumission finale : `outputs/submission_ensemble.csv`. Rapport : `report/rapport.pdf`.

## Installation
```
python -m venv .venv
.venv/Scripts/pip install numpy pandas scipy scikit-learn scikit-image lightgbm matplotlib torch
```
Les fichiers de données (`train_images.npy`, `train_labels.csv`, `test_images.npy`) doivent être à la
racine. CPU suffisant (aucun GPU utilisé).

## Reproduire la meilleure soumission
Depuis `src/` :
```
python train_cnn.py --stage loc  --epochs 40                  # ~10 min : décalages des lentilles de test
python train_cnn.py --stage mass --epochs 80 --seed 0 --tag s0 # ~1h45 (5 folds)
python train_cnn.py --stage mass --epochs 80 --seed 1 --tag s1 # ~1h45
python train_gbm.py --center cnn --cnn_tag s0                  # features recentrées + LightGBM
python ensemble.py cnn_s0 cnn_s1 lgbm_center-cnn               # -> outputs/submission_ensemble.csv
```
Analyses pour le rapport : `adversarial.py`, `ablation_shift.py`, `train_gbm.py --center none`,
`figures.py`.

## Fichiers
| Fichier | Rôle |
|---|---|
| `src/common.py` | chargement, modèle de bruit, folds stratifiés, écriture de la soumission |
| `src/features.py` | features physiques (rayon d'Einstein, profil radial, azimut, composantes) |
| `src/cnn.py` | augmentations (D4, translation sous-pixel, bruit), ResNet pré-activation, EMA, TTA D4 |
| `src/train_cnn.py` | entraînement K-fold du CNN (tête masse + tête position auxiliaire) |
| `src/train_gbm.py` | régression linéaire / Ridge / LightGBM sur features |
| `src/ensemble.py` | mélange pondéré des prédictions hors-fold (poids évalués en CV imbriquée) |
| `src/adversarial.py` | validation adversariale train simulé vs test |
| `src/ablation_shift.py` | effet de la simulation bruit/décalage sur l'erreur |
