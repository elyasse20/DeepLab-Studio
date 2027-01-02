# Partie III — Étape 2 : Modèles de langage (RNN vs LSTM vs GRU) et Gradient Clipping

> Brouillon finalisé pour les sections « Implémentation » et « Étude expérimentale » de la Partie III.

## 1. Comparaison RNN vs GRU vs LSTM à conditions égales (Tatoeba EN, GPU T4)

Les trois architectures partagent exactement la même enveloppe (`Embedding(3705, 128, padding_idx=0)`, 2 couches `hidden_size=256`, `Dropout=0.2`, `Linear(256, 3705)`), le même optimiseur (`Adam`, `lr=2e-3`, `grad_clip=1.0`) et la même perte masquée (`ignore_index=PAD_IDX`).

| Modèle | Paramètres | Best epoch | Val loss | Val PPL | PPL courtes ($\le 6$) | PPL moyennes (7–10) | PPL longues ($\ge 11$) | Max grad norm | Temps total (s) | Temps / ép. (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RNN` | 1 656 825 | 15 | 3.1136 | 22.50 | 24.15 | 21.42 | 24.32 | 2.731 | 43.47 | 2.29 |
| `GRU` | 2 117 625 | 11 | 3.0004 | 20.09 | 21.43 | 19.30 | 21.34 | 1.806 | 33.59 | 2.24 |
| **`LSTM`** | **2 348 025** | **19** | **2.9874** | **19.83** | **20.87** | **19.07** | **21.14** | **1.589** | **49.77** | **2.49** |

### Interprétation
1. **Avantage net des cellules à portes** : `LSTM` (`19.83`) et `GRU` (`20.09`) abaissent la perplexité de validation de **2,4 à 2,7 points** par rapport au `RNN` simple (`22.50`), sur **toutes** les tranches de longueur.
2. **Mémoire contextuelle selon la longueur** : sur les phrases longues ($\ge 11$ tokens), l'écart atteint **−3,18 pts** en faveur du `LSTM` (`21.14` vs `24.32`), illustrant concrètement la préservation de l'information à longue portée par la cellule $\mathbf{c}_t$ (et la porte de mise à jour $\mathbf{z}_t$ du `GRU`). *(La perplexité légèrement plus haute sur les phrases très courtes $\le 6$ s'explique par le poids relatif plus fort du premier token après `<BOS>`, intrinsèquement très incertain.)*
3. **Stabilité intrinsèque du gradient** : la norme maximale du gradient diminue nettement de `2.731` (`RNN`) à `1.806` (`GRU`) puis `1.589` (`LSTM`), confirmant l'effet régulateur des portes sur la BPTT.
4. **Compromis efficacité `GRU` vs `LSTM`** : `GRU` obtient une perplexité quasi identique au `LSTM` (`+0.26 pt`) avec **−9,8 % de paramètres**, une convergence plus rapide (`11` vs `19` époques) et **−32 % de temps d'entraînement** (`33.59 s` vs `49.77 s`).

## 2. Effet expérimental du Gradient Clipping (RNN, `lr=5e-3`, 10 époques)

| Configuration | Best epoch | Best Val loss | Best Val PPL | Max grad norm brute | Temps (s) | Divergence |
|---|---:|---:|---:|---:|---:|---|
| Sans clipping | 8 | 3.3726 | 29.15 | 2.595 | 20.31 | Non |
| Avec clipping ($\tau = 1.0$) | 8 | 3.3708 | 29.10 | 2.662 | 19.90 | Non |

### Interprétation critique
Sur ce corpus de phrases courtes ($L \le 15$) optimisé avec **Adam**, le gradient clipping produit un gain léger (`29.15 → 29.10`) sans différence de divergence. Deux raisons théoriques l'expliquent :
1. Le produit de jacobiens de la BPTT comporte au plus ~15 facteurs, limitant l'amplitude d'une explosion exponentielle (norme brute maximale $\approx 2{,}6$).
2. **Adam** normalise déjà chaque composante du gradient par $\sqrt{\hat{v}_t}$, ce qui amortit naturellement les pics isolés. Le clipping devient en revanche indispensable sur des séquences longues ($T \ge 50\text{–}100$) ou avec SGD.
