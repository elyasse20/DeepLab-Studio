# Partie II — Étape 3 : LeNet classique vs variante améliorée (EuroSAT — RGB 64×64)

> Brouillon réutilisable pour les sections « Implémentation » et « Étude expérimentale » de la Partie II.

## 1. Jeu de données : EuroSAT (Sentinel-2, RGB $3 \times 64 \times 64$)

EuroSAT regroupe **27 000 images satellite RGB** ($3 \times 64 \times 64 = 12\,288$ valeurs par image) réparties en **10 classes d'occupation des sols** (*AnnualCrop*, *Forest*, *HerbaceousVegetation*, *Highway*, *Industrial*, *Pasture*, *PermanentCrop*, *Residential*, *River*, *SeaLake*).

Contrairement aux images en niveaux de gris $28 \times 28$, EuroSAT exploite pleinement :
- la **corrélation croisée multi-canaux** dès la première couche ($C_{\text{in}} = 3$ canaux R, G, B) ;
- la **normalisation par canal** ($\mu_c, \sigma_c$ pour $c \in \{R, G, B\}$, estimés exclusivement sur les 70 % d'entraînement) ;
- le contraste spectaculaire de capacité paramétrique face à un MLP aplati (`12 288 -> 256 -> 128 -> 10` = **3 179 914 paramètres** contre **~361 000** pour le CNN amélioré).

## 2. Classification multiclasse : Softmax et entropie croisée

Pour $K = 10$ classes, la couche de sortie produit un vecteur de logits $\mathbf{z} \in \mathbb{R}^{10}$. Les probabilités a posteriori sont obtenues par Softmax :

$$
\hat{p}_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad
\mathcal{L}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \log \hat{p}_{i,\, y_i}
$$

`nn.CrossEntropyLoss` combine `LogSoftmax` et `NLLLoss` de façon numériquement stable.

## 3. Suivi dimensionnel sur EuroSAT $(3, 64, 64)$

### `LeNetEuroSAT`
| Couche | Paramètres $(k, p, s)$ | Formule $\lfloor(n+2p-k)/s\rfloor+1$ | Sortie $(C, H, W)$ | Nb paramètres |
|---|---|---|---|---|
| Entrée | — | — | $(3, 64, 64)$ | 0 |
| `Conv1` | $3 \to 6,\; k=5,\; p=2,\; s=1$ | $\lfloor(64+4-5)/1\rfloor+1 = 64$ | $(6, 64, 64)$ | $6(3\cdot 25 + 1) = 456$ |
| `AvgPool1` | $k=2,\; s=2$ | $\lfloor(64-2)/2\rfloor+1 = 32$ | $(6, 32, 32)$ | 0 |
| `Conv2` | $6 \to 16,\; k=5,\; p=0,\; s=1$ | $\lfloor(32-5)/1\rfloor+1 = 28$ | $(16, 28, 28)$ | $16(6\cdot 25 + 1) = 2\,416$ |
| `AvgPool2` | $k=2,\; s=2$ | $\lfloor(28-2)/2\rfloor+1 = 14$ | $(16, 14, 14)$ | 0 |
| `Flatten` + FC | $3136 \to 120 \to 84 \to 10$ | — | $(10,)$ | $387\,454$ |
| **Total** | | | | **390 326** |

### `FlexibleCNN` (variante améliorée : 3 blocs $3\times 3$ + BN + MaxPool + Conv $1\times 1$)
| Composant | `LeNetEuroSAT` | `FlexibleCNN` amélioré | Effet attendu |
|---|---|---|---|
| Noyaux & Padding | 2 blocs $5\times 5$ (`p=2` puis `p=0`) | 3 blocs $3\times 3$ (`p=1`, *same*) | Champ récepteur plus riche et préservation des bords |
| Filtres | $(6, 16)$ | $(32, 64, 128)$ | Détecteurs de couleurs, textures végétales et structures urbaines |
| Normalisation | Aucune | `BatchNorm2d` par bloc | Accélère et stabilise l'optimisation |
| Pooling | `AvgPool2d(2, 2)` | `MaxPool2d(2, 2)` | Extrait les motifs saillants (routes, rivières, toitures) |
| Convolution $1 \times 1$ | Absente | `Conv 1x1 (128 -> 32)` + BN + ReLU | Mélange inter-canaux et divise par 4 la taille aplatie ($32\times 8\times 8 = 2048$ au lieu de $8192$, soit $-68\,\%$ de paramètres !) |
| Régularisation | Aucune | `Dropout(0.25)` + `weight_decay` | Limite le surapprentissage |
