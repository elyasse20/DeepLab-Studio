# Partie II — Étape 4 : Étude d'ablation contrôlée (un facteur à la fois)

> Brouillon réutilisable pour la section « Étude expérimentale comparative » de la Partie II.

## 1. Protocole expérimental (règle du facteur unique)

Partant du modèle de référence **`Ref`** (`FlexibleCNN` amélioré : 3 blocs $3\times 3$, `channels=(32, 64, 128)`, `padding=1`, `conv_stride=1`, `MaxPool2d`, `BatchNorm2d`, `Conv 1×1` $128 \to 32$, `Dropout=0.25`), on évalue **5 variantes** en ne modifiant **qu'un seul facteur architectural à la fois**, à données, graine (`SEED=42`), optimiseur (`Adam`, `lr=1e-3`, `weight_decay=1e-4`) et protocole d'early stopping strictement identiques (sélection exclusivement sur validation ; le test reste intact).

## 2. Résultats expérimentaux sur EuroSAT (validation, GPU T4)

| Variante | Facteur isolé | Sortie conv | Paramètres | Best epoch | Val loss | Val Acc | Val F1-macro | Temps (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Ref (3x3+BN+MaxPool+1x1)` | Référence | `(32, 8, 8)` | 361 194 | 9 | 0.2520 | 91.95 % | 0.9173 | 155.7 |
| `A1_sans_padding` | Padding (`0` vs `1`) | `(32, 6, 6)` | 246 506 | 6 | 0.2962 | 89.11 % | 0.8897 | 145.3 |
| `A2_stride2_sans_pool` | Stride `2`, sans pool | `(32, 8, 8)` | 361 194 | 12 | 0.2964 | 90.27 % | 0.8993 | 221.8 |
| **`A3_avg_pool`** | **Pooling (`Avg` vs `Max`)** | **`(32, 8, 8)`** | **361 194** | **17** | **0.2087** | **93.14 %** | **0.9290** | **287.1** |
| `A4_moins_filtres` | Filtres `(16,32,64)` | `(16, 8, 8)` | 157 242 | 12 | 0.2733 | 90.99 % | 0.9067 | 235.1 |
| `A5_sans_1x1` | Sans Conv $1\times 1$ | `(128, 8, 8)` | 1 143 466 | 12 | 0.3067 | 89.04 % | 0.8871 | 233.5 |

## 3. Interprétation scientifique

1. **Supériorité nette d'`AvgPool2d` (`A3_avg_pool` : +1,19 pt d'accuracy, −0,043 de val_loss à paramètres égaux)** : contrairement aux datasets d'objets isolés sur fond neutre où `MaxPool` isole le pic d'activation le plus saillant, les tuiles satellites EuroSAT sont caractérisées par des **textures spatialement distribuées et des signatures spectrales moyennes** (canopée forestière, parcelles agricoles, pâturages, plans d'eau). `AvgPool2d` conserve l'information des 4 pixels de chaque fenêtre $2\times 2$ (au lieu d'en écarter 75 %) et propage un gradient plus lisse lors de la rétropropagation.
2. **Impact décisif de la convolution $1\times 1$ (`A5_sans_1x1` : −2,91 pts malgré 3,17× plus de paramètres)** : sans le goulot `1×1` ($128 \to 32$), la dimension aplatie quadruple ($8\,192$ contre $2\,048$), faisant exploser la première couche dense à plus d'un million de poids (`1 143 466` au total). Ce sur-paramétrage dégrade la généralisation (`val_loss = 0.3067`, pire score de toute l'étude) et prive le réseau du mélange non linéaire inter-canaux.
3. **Rôle du padding (`A1_sans_padding` : −2,84 pts)** : en mode *valid* (`p=0`), chaque convolution érode les bords des tuiles (`64 → 6×6` au lieu de `8×8`), sacrifiant des motifs fréquemment situés en périphérie (routes, rivières, lisières).
4. **Pooling vs Stride (`A2_stride2_sans_pool` : −1,68 pt à paramètres égaux)** : remplacer le pooling par un pas de 2 supprime l'agrégation locale invariante aux petites translations, rendant le sous-échantillonnage plus sensible au décalage exact des pixels.
5. **Nombre de filtres (`A4_moins_filtres` : −0,96 pt pour −56,5 % de paramètres)** : diviser la largeur par 2 (`157 k` paramètres) conserve 90,99 % d'accuracy, confirmant que la profondeur, la normalisation par lot et le goulot $1\times 1$ pèsent davantage que la seule largeur des couches.

**Décision sur validation :** **`A3_avg_pool`** est retenu comme meilleur CNN pour l'évaluation finale sur le jeu de test (Étape II.5).
