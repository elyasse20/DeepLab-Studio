# Partie II — Étape 4 : Étude d'ablation contrôlée (un facteur à la fois)

> Brouillon réutilisable pour la section « Étude expérimentale comparative » de la Partie II.

## 1. Protocole expérimental (règle du facteur unique)

Partant du modèle de référence **`Ref`** (`FlexibleCNN` amélioré : 3 blocs $3\times 3$, `channels=(32, 64, 128)`, `padding=1`, `conv_stride=1`, `MaxPool2d`, `BatchNorm2d`, `Conv 1×1` $128 \to 32$, `Dropout=0.25`), on évalue **5 variantes** en ne modifiant **qu'un seul facteur architectural à la fois**, à données, graine (`SEED=42`), optimiseur (`Adam`, `lr=1e-3`, `weight_decay=1e-4`) et protocole d'early stopping strictement identiques (sélection exclusivement sur validation ; le test reste intact) :

| Variante | Facteur isolé | Modification par rapport à `Ref` | Effet théorique attendu |
|---|---|---|---|
| `Ref` | — | `(32,64,128)`, `p=1`, `s=1`, `MaxPool`, `1×1=Oui` | Compromis capacité / régularisation / compacité |
| `A1_sans_padding` | **Padding** | `padding=0` (*valid*) | Rétrécissement spatial (`64→6` au lieu de `8`), perte d'information aux bords des tuiles satellite |
| `A2_stride2_sans_pool` | **Stride** | `conv_stride=2`, `pool_type='none'` | Même réduction spatiale (`64→8`) et même nombre de paramètres, mais sous-échantillonnage appris sans invariance locale de `MaxPool` |
| `A3_avg_pool` | **Type de pooling** | `pool_type='avg'` au lieu de `'max'` | Lissage spatial (moyenne) vs sélection des réponses saillantes (bords, routes, rivières) |
| `A4_moins_filtres` | **Nombre de filtres** | `channels=(16, 32, 64)` | Réduction forte de la capacité représentationnelle et du coût de calcul |
| `A5_sans_1x1` | **Convolution $1\times 1$** | `use_1x1=False` | Suppression du goulot : la dimension aplatie quadruple (`8192` vs `2048`), triplant le nombre total de paramètres (`1,14 M` vs `361 k`) avec risque accru de surapprentissage |

*(L'interprétation quantitative sera complétée à partir des métriques réelles issues de l'exécution sur Colab GPU T4.)*
