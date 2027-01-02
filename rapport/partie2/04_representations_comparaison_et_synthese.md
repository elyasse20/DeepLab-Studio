# Partie II — Étape 5 : Représentations internes, MLP vs CNN et synthèse

> Brouillon finalisé pour les sections « Interprétation des représentations », « Comparaison MLP vs CNN » et « Question de synthèse – Partie II » du rapport.

## 1. Interprétation des cartes de caractéristiques (`feature maps`)

L'extraction des activations intermédiaires du meilleur CNN (`A3_avg_pool`) sur une tuile EuroSAT (`Highway`) met en évidence la **hiérarchie de représentations** apprise sans supervision intermédiaire :
- **`block1` ($32 \times 32 \times 32$)** : réponses locales haute résolution sensibles aux contrastes colorimétriques RGB (végétation, bitume, sols) et aux bords orientés (tracé linéaire de la route).
- **`block2` ($64 \times 16 \times 16$)** : combinaison de motifs élémentaires en textures régionales (bandes directionnelles, zones homogènes adjacentes).
- **`block3` ($128 \times 8 \times 8$)** : représentations abstraites à large champ récepteur, fortement sélectives sur le type d'occupation du sol.
- **`conv1x1` ($32 \times 8 \times 8$)** : projection compacte par mélange inter-canaux qui condense les 128 cartes en 32 cartes discriminantes avant la couche dense.

## 2. Comparaison finale sur le jeu de TEST EuroSAT (4 050 images)

| Modèle | Paramètres | Temps train (s) | Accuracy | Precision macro | Recall macro | F1-macro | F1-weighted |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ImageMLP (12288→256→128)` | 3 180 170 | 179.39 | 59.56 % | 0.5982 | 0.6006 | 0.5924 | 0.5906 |
| `LeNetEuroSAT` | 390 326 | 199.73 | 82.17 % | 0.8179 | 0.8175 | 0.8147 | 0.8196 |
| **`Meilleur CNN (A3_avg_pool)`** | **361 194** | **265.23** | **93.23 %** | **0.9304** | **0.9306** | **0.9301** | **0.9322** |

### Analyse par classe (`A3_avg_pool` sur test)
- **Généralisation remarquable** : `val_acc = 93.14 %` $\to$ `test_acc = 93.23 %`, `val_f1_macro = 0.9290` $\to$ `test_f1_macro = 0.9301` (aucun surapprentissage de sélection).
- **Classes les plus faciles** : *Residential* (`F1 = 0.9823`), *Forest* (`0.9775`), *SeaLake* (`0.9768`) — signatures texturales et spectrales très distinctives.
- **Classes les plus difficiles** : *River* (`0.8848`), *PermanentCrop* (`0.8880`), *AnnualCrop* (`0.9063`), avec des confusions attendues entre classes végétales proches (ex. *HerbaceousVegetation* $\to$ *PermanentCrop* : 21 erreurs, 4.67 %).

## 3. Synthèse — Partie II

**Question :** *Pourquoi un CNN est-il plus pertinent qu'un MLP pour une tâche de classification d'images sur un dataset réel, et comment les choix de padding, stride, pooling et profondeur influencent-ils réellement les performances du modèle ?*

1. **Adéquation du biais inductif à la géométrie 2D** : sur EuroSAT ($3 \times 64 \times 64 = 12\,288$ entrées), `ImageMLP` mobilise **3 180 170 paramètres** (8,8× plus que `A3_avg_pool`) mais plafonne à **59,56 %** d'accuracy (`F1-macro = 0.5924`). Privé de localité et d'équivariance par translation, il surapprend les positions absolues des pixels. Avec 8,8× moins de paramètres (**361 194**), le CNN atteint **93,23 %** (+33,67 pts) en exploitant le partage spatial des poids et la hiérarchie multi-échelle.
2. **Lien calculs dimensionnels $\leftrightarrow$ performances** :
   - **Profondeur & répartition des paramètres** : passer de `LeNetEuroSAT` (2 blocs $5\times 5$, 99,3 % des poids dans le FC) à 3 blocs $3\times 3$ + BN + `1×1` réduit le nombre de paramètres (`390 k → 361 k`) tout en gagnant **+11,06 pts** sur le test (`82,17 % → 93,23 %`).
   - **Padding (`p=1` vs `p=0`)** : préserve les bords des tuiles (`8×8` vs `6×6`) et évite une perte de `−2,84 pts` sur validation.
   - **Pooling vs Stride** : `AvgPool2d` surpasse `MaxPool2d` (`+1,19 pt`) et `stride=2` (`+2,86 pts`) à paramètres strictement égaux (`361 194`), car la reconnaissance satellitaire repose sur des textures distribuées et des signatures spectrales moyennes.
   - **Convolution $1\times 1$** : compresse les canaux (`128 → 32`) et divise les paramètres par 3,17 (`361 k` vs `1,14 M`) tout en améliorant la généralisation (`+2,91 pts`).
3. **Limites observées** : les erreurs résiduelles concernent des classes spectralement proches en RGB (cultures annuelles/permanentes, végétation herbacée, rivières/routes). L'exploitation des bandes multispectrales Sentinel-2 (proche infrarouge), la *data augmentation* (rotations/symétries diédrales, invariantes pour des vues aériennes) ou le transfert d'un backbone ResNet permettraient de franchir un palier supplémentaire.
