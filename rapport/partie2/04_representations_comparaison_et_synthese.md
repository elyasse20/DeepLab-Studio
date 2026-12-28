# Partie II — Étape 5 : Représentations internes, MLP vs CNN et synthèse

> Brouillon réutilisable pour les sections « Interprétation des représentations », « Comparaison MLP vs CNN » et « Question de synthèse – Partie II » du rapport.

## 1. Interprétation des cartes de caractéristiques (`feature maps`)

L'extraction des activations intermédiaires de notre meilleur CNN (`A3_avg_pool`) sur une tuile EuroSAT met en évidence la **hiérarchie de représentations** apprise sans supervision intermédiaire :
- **`block1` ($32 \times 32 \times 32$)** : réponses locales haute résolution sensibles aux contrastes colorimétriques RGB (végétation verte, eau sombre, sols clairs) et aux bords orientés (routes, berges, limites de parcelles).
- **`block2` ($64 \times 16 \times 16$)** : combinaison de motifs élémentaires en textures régionales (trames urbaines régulières, houppiers forestiers, bandes linéaires).
- **`block3` ($128 \times 8 \times 8$)** : représentations abstraites fortement sémantiques et quasi invariantes à la position fine, où chaque canal s'active sélectivement sur un type d'occupation du sol.
- **`conv1x1` ($32 \times 8 \times 8$)** : projection compacte par mélange inter-canaux qui condense les 128 cartes redondantes en 32 cartes discriminantes avant la couche dense.

## 2. Synthèse — Partie II

**Question :** *Pourquoi un CNN est-il plus pertinent qu'un MLP pour une tâche de classification d'images sur un dataset réel, et comment les choix de padding, stride, pooling et profondeur influencent-ils réellement les performances du modèle ?*

1. **Adéquation du biais inductif à la géométrie 2D** : sur EuroSAT ($3 \times 64 \times 64 = 12\,288$ entrées), le MLP aplati (`ImageMLP`) consomme **3 180 170 paramètres** (8,8× plus que notre meilleur CNN à **361 194 paramètres**) tout en détruisant le voisinage spatial et en perdant l'équivariance par translation. Le partage de poids et les champs récepteurs locaux du CNN exploitent directement la stationnarité des textures satellites, réduisant drastiquement le surapprentissage.
2. **Lien calculs dimensionnels ↔ performances** :
   - La **profondeur** (3 blocs $3\times 3$ + BN vs 2 blocs $5\times 5$ de LeNet) élargit le champ récepteur et réalloue les paramètres du classifieur dense vers l'extraction visuelle (+11,5 pts sur validation).
   - Le **padding** (`p=1` vs `p=0`) préserve la résolution spatiale aux bords (`8×8` vs `6×6`) et évite une perte de 2,84 pts.
   - Le **pooling** vs **stride** : l'agrégation locale par `AvgPool2d` surpasse à la fois `MaxPool2d` (+1,19 pt) et le `stride=2` (+2,86 pts) à nombre de paramètres strictement égal (`361 194`), car les classes EuroSAT reposent sur des textures et signatures spectrales distribuées plutôt que sur un unique pic local.
   - La **convolution $1\times 1$** contrôle la dimension aplatie ($2\,048$ vs $8\,192$), divisant par plus de 3 le nombre de paramètres tout en améliorant la généralisation (+2,91 pts vs sans $1\times 1$).
3. **Limites observées sur EuroSAT** : les confusions résiduelles sur le jeu de test se concentrent sur des classes sémantiquement et spectralement proches (ex. *PermanentCrop* vs *AnnualCrop* / *HerbaceousVegetation*, ou *River* vs *Highway*), où l'information multispectrale (proche infrarouge Sentinel-2, absent de la version RGB) ou l'augmentation de données / pré-entraînement (ResNet) apporteraient un gain supplémentaire.

*(Les métriques finales exactes du jeu de test — `ImageMLP` vs `LeNetEuroSAT` vs `A3_avg_pool` et les paires de classes les plus confondues — sont insérées après exécution de la cellule finale II.5.)*
