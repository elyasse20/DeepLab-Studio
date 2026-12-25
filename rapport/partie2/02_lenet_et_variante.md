# Partie II — Étape 3 : LeNet classique vs variante améliorée

> Brouillon réutilisable pour les sections « Implémentation » et « Étude expérimentale » de la Partie II.

## 1. Classification multiclasse : Softmax et entropie croisée

Pour $K = 10$ classes, la couche de sortie produit un vecteur de logits $\mathbf{z} \in \mathbb{R}^{10}$. Les probabilités a posteriori sont obtenues par Softmax :

$$
\hat{p}_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad
\mathcal{L}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \log \hat{p}_{i,\, y_i}
$$

En PyTorch, `nn.CrossEntropyLoss` combine `LogSoftmax` et `NLLLoss` en une seule opération numériquement stable (on ne place donc **jamais** de Softmax en sortie du modèle pendant l'entraînement).

## 2. Comparaison architecturale : LeNet vs Variante améliorée

| Composant | `LeNetFashion` | `FlexibleCNN` (variante améliorée) | Effet attendu |
|---|---|---|---|
| Noyaux & Padding | $5 \times 5$ (`p=2` puis `p=0`) | $3 \times 3$ (`p=1` partout, *same*) | Préserve l'information aux bords jusqu'au pooling |
| Filtres | $(6, 16)$ | $(32, 64)$ | Plus grande diversité de détecteurs visuels |
| Normalisation | Aucune | `BatchNorm2d` après chaque conv | Stabilise la distribution des activations et accélère la convergence |
| Pooling | `AvgPool2d(2, 2)` | `MaxPool2d(2, 2)` | Retient les activations saillantes (bords/textures) avec invariance locale |
| Convolution $1 \times 1$ | Absente | `Conv 1x1 (64 -> 32)` + BN + ReLU | Mélange inter-canaux + divise par 2 la dimension aplatie ($32\times 7\times 7 = 1568$ au lieu de $3136$) |
| Régularisation | Aucune | `Dropout(0.25)` + `weight_decay` | Limite le surapprentissage du classifieur dense |
