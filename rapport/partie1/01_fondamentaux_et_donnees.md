# Partie I — Étape 1 : fondamentaux PyTorch et préparation des données

> Brouillon réutilisable pour la section « Étude théorique » et « Méthodologie » du rapport.

## 1. Du modèle mathématique au code

### 1.1 Propagation avant d'un MLP

Un MLP à $L$ couches transforme une entrée $\mathbf{x} \in \mathbb{R}^{d}$ par une suite de transformations affines suivies de non-linéarités :

$$
\mathbf{h}^{(0)} = \mathbf{x}, \qquad
\mathbf{z}^{(l)} = W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}, \qquad
\mathbf{h}^{(l)} = \sigma\!\left(\mathbf{z}^{(l)}\right), \quad l = 1, \dots, L-1
$$

Pour la classification binaire, la dernière couche produit un score réel (logit) $z = \mathbf{w}^{(L)\top}\mathbf{h}^{(L-1)} + b^{(L)}$, transformé en probabilité par la sigmoïde :

$$
\hat{p} = P(y = 1 \mid \mathbf{x}) = \frac{1}{1 + e^{-z}}
$$

Sans $\sigma$ non linéaire (ReLU, $\sigma(t) = \max(0,t)$), la composition de couches affines resterait affine : le réseau ne serait pas plus expressif qu'une régression logistique.

### 1.2 Fonction de perte : entropie croisée binaire

Sur un mini-lot de $B$ exemples :

$$
\mathcal{L}(\theta) = -\frac{1}{B}\sum_{i=1}^{B}\Big[y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\Big]
$$

C'est la log-vraisemblance négative d'un modèle de Bernoulli. En pratique on utilise `nn.BCEWithLogitsLoss`, qui reçoit le logit $z$ et combine sigmoïde + log de façon numériquement stable (évite $\log 0$).

### 1.3 Rétropropagation (règle de chaîne)

On cherche $\nabla_\theta \mathcal{L}$ pour tous les paramètres $\theta = \{W^{(l)}, \mathbf{b}^{(l)}\}$. En notant $\boldsymbol{\delta}^{(l)} = \partial \mathcal{L} / \partial \mathbf{z}^{(l)}$ :

$$
\boldsymbol{\delta}^{(L)} = \hat{p} - y \quad \text{(sigmoïde + BCE)}
$$

$$
\boldsymbol{\delta}^{(l)} = \left(W^{(l+1)\top}\boldsymbol{\delta}^{(l+1)}\right) \odot \sigma'\!\left(\mathbf{z}^{(l)}\right)
$$

$$
\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \boldsymbol{\delta}^{(l)}\,\mathbf{h}^{(l-1)\top}, \qquad
\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}
$$

Le gradient se propage de la sortie vers l'entrée ; chaque couche réutilise le $\boldsymbol{\delta}$ de la couche suivante (programmation dynamique : coût du même ordre qu'une propagation avant).

Mise à jour par descente de gradient (taux d'apprentissage $\eta$) :

$$
\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}
$$

### 1.4 Autograd : ce que fait PyTorch

- Chaque opération sur un tenseur avec `requires_grad=True` est enregistrée dans un **graphe de calcul dynamique** (construit à chaque propagation avant).
- `loss.backward()` parcourt ce graphe à l'envers en appliquant la règle de chaîne et **accumule** (`+=`) les gradients dans l'attribut `.grad` de chaque feuille.
- D'où l'obligation d'appeler `optimizer.zero_grad()` à chaque itération ; sinon les gradients de plusieurs lots s'additionnent.
- `torch.no_grad()` désactive l'enregistrement du graphe (évaluation : moins de mémoire, plus rapide).

Cycle d'entraînement canonique :

```python
optimizer.zero_grad()          # 1. remettre .grad à zéro
logits = model(x)              # 2. propagation avant (construit le graphe)
loss = criterion(logits, y)    # 3. perte scalaire
loss.backward()                # 4. rétropropagation : remplit p.grad
optimizer.step()               # 5. theta <- theta - eta * grad
```

## 2. Les objets PyTorch

| Concept | Rôle | À retenir |
|---|---|---|
| `nn.Module` | Classe de base de tout modèle ou couche | On définit les sous-modules dans `__init__` et le calcul dans `forward` ; on appelle `model(x)` (et non `model.forward(x)`) pour déclencher les hooks. |
| `nn.Parameter` | Tenseur enregistré comme paramètre apprenable | `requires_grad=True` par défaut ; détecté automatiquement par `model.parameters()` quand il est attribut d'un module. |
| Gradient `.grad` | $\partial \mathcal{L}/\partial \theta$, même forme que $\theta$ | `None` tant qu'aucun `backward()` n'a eu lieu. |
| `state_dict()` | `OrderedDict` nom → tenseur | Contient paramètres **et buffers** (ex. moyennes courantes de BatchNorm) ; c'est ce qu'on sauvegarde avec `torch.save`. |
| `device` | Où vivent tenseurs et calculs (`cpu`, `cuda`) | Modèle et données doivent être sur le même device, sinon `RuntimeError`. `model.to(device)` déplace les paramètres ; `x.to(device)` renvoie une copie. |
| `model.train()` / `model.eval()` | Mode du module | Change le comportement de Dropout/BatchNorm ; n'a rien à voir avec le calcul des gradients. |

## 3. Préparation des données : principes méthodologiques

### 3.1 Séparation apprentissage / validation / test (70 / 15 / 15, stratifiée)

- **Train** : estimation des paramètres $\theta$.
- **Validation** : choix des hyperparamètres, early stopping, choix de l'initialisation.
- **Test** : utilisé **une seule fois**, à la fin, pour estimer la performance de généralisation. L'utiliser pour un choix le transformerait en ensemble de validation et biaiserait l'estimation de manière optimiste.

La **stratification** garantit que la proportion de la classe positive $\pi = P(y=1)$ est la même dans les trois sous-ensembles ; c'est important ici car les classes sont déséquilibrées.

### 3.2 Normalisation apprise sur le train seul

Standardisation de chaque variable numérique $j$ :

$$
\tilde{x}_j = \frac{x_j - \mu_j^{\text{train}}}{\sigma_j^{\text{train}}}
$$

$\mu$ et $\sigma$ sont estimés **sur le train uniquement** puis appliqués tels quels à la validation et au test. Les estimer sur tout le jeu serait une **fuite d'information** : le modèle bénéficierait indirectement de statistiques du test. Conséquence vérifiable : moyenne ≈ 0 et écart-type ≈ 1 sur le train, mais seulement *approximativement* sur validation/test.

Pourquoi normaliser ? Des variables d'échelles très différentes (âge ~ 40, `capital-gain` jusqu'à ~ 100 000) produisent une surface de perte mal conditionnée : la descente de gradient oscille selon les directions de grande échelle et progresse lentement selon les autres.

### 3.3 Variables asymétriques : transformation $\log(1+x)$

`capital-gain` et `capital-loss` sont nulles pour la grande majorité des individus, avec une longue queue. $\log(1+x)$ comprime la queue (et vaut 0 en 0) ; la standardisation qui suit n'est alors plus dominée par quelques valeurs extrêmes.

### 3.4 Encodage des variables catégorielles : one-hot

Une variable à $K$ modalités devient $K$ indicatrices binaires. Un encodage entier (0, 1, 2…) imposerait un ordre et des distances arbitraires entre modalités (« Sales » serait « entre » deux autres métiers), ce qui n'a pas de sens pour une couche affine.

### 3.5 Valeurs manquantes

Dans Adult, elles concernent `workclass`, `occupation` et `native-country`. Choix retenu : une **modalité explicite « Inconnu »** plutôt que la modalité la plus fréquente, car le fait d'être manquant peut être informatif (ex. personnes sans emploi déclaré) et l'imputation par le mode inventerait une information. Les numériques (pas de manquants dans cette version) passent par une imputation médiane par sécurité.

### 3.6 Doublons

Des lignes strictement identiques peuvent tomber à la fois dans le train et le test : le modèle serait évalué sur des exemples déjà vus. On les supprime avant le split.
