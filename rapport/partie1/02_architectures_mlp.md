# Partie I — Étape 2 : `nn.Sequential` vs classe personnalisée, `named_parameters()` et `state_dict()`

> Brouillon réutilisable pour la section « Implémentation » du rapport.

## 1. Architecture retenue

Pour les $d = 91$ variables issues du prétraitement d'Adult Income, on implémente un MLP à deux couches cachées :

$$
\mathbb{R}^{91} \xrightarrow{\text{Linear}(91, 128) + \text{ReLU} + \text{Dropout}(0.2)} \mathbb{R}^{128}
\xrightarrow{\text{Linear}(128, 64) + \text{ReLU} + \text{Dropout}(0.2)} \mathbb{R}^{64}
\xrightarrow{\text{Linear}(64, 1)} \mathbb{R}
$$

Nombre théorique de paramètres :

$$
N = (91 \times 128 + 128) + (128 \times 64 + 64) + (64 \times 1 + 1) = 11\,776 + 8\,256 + 65 = 20\,097
$$

Ce compromis ($N \approx 20\,000$ pour $34\,153$ exemples d'entraînement) offre une capacité suffisante pour capturer des interactions non linéaires entre variables socio-démographiques tout en limitant le surapprentissage grâce au Dropout ($p = 0.2$).

La sortie est un **logit brut** $z \in \mathbb{R}$ (sans activation sigmoïde), couplé à `nn.BCEWithLogitsLoss`, qui calcule $-\log \sigma(z) = \log(1 + e^{-z})$ de façon numériquement stable.

## 2. `nn.Sequential` vs sous-classement de `nn.Module`

| Critère | `nn.Sequential` | Classe personnalisée (`class TabularMLP(nn.Module)`) |
|---|---|---|
| Graphe de calcul | Strictement séquentiel : $f_k \circ \dots \circ f_1(x)$ | Arbitraire : connexions résiduelles, branches parallèles, entrées/sorties multiples, logique conditionnelle |
| Clés du `state_dict` | Indexées numériquement (`0.weight`, `3.weight`, `6.weight`) | Sémantiques (`fc1.weight`, `fc2.weight`, `out.weight`), indépendantes de l'ajout d'une couche intermédiaire |
| Lisibilité / maintenance | Concis pour des blocs simples | Indispensable dès que l'architecture dépasse une chaîne (ex. LeNet, Seq2Seq) |
| Équivalence fonctionnelle | Strictement identique à poids égaux (vérifié par `torch.allclose`) | Strictement identique à poids égaux |

## 3. `named_parameters()` vs `state_dict()`

- **`model.named_parameters()`** : itérateur sur les `(nom, nn.Parameter)` **apprenables** (ou gelés via `requires_grad=False`) enregistrés récursivement dans le graphe de sous-modules. C'est ce que l'optimiseur met à jour (`optimizer = Adam(model.parameters(), ...)`).
- **`model.state_dict()`** : `OrderedDict` sérialisable contenant **tous les tenseurs persistants** du modèle, c'est-à-dire :
  1. les paramètres (`nn.Parameter`),
  2. les **buffers persistants** (`register_buffer`), qui ne reçoivent pas de gradient mais font partie de l'état du modèle (ex. `running_mean`, `running_var` et `num_batches_tracked` dans `nn.BatchNorm1d`).

Pour un MLP composé uniquement de `Linear`, `ReLU` et `Dropout` (sans `BatchNorm`), `named_parameters()` et `state_dict()` exposent exactement les mêmes 6 tenseurs. Dès qu'une couche à état non apprenable (comme `BatchNorm1d`) est présente, `state_dict()` contient des clés supplémentaires absentes de `named_parameters()`. C'est pourquoi la sauvegarde d'un modèle en PyTorch passe **toujours** par `torch.save(model.state_dict(), path)` et jamais par les seuls paramètres.
