# Partie I — Étape 4 : Stratégies d'initialisation et problème de symétrie

> Brouillon réutilisable pour les sections « Étude théorique » et « Étude expérimentale » du rapport.

## 1. Le problème de symétrie (initialisation constante)

Soit une couche cachée $\mathbf{z}^{(1)} = W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}$ où tous les poids valent une constante $c \in \mathbb{R}$ et $\mathbf{b}^{(1)} = \mathbf{0}$. Pour tout couple de neurones $(j, k)$ de cette couche :

$$
z_j^{(1)} = c \sum_{i=1}^{d_{\text{in}}} x_i = z_k^{(1)} \implies h_j^{(1)} = h_k^{(1)}
$$

Lors de la rétropropagation, si la couche suivante est également symétrique ($W_{:,j}^{(2)} = W_{:,k}^{(2)}$), alors :

$$
\delta_j^{(1)} = \delta_k^{(1)} \implies \frac{\partial \mathcal{L}}{\partial W_{j,:}^{(1)}} = \delta_j^{(1)}\mathbf{x}^\top = \frac{\partial \mathcal{L}}{\partial W_{k,:}^{(1)}}
$$

Par récurrence sur les itérations de descente de gradient, **toutes les lignes de $W^{(1)}$ restent identiques pour toujours** ($\mathrm{rang}(W^{(1)}) \le 1$) : les 128 neurones cachés se comportent comme **un seul neurone répété 128 fois**.

Deux cas distincts :
- **$c = 0$ (`constante_0`)** : $\mathbf{h}^{(1)} = \mathbf{0}$ et $W^{(2)} = 0 \implies \boldsymbol{\delta}^{(1)} = \mathbf{0}$. Seul le biais de sortie $b^{(L)}$ est mis à jour et converge vers le log-odds empirique $\log\frac{\pi}{1-\pi}$ ; le réseau reste bloqué au classifieur constant.
- **$c \neq 0$ (`constante_0.1`)** : les gradients ne sont pas nuls et les poids évoluent, **mais à l'identique pour tous les neurones d'une même couche**. La capacité effective du réseau s'effondre au rang 1.

*Note méthodologique :* dans l'expérience comparative, on fixe **`dropout = 0.0`** pour tous les modèles afin d'isoler strictement le facteur initialisation (avec Dropout actif, le masquage aléatoire par neurone briserait accidentellement la symétrie).

## 2. Préservation de la variance : initialisation gaussienne vs Xavier (Glorot)

Pour une couche linéaire $z_j = \sum_{i=1}^{d_{\text{in}}} W_{ji} h_i$ avec entrées et poids centrés indépendants :

$$
\mathrm{Var}(z_j) = d_{\text{in}}\,\mathrm{Var}(W)\,\mathrm{Var}(h)
$$

- Si $\mathrm{Var}(W)$ est **trop grande** (ex. gaussienne $\mathcal{N}(0, 1^2)$ avec $d_{\text{in}} = 91$), la variance des pré-activations est multipliée par $d_{\text{in}}$ à chaque couche : les logits initiaux explosent, la sigmoïde sature ($\hat{p} \in \{0, 1\}$), les gradients deviennent instables ou mal conditionnés.
- Si $\mathrm{Var}(W)$ est **trop petite** (ex. $\mathcal{N}(0, 0{,}01^2)$), les activations et gradients s'atténuent à travers les couches profondes.
- **Xavier / Glorot (2010)** impose un compromis entre préservation de la variance en propagation avant ($\mathrm{Var}(W) = 1/d_{\text{in}}$) et en rétropropagation ($\mathrm{Var}(W) = 1/d_{\text{out}}$) :

$$
\mathrm{Var}(W) = \frac{2}{d_{\text{in}} + d_{\text{out}}}
\quad\Longleftrightarrow\quad
W_{ji} \sim \mathcal{U}\!\left(-\sqrt{\frac{6}{d_{\text{in}} + d_{\text{out}}}},\, +\sqrt{\frac{6}{d_{\text{in}} + d_{\text{out}}}}\right)
$$

*(Remarque : pour ReLU, qui annule la moitié négative des pré-activations, l'initialisation de He/Kaiming utilise $\mathrm{Var}(W) = 2/d_{\text{in}}$ ; sur un MLP peu profond de 2 couches cachées avec Adam, Xavier et Kaiming donnent des dynamiques très proches.)*
