# Partie II — Étape 1 : Théorie des CNN et calculs manuels

> Brouillon réutilisable pour les sections « Étude théorique » et « Calculs manuels » de la Partie II du rapport.

## 1. Pourquoi un MLP est-il peu adapté aux images ?

Considérons une image satellite RGB EuroSAT de taille $3 \times 64 \times 64$ ($12\,288$ valeurs), ou une image haute résolution $3 \times 224 \times 224$ ($150\,528$ valeurs) :
1. **Explosion paramétrique** : une première couche dense de 256 neurones sur EuroSAT ($3 \times 64 \times 64$) exige déjà $12\,288 \times 256 = 3\,145\,728$ poids (plus de $3{,}1\text{ M}$ pour la seule couche 1 !), et $77\text{ M}$ sur $224 \times 224$, entraînant surapprentissage et coût mémoire prohibitif.
2. **Destruction de la topologie 2D** : l'aplatissement (`flatten`) détruit les relations de voisinage spatial. Un MLP est **invariant par permutation des pixels** : permuter aléatoirement tous les pixels d'une image de manière fixe ne change rien à sa capacité d'apprentissage, alors que le contenu visuel repose précisément sur la corrélation entre pixels voisins.
3. **Absence d'équivariance par translation** : si un motif (col, manche, semelle) est décalé de quelques pixels, le MLP doit réapprendre des poids distincts à chaque position.

## 2. Les principes fondateurs des CNN

1. **Localité (champ récepteur local)** : chaque neurone d'une carte de caractéristiques ne se connecte qu'à une petite fenêtre spatiale $k_H \times k_W$ de l'entrée, exploitant le fait que les corrélations les plus fortes sont locales.
2. **Partage des poids** : un même noyau (filtre) $K \in \mathbb{R}^{C_{\text{in}} \times k_H \times k_W}$ balaie toute l'image. Le nombre de paramètres d'une couche devient $C_{\text{out}}(C_{\text{in}} k_H k_W + 1)$, **indépendant de la résolution spatiale $H \times W$**. Ce partage induit une **équivariance par translation** : décaler l'entrée décale la carte de caractéristiques d'autant.
3. **Hiérarchie des représentations** : l'empilement de convolutions et de sous-échantillonnages (*pooling* ou *stride* > 1) élargit progressivement le **champ récepteur effectif** : les premières couches détectent des motifs bas niveau (bords, orientations, textures), les couches profondes assemblent ces motifs en parties d'objets (manches, cols, talons) puis en classes globales.

## 3. Corrélation croisée 2D multi-canaux et convolution $1 \times 1$

En deep learning, ce qu'on appelle « convolution » dans `nn.Conv2d` est mathématiquement une **corrélation croisée 2D** (sans retournement du noyau ; les poids étant appris, le retournement est sans effet).

Pour une entrée $X \in \mathbb{R}^{C_{\text{in}} \times H \times W}$, un banc de $C_{\text{out}}$ noyaux $K \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k_H \times k_W}$ et un biais $\mathbf{b} \in \mathbb{R}^{C_{\text{out}}}$ (avec padding $p$ et stride $s$) :

$$
Y_{o,\, i,\, j} = b_o + \sum_{c=0}^{C_{\text{in}}-1} \sum_{u=0}^{k_H-1} \sum_{v=0}^{k_W-1}
K_{o,\, c,\, u,\, v}\, \tilde{X}_{c,\, i\cdot s + u,\, j\cdot s + v}
$$

où $\tilde{X}$ désigne $X$ complétée de $p$ zéros sur chaque bord.

### Formule générale de la taille de sortie

Pour une dimension spatiale $n$ (hauteur $H$ ou largeur $W$), noyau $k$, padding $p$, stride $s$ (et dilatation $d=1$) :

$$
n_{\text{out}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1
$$

Cette même formule s'applique au **max-pooling** et à l'**average-pooling** (avec $p=0$ par défaut).

### Rôle de la convolution $1 \times 1$ ($k_H = k_W = 1$)
Une convolution $1 \times 1$ n'agrège aucun voisinage spatial : en chaque pixel $(i, j)$, elle applique le **même perceptron linéaire** $\mathbb{R}^{C_{\text{in}}} \to \mathbb{R}^{C_{\text{out}}}$ le long de l'axe des canaux :

$$
Y_{o,\, i,\, j} = b_o + \sum_{c=0}^{C_{\text{in}}-1} K_{o,\, c,\, 0,\, 0}\, X_{c,\, i,\, j}
$$

Ses trois rôles pratiques (Network-in-Network, GoogLeNet, ResNet) :
1. **Mélange inter-canaux** (combinaisons linéaires + non-linéarité entre cartes de caractéristiques) ;
2. **Réduction ou expansion de dimensionnalité** ($C_{\text{in}} \to C_{\text{out}}$ en goulot d'étranglement, réduisant fortement les FLOPs et paramètres des convolutions $3\times 3$ / $5\times 5$ suivantes) ;
3. **Ajout de non-linéarité** à résolution spatiale constante.

---

## 4. Calculs manuels détaillés

### Calcul 1 — Corrélation croisée 2D ($4 \times 4$, noyau $3 \times 3$, $p=0$, $s=1$)

Soient :

$$
X = \begin{pmatrix}
1 & 2 & 0 & 1 \\
0 & 1 & 3 & 2 \\
2 & 1 & 0 & 1 \\
1 & 0 & 2 & 3
\end{pmatrix}, \qquad
K = \begin{pmatrix}
1 & 0 & -1 \\
1 & 0 & -1 \\
1 & 0 & -1
\end{pmatrix} \quad (\text{filtre de bord vertical, } b=0)
$$

Taille de sortie : $n_{\text{out}} = \lfloor (4 + 2\cdot 0 - 3)/1 \rfloor + 1 = 2 \implies Y \in \mathbb{R}^{2 \times 2}$.

Calcul élément par élément :
- $Y_{0,0} = (1\cdot 1 + 2\cdot 0 + 0\cdot(-1)) + (0\cdot 1 + 1\cdot 0 + 3\cdot(-1)) + (2\cdot 1 + 1\cdot 0 + 0\cdot(-1)) = 1 - 3 + 2 = \mathbf{0}$
- $Y_{0,1} = (2\cdot 1 + 0\cdot 0 + 1\cdot(-1)) + (1\cdot 1 + 3\cdot 0 + 2\cdot(-1)) + (1\cdot 1 + 0\cdot 0 + 1\cdot(-1)) = 1 - 1 + 0 = \mathbf{0}$
- $Y_{1,0} = (0\cdot 1 + 1\cdot 0 + 3\cdot(-1)) + (2\cdot 1 + 1\cdot 0 + 0\cdot(-1)) + (1\cdot 1 + 0\cdot 0 + 2\cdot(-1)) = -3 + 2 - 1 = \mathbf{-2}$
- $Y_{1,1} = (1\cdot 1 + 3\cdot 0 + 2\cdot(-1)) + (1\cdot 1 + 0\cdot 0 + 1\cdot(-1)) + (0\cdot 1 + 2\cdot 0 + 3\cdot(-1)) = -1 + 0 - 3 = \mathbf{-4}$

$$
Y = \begin{pmatrix} 0 & 0 \\ -2 & -4 \end{pmatrix}
$$

### Calcul 2 — Max-Pooling et Average-Pooling ($2 \times 2$, $s=2$, $p=0$) sur $X$

Taille de sortie : $n_{\text{out}} = \lfloor (4 + 0 - 2)/2 \rfloor + 1 = 2$. Les 4 fenêtres disjointes sont :
- Haut-gauche $\begin{pmatrix}1 & 2 \\ 0 & 1\end{pmatrix}$ : $\max = \mathbf{2}$, $\text{moy} = 4/4 = \mathbf{1{,}00}$
- Haut-droit $\begin{pmatrix}0 & 1 \\ 3 & 2\end{pmatrix}$ : $\max = \mathbf{3}$, $\text{moy} = 6/4 = \mathbf{1{,}50}$
- Bas-gauche $\begin{pmatrix}2 & 1 \\ 1 & 0\end{pmatrix}$ : $\max = \mathbf{2}$, $\text{moy} = 4/4 = \mathbf{1{,}00}$
- Bas-droit $\begin{pmatrix}0 & 1 \\ 2 & 3\end{pmatrix}$ : $\max = \mathbf{3}$, $\text{moy} = 6/4 = \mathbf{1{,}50}$

$$
\text{MaxPool}(X) = \begin{pmatrix} 2 & 3 \\ 2 & 3 \end{pmatrix}, \qquad
\text{AvgPool}(X) = \begin{pmatrix} 1{,}00 & 1{,}50 \\ 1{,}00 & 1{,}50 \end{pmatrix}
$$

### Calcul 3 — Suivi dimensionnel sur une entrée LeNet ($1 \times 28 \times 28$, puis adapté à EuroSAT $3 \times 64 \times 64$ en II.3)

| Couche | Paramètres $(k, p, s)$ | Formule $\lfloor(n+2p-k)/s\rfloor+1$ | Tenseur de sortie $(C, H, W)$ | Nb paramètres |
|---|---|---|---|---|
| Entrée | — | — | $(1, 28, 28)$ | 0 |
| `Conv1` | $C_{\text{out}}=6,\; k=5,\; p=2,\; s=1$ | $\lfloor(28+4-5)/1\rfloor+1 = 28$ | $(6, 28, 28)$ | $6\times(1\times 25 + 1) = 156$ |
| `Pool1` | $k=2,\; p=0,\; s=2$ | $\lfloor(28-2)/2\rfloor+1 = 14$ | $(6, 14, 14)$ | 0 |
| `Conv2` | $C_{\text{out}}=16,\; k=5,\; p=0,\; s=1$ | $\lfloor(14+0-5)/1\rfloor+1 = 10$ | $(16, 10, 10)$ | $16\times(6\times 25 + 1) = 2\,416$ |
| `Pool2` | $k=2,\; p=0,\; s=2$ | $\lfloor(10-2)/2\rfloor+1 = 5$ | $(16, 5, 5)$ | 0 |
| `Flatten` | — | $16 \times 5 \times 5$ | $(400,)$ | 0 |

*(Cas supplémentaire avec stride 2 et padding 1 sur $28 \times 28$ avec $k=3$ : $\lfloor(28 + 2 - 3)/2\rfloor + 1 = \lfloor 13{,}5 \rfloor + 1 = 14$.)*
