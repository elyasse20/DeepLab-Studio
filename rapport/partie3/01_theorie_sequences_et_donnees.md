# Partie III — Étape 1 : Théorie des séquences et préparation de Tatoeba (`fra-eng`)

> Brouillon réutilisable pour les sections « Étude théorique » et « Préparation des données » de la Partie III du rapport.

## 1. Modèle de langage et règle de chaîne

Un **modèle de langage autorégressif** estime la probabilité jointe d'une séquence de tokens $\mathbf{x} = (x_1, x_2, \dots, x_T)$ en la factorisant par la **règle de chaîne des probabilités** :

$$
P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})
$$

L'entraînement maximise la log-vraisemblance, ce qui revient à minimiser l'entropie croisée moyenne par token (en ignorant les positions de padding via un masque $m_t \in \{0, 1\}$) :

$$
\mathcal{L}(\theta) = -\frac{1}{\sum_{t=1}^{T} m_t} \sum_{t=1}^{T} m_t \log P_\theta(x_t \mid x_{<t})
$$

### Perplexité (PPL)
La **perplexité** est l'exponentielle de l'entropie croisée moyenne :

$$
\mathrm{PPL} = \exp\!\left(\mathcal{L}(\theta)\right)
$$

Interprétation : elle mesure le **facteur de branchement effectif** du modèle à chaque pas de temps — une perplexité de 15 signifie que le modèle est aussi incertain que s'il choisissait uniformément parmi 15 mots équiprobables. Plus $\mathrm{PPL}$ est basse (proche de 1), meilleur est le modèle.

## 2. RNN simple, BPTT et instabilité du gradient

Un RNN maintient un état caché $\mathbf{h}_t \in \mathbb{R}^{H}$ mis à jour récursivement à partir du plongement $\mathbf{e}_t \in \mathbb{R}^{E}$ du token $x_t$ :

$$
\mathbf{h}_t = \tanh\!\left(W_{xh}\mathbf{e}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h\right), \qquad
\mathbf{z}_t = W_{hy}\mathbf{h}_t + \mathbf{b}_y
$$

Les mêmes matrices $(W_{xh}, W_{hh})$ sont **partagées à travers le temps** (analogue temporel du partage spatial des CNN).

### Rétropropagation à travers le temps (BPTT)
En déroulant le RNN sur $T$ pas, le gradient de la perte $\mathcal{L}_t$ par rapport à un état antérieur $\mathbf{h}_k$ ($k < t$) fait intervenir un **produit de jacobiens** :

$$
\frac{\partial \mathcal{L}_t}{\partial \mathbf{h}_k} =
\frac{\partial \mathcal{L}_t}{\partial \mathbf{h}_t}
\prod_{j=k+1}^{t} \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}}
= \frac{\partial \mathcal{L}_t}{\partial \mathbf{h}_t}
\prod_{j=k+1}^{t} \operatorname{diag}\!\left(1 - \mathbf{h}_j^2\right) W_{hh}
$$

- **Gradient évanescent** : si la plus grande valeur singulière $\sigma_{\max}(W_{hh}) < 1$ (aggravé par $0 \le 1 - h_j^2 \le 1$), la norme décroît exponentiellement avec $t - k$ : le RNN « oublie » les dépendances longues.
- **Gradient explosif** : si $\sigma_{\max}(W_{hh}) > 1$, la norme croît exponentiellement, déstabilisant la descente de gradient (`NaN` ou oscillations violentes). On le contient en pratique par **gradient clipping** par norme globale :

$$
\mathbf{g} \leftarrow \begin{cases}
\dfrac{\tau}{\|\mathbf{g}\|_2}\,\mathbf{g} & \text{si } \|\mathbf{g}\|_2 > \tau \\
\mathbf{g} & \text{sinon}
\end{cases}
$$

## 3. Cellules à portes : LSTM et GRU

Pour résoudre le gradient évanescent sans renoncer à la récurrence, **LSTM** et **GRU** remplacent la mise à jour purement multiplicative par un **chemin additif contrôlé par des portes différentiables** ($\sigma$ : sigmoïde, $\odot$ : produit d'Hadamard).

### LSTM (Hochreiter & Schmidhuber, 1997)
Introduit un état de cellule $\mathbf{c}_t$ (autoroute de gradient) et trois portes — **oubli** $\mathbf{f}_t$, **entrée** $\mathbf{i}_t$, **sortie** $\mathbf{o}_t$ :

$$
\begin{aligned}
\mathbf{f}_t &= \sigma(W_f [\mathbf{h}_{t-1}, \mathbf{e}_t] + \mathbf{b}_f) \\
\mathbf{i}_t &= \sigma(W_i [\mathbf{h}_{t-1}, \mathbf{e}_t] + \mathbf{b}_i) \\
\tilde{\mathbf{c}}_t &= \tanh(W_c [\mathbf{h}_{t-1}, \mathbf{e}_t] + \mathbf{b}_c) \\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \\
\mathbf{o}_t &= \sigma(W_o [\mathbf{h}_{t-1}, \mathbf{e}_t] + \mathbf{b}_o), \qquad
\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
\end{aligned}
$$

Lorsque $\mathbf{f}_t \approx \mathbf{1}$, $\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} \approx \mathbf{I}$ : le gradient traverse de nombreux pas sans s'évanouir.

### GRU (Cho et al., 2014)
Fusionne $\mathbf{c}_t$ et $\mathbf{h}_t$ et réduit le nombre de portes à deux — **mise à jour** $\mathbf{z}_t$ et **réinitialisation** $\mathbf{r}_t$ (environ 25 % de paramètres en moins qu'un LSTM à dimension $H$ égale) :

$$
\begin{aligned}
\mathbf{z}_t &= \sigma(W_z [\mathbf{h}_{t-1}, \mathbf{e}_t] + \mathbf{b}_z) \\
\mathbf{r}_t &= \sigma(W_r [\mathbf{h}_{t-1}, \mathbf{e}_t] + \mathbf{b}_r) \\
\tilde{\mathbf{h}}_t &= \tanh\!\left(W_h [\mathbf{r}_t \odot \mathbf{h}_{t-1}, \mathbf{e}_t] + \mathbf{b}_h\right) \\
\mathbf{h}_t &= (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t
\end{aligned}
$$

## 4. Préparation du corpus parallèle Tatoeba (`fra-eng`)

- **Source** : corpus parallèle anglais–français issu de Tatoeba (`eng-fra.txt`, archive officielle PyTorch).
- **Normalisation et filtrage** : minuscules, séparation propre de la ponctuation (`. ! ? , '`), suppression des doublons, filtrage sur les phrases de longueur $3 \le L \le 15$ tokens (adapté à un Seq2Seq récurrent sans attention et rapide sur Colab T4).
- **Split stratifié / aléatoire fixe** : **70 % train / 15 % validation / 15 % test** (`SEED = 42`).
- **Tokens spéciaux** : `<PAD>=0` (remplissage des mini-lots), `<BOS>=1` (début de séquence), `<EOS>=2` (fin de séquence), `<UNK>=3` (mot hors vocabulaire).
- **Vocabulaire anti-fuite** : construit **exclusivement sur le train** (`min_freq = 2`) ; tout mot rare ou inédit en validation/test est mappé vers `<UNK>`.
- **Padding dynamique et masquage** : chaque mini-lot est paddé à la longueur maximale *du lot* (pas de tout le corpus), accompagné d'un masque booléen (`target != PAD`) qui exclut strictement `<PAD>` du calcul de la perte et de la perplexité (`ignore_index=PAD_IDX`).
