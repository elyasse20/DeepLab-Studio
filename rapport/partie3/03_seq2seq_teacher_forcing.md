# Partie III — Étape 3 : Architecture Seq2Seq encodeur–décodeur et Teacher Forcing

> Brouillon réutilisable pour les sections « Implémentation Seq2Seq » et « Méthodologie » de la Partie III.

## 1. Du modèle de langage au modèle conditionnel Seq2Seq

Alors qu'un modèle de langage estime $P(\mathbf{y}) = \prod_{t=1}^{T_y} P(y_t \mid y_{<t})$, la traduction automatique modélise une distribution **conditionnelle** sachant la phrase source $\mathbf{x} = (x_1, \dots, x_{T_x})$ :

$$
P(\mathbf{y} \mid \mathbf{x}) = \prod_{t=1}^{T_y} P\!\left(y_t \mid y_1, \dots, y_{t-1},\; \mathbf{c}(\mathbf{x})\right)
$$

où l'architecture **encodeur–décodeur** (Sutskever et al., 2014 ; Cho et al., 2014) décompose ce calcul en deux modules récurrents (ici deux `LSTM` 2 couches, retenu suite à sa meilleure perplexité en III.2) :
1. **Encodeur** : lit la séquence source française $\mathbf{x}$ et la compresse dans son état caché final $\mathbf{c}(\mathbf{x}) = (\mathbf{h}_{T_x}, \mathbf{c}_{T_x}) \in \mathbb{R}^{L \times H}$. L'utilisation de **`pack_padded_sequence`** garantit que l'état final est extrait exactement au dernier vrai token (`<EOS>`) sans jamais intégrer les `<PAD>` finaux.
2. **Décodeur** : initialisé avec $(\mathbf{h}_{T_x}, \mathbf{c}_{T_x})$, il génère la séquence anglaise pas à pas à partir de `<BOS>` jusqu'à `<EOS>`.

*Limite structurelle (goulot d'étranglement)* : toute la phrase source, quelle que soit sa longueur, doit transiter par un vecteur de dimension fixe $(\mathbf{h}_{T_x}, \mathbf{c}_{T_x})$. C'est précisément cette limitation qui motive les mécanismes d'attention (Bahdanau, Luong) puis les Transformers.

## 2. Teacher Forcing, Exposure Bias et Perte Masquée

- **Teacher forcing (`ratio = 0.5`)** : à chaque pas $t$ d'entraînement, le décodeur reçoit avec probabilité $0{,}5$ le vrai token précédent $y_t^*$ (ce qui stabilise et accélère grandement la convergence) et avec probabilité $0{,}5$ sa propre prédiction $\hat{y}_t = \arg\max_v z_{t, v}$ (ce qui réduit l'**exposure bias**, c'est-à-dire le décalage entre l'entraînement guidé et l'inférence autonome où une erreur précoce se propage).
- **Perte masquée** : `nn.CrossEntropyLoss(ignore_index=PAD_IDX)` annule la contribution des tokens `<PAD>` dans la perte et le gradient.
