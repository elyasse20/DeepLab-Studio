# Partie III — Étape 3 : Architecture Seq2Seq encodeur–décodeur et Teacher Forcing

> Brouillon finalisé pour les sections « Implémentation Seq2Seq » et « Résultats d'entraînement » de la Partie III.

## 1. Du modèle de langage au modèle conditionnel Seq2Seq

Alors qu'un modèle de langage estime $P(\mathbf{y}) = \prod_{t=1}^{T_y} P(y_t \mid y_{<t})$, la traduction automatique modélise une distribution **conditionnelle** sachant la phrase source $\mathbf{x} = (x_1, \dots, x_{T_x})$ :

$$
P(\mathbf{y} \mid \mathbf{x}) = \prod_{t=1}^{T_y} P\!\left(y_t \mid y_1, \dots, y_{t-1},\; \mathbf{c}(\mathbf{x})\right)
$$

L'architecture **encodeur–décodeur** (`Seq2Seq`, **5 290 105 paramètres**) utilise deux `LSTM` 2 couches (`embed_dim=256`, `hidden_size=256`, `Dropout=0.2`) :
1. **Encodeur** : lit la phrase source française et produit le vecteur de contexte $\mathbf{c}(\mathbf{x}) = (\mathbf{h}_{T_x}, \mathbf{c}_{T_x})$. L'utilisation de `pack_padded_sequence` garantit que cet état est extrait exactement au dernier vrai token (`<EOS>`), sans dilution par `<PAD>`.
2. **Décodeur** : initialisé par $(\mathbf{h}_{T_x}, \mathbf{c}_{T_x})$, il génère la traduction anglaise pas à pas à partir de `<BOS>`.

## 2. Teacher Forcing, Exposure Bias et résultats d'entraînement (GPU T4)

Entraînement avec `teacher_forcing_ratio = 0.5`, perte masquée `CrossEntropyLoss(ignore_index=PAD_IDX)`, `Adam(lr=1e-3)` et `grad_clip=1.0` (25 époques, `201.61 s`) :

| Étape | Train loss (`TF=0.5`) | Train PPL | Val loss (`TF=1.0`) | Val PPL | Grad max |
|---|---:|---:|---:|---:|---:|
| Époque 1 (début) | 4.8914 | 133.13 | 4.1805 | 65.40 | 1.75 |
| Époque 14 (croisement) | 2.1532 | 8.61 | 2.1787 | 8.83 | 1.97 |
| **Époque 25 (meilleure)** | **1.3545** | **3.87** | **1.9200** | **6.82** | **2.46** |

### Interprétation
1. **Inversion `train_loss > val_loss` jusqu'à l'époque 14** : en entraînement, `teacher_forcing_ratio = 0.5` force le modèle à consommer ses propres prédictions (encore bruitées au début) sur la moitié des pas tout en subissant `Dropout(0.2)`, tandis que la validation évalue en mode `eval()` avec `TF = 1.0`. Le croisement à l'époque 14 marque le début d'une spécialisation progressive sur le train, mais `val_loss` continue de décroître régulièrement jusqu'à l'époque 25.
2. **Gain massif du conditionnement** : la perplexité anglaise passe de **19.83** (modèle de langage inconditionnel LSTM en III.2) à **6.82** (Seq2Seq conditionné sur le français), réduisant l'incertitude par token d'un facteur presque 3.
