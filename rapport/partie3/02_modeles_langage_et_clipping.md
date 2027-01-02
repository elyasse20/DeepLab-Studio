# Partie III — Étape 2 : Modèles de langage (RNN vs LSTM vs GRU) et Gradient Clipping

> Brouillon réutilisable pour les sections « Implémentation » et « Étude expérimentale » de la Partie III.

## 1. Protocole comparatif à conditions égales

Les trois modèles de langage (`RecurrentLM`) partagent **strictement la même architecture périphérique** (`Embedding(3705, 128, padding_idx=0)` + 2 couches récurrentes `hidden_size=256` + `Dropout(0.2)` + `Linear(256, 3705)`), le même optimiseur (`Adam`, `lr=2e-3`), le même clipping (`grad_clip=1.0`), la même graine (`SEED=42`) et la même perte masquée (`CrossEntropyLoss(ignore_index=PAD_IDX)`). **Seule la cellule récurrente varie** :

- **RNN simple** : 1 transformation `tanh` par pas de temps ; moins de paramètres récurrents, mais vulnérable au gradient évanescent sur les phrases longues.
- **GRU** : 2 portes ($z_t, r_t$) + état candidat $\tilde{h}_t$ ($\approx 3\times$ les paramètres récurrents du RNN).
- **LSTM** : 3 portes ($f_t, i_t, o_t$) + état de cellule $\mathbf{c}_t$ ($\approx 4\times$ les paramètres récurrents du RNN).

Pour évaluer la **mémoire contextuelle selon la longueur**, la perplexité de validation est décomposée en trois tranches : phrases courtes ($\le 6$ tokens), moyennes ($7\text{–}10$) et longues ($\ge 11$).

## 2. Effet expérimental du Gradient Clipping

Sur le RNN simple à taux d'apprentissage élevé (`lr=5e-3`), on compare deux exécutions strictement identiques : **sans clipping** (`grad_clip=None`) vs **avec clipping par norme globale** (`grad_clip=1.0`). En enregistrant $\|\mathbf{g}\|_2$ à chaque mini-lot, on observe directement les pics de norme issus du produit de jacobiens de la BPTT et l'effet stabilisateur du clipping sur la perplexité de validation.

*(L'analyse chiffrée sera complétée à partir des résultats réels de l'exécution sur Colab GPU T4.)*
