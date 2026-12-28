# DeepLab-Studio — Projet de fin de module Deep Learning (EMSI 2026–2027)

**Conception, implémentation, comparaison et analyse critique de modèles de deep learning pour données tabulaires, images et séquences.**

| Partie | Données | Modèles | Barème |
|---|---|---|---|
| I | Adult Income (UCI/OpenML) | MLP (`nn.Sequential` et classe personnalisée) | 30 pts |
| II | EuroSAT (Sentinel-2, RGB 64×64) | Couches manuelles, LeNet, variante améliorée, MLP image | 35 pts |
| III | Tatoeba fra-eng | RNN, LSTM, GRU, Seq2Seq (glouton, beam search) | 35 pts |

## Structure

```
projet_deep_learning.ipynb   # notebook principal exécutable
src/
  utils.py                   # graines, choix du device
  data/                      # chargement et prétraitement des datasets
  models/                    # architectures
  train/                     # boucles d'entraînement, early stopping, checkpoints
  evaluate/                  # métriques et figures
results/figures, results/tables
checkpoints/                 # meilleurs modèles (.pt, non versionnés)
rapport/                     # brouillons du rapport, par partie
data/                        # téléchargé automatiquement (non versionné)
```

## Installation

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook projet_deep_learning.ipynb
```

Le notebook s'exécute depuis la racine du dépôt. Les données sont téléchargées automatiquement au premier lancement (connexion Internet requise).

## Reproductibilité

- Graine fixe (`SEED = 42`) pour `random`, `numpy` et `torch` ; cuDNN déterministe.
- Split stratifié 70/15/15 ; tout prétraitement est appris sur le train seul.
- Hyperparamètres choisis sur la validation ; le test n'est utilisé qu'une fois, pour l'évaluation finale.
- Le code tourne sur CPU ou GPU (détection automatique).
