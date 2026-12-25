# Partie I — Étape 3 : Entraînement, Early Stopping et Sérialisation PyTorch

> Brouillon réutilisable pour les sections « Méthodologie » et « Implémentation » du rapport.

## 1. Optimisation : Adam et régularisation

Pour optimiser $\mathcal{L}(\theta)$ par mini-lots, on utilise **Adam** (Adaptive Moment Estimation), qui maintient une moyenne exponentielle du gradient (moment d'ordre 1) et de son carré (moment d'ordre 2), corrigées du biais d'initialisation :

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad
\hat{v}_t = \frac{v_t}{1-\beta_2^t}, \qquad
\theta_{t} = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}
$$

avec $\eta = 10^{-3}$, $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$ et une pénalisation $L_2$ (`weight_decay` $= 10^{-4}$).

Le réseau combine trois mécanismes de régularisation complémentaires :
- **Dropout ($p = 0{,}2$)** : en mode `train()`, chaque activation cachée est annulée avec probabilité $p$ et les restantes sont multipliées par $\frac{1}{1-p}$ (*inverted dropout*) afin de conserver l'espérance des activations. En mode `eval()`, le Dropout devient l'identité.
- **Weight decay ($L_2$)** : limite la norme des poids et lisse la frontière de décision.
- **Early stopping** : arrête l'entraînement dès que la perte de validation `val_loss` ne diminue plus d'au moins $\delta_{\min} = 10^{-4}$ pendant `patience = 7` époques consécutives, puis restaure les poids de la meilleure époque. L'arrêt anticipé agit comme une régularisation implicite en stoppant la descente avant que le modèle ne mémorise le bruit du train.

## 2. Sauvegarde et rechargement (`state_dict`)

En PyTorch, la pratique recommandée consiste à sauvegarder **`model.state_dict()`** (plus les métadonnées d'architecture nécessaires à la ré-instanciation) plutôt que l'objet modèle entier (`torch.save(model, ...)`). Les raisons sont triples :
1. **Portabilité** : `torch.save(model)` sérialise le module via `pickle` en liant le fichier au chemin exact des classes Python ; un simple renommage de dossier casse le rechargement.
2. **Indépendance du matériel** : sauvegarder les tenseurs sur CPU et recharger avec `map_location=device` permet d'entraîner sur GPU (Colab) et d'inférer sur CPU (ou inversement).
3. **Sécurité** : `torch.load(..., weights_only=True)` interdit l'exécution de code arbitraire lors de la désérialisation.

La vérification d'intégrité consiste à instancier un **nouveau** `TabularMLP`, recharger le checkpoint, passer les deux modèles en `eval()` (pour désactiver le Dropout) et vérifier sur l'ensemble de validation (sans toucher au test) que `torch.equal(logits_avant, logits_apres)` et $\max |z_{\text{avant}} - z_{\text{après}}| = 0$.
