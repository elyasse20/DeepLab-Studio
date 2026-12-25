# Partie I — Étape 5 : Évaluation finale, déséquilibre des classes et synthèse

> Brouillon réutilisable pour les sections « Résultats », « Analyse critique » et « Question de synthèse – Partie I » du rapport.

## 1. Métriques en contexte de classes déséquilibrées

Sur Adult Income, la classe positive (`>50K`) représente $\pi = 23{,}94\,\%$ des observations. Un classifieur trivial prédisant toujours la classe majoritaire obtient :
- $\text{Accuracy} = 1 - \pi = 76{,}06\,\%$ ;
- $\text{Recall} = 0$, $\text{F1} = 0$.

On rapporte donc systématiquement, à partir de la matrice de confusion $(TN, FP, FN, TP)$ :

$$
\text{Precision} = \frac{TP}{TP + FP}, \qquad
\text{Recall} = \frac{TP}{TP + FN}, \qquad
F_1 = \frac{2\,\text{Precision}\cdot\text{Recall}}{\text{Precision} + \text{Recall}}
$$

complétés par l'aire sous la courbe **Precision–Recall (PR-AUC)**, plus discriminante que la ROC-AUC lorsque les négatifs dominent (car $TN$ n'intervient pas dans Precision/Recall).

### Calibration du seuil de décision
Le seuil par défaut $\tau = 0{,}50$ minimise l'erreur 0-1 (accuracy) sous probabilités calibrées, mais **ne maximise pas le F1-score** lorsque $\pi < 0{,}5$ : la frontière optimale pour F1 se situe typiquement en dessous de $0{,}5$ (on accepte davantage de faux positifs pour réduire les faux négatifs). Ce seuil $\tau^*$ est choisi **exclusivement sur la validation**, puis appliqué tel quel au jeu de test.

---

## 2. Synthèse — Partie I

**Question :** *Dans quelle mesure un MLP bien paramétré constitue-t-il une solution pertinente pour la classification tabulaire sur un dataset réel, et quelles sont ses principales limites au regard de la structure statistique des données étudiées ?*

### Pertinence du MLP sur données tabulaires
- **Capacité non linéaire universelle** : en combinant transformations affines et ReLU, le MLP capture des interactions d'ordre supérieur entre variables socio-démographiques (ex. `age` $\times$ `education-num` $\times$ `capital-gain` $\times$ `marital-status`), dépassant nettement la borne triviale (76,06 % d'accuracy / 0,00 F1).
- **Ingénierie reproductible** : un prétraitement sans fuite (`log1p` + standardisation sur le train seul, one-hot + modalité `Inconnu`), une initialisation préservant la variance (`xavier_uniform`) et une régularisation combinée (`Dropout` + `weight_decay` + `early stopping`) suffisent à obtenir une convergence rapide et stable.

### Limites structurelles face aux données tabulaires hétérogènes
1. **Absence de biais inductif spécifique** : un MLP traite les 91 coordonnées comme un vecteur euclidien homogène ; il est **invariant par permutation des colonnes** mais sensible à l'échelle, à l'asymétrie extrême (`capital-gain` : 91,7 % de zéros, skewness 11,89) et à la haute cardinalité du one-hot (`native-country` : 42 colonnes creuses).
2. **Frontières lisses vs règles par seuils** : sur données tabulaires, les relations utiles sont souvent des coupures orthogonales aux axes (ex. `capital-gain > 7000` ou `education-num >= 13`) et des interactions locales peu régulières. Les modèles à arbres boostés (XGBoost, LightGBM, CatBoost) exploitent naturellement ces coupures sans normalisation ni explosion dimensionnelle du one-hot, et restent souvent compétitifs voire supérieurs sur des jeux tabulaires de taille moyenne (~50k lignes).
3. **Sensibilité au déséquilibre et à l'interprétabilité** : la BCE standard optimise l'accuracy globale au détriment du rappel de la classe minoritaire (`>50K`), nécessitant une calibration du seuil ou une pondération (`pos_weight`). De plus, contrairement à un modèle linéaire ou à un arbre, les poids distribués dans $W^{(1)}, W^{(2)}$ n'offrent pas d'interprétabilité directe par variable sans méthodes post-hoc (SHAP, permutations).
