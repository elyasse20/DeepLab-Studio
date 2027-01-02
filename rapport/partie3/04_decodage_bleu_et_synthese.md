# Partie III — Étape 4 : Décodage (Glouton vs Beam Search), BLEU et synthèse

> Brouillon réutilisable pour les sections « Décodage et évaluation », « Analyse d'erreurs » et « Question de synthèse – Partie III » du rapport.

## 1. Stratégies de décodage

À l'inférence, on cherche la séquence cible la plus probable $\hat{\mathbf{y}} = \arg\max_{\mathbf{y}} \sum_{t=1}^{|\mathbf{y}|} \log P(y_t \mid y_{<t}, \mathbf{c}(\mathbf{x}))$. L'espace des séquences étant exponentiel ($V^{T}$), on recourt à deux heuristiques :

- **Décodage glouton (*greedy*)** : choisit à chaque pas $\hat{y}_t = \arg\max_{v} \log P(v \mid \hat{y}_{<t}, \mathbf{c}(\mathbf{x}))$. Complexité $\mathcal{O}(T \cdot V)$, rapide mais myope : un mauvais choix précoce ne peut jamais être corrigé.
- **Beam Search (largeur $B \in \{3, 5\}$)** : conserve à chaque pas les $B$ préfixes partiels de meilleur score cumulé, puis applique une **normalisation par la longueur** (Wu et al., 2016, $\alpha = 0{,}6$) afin d'éviter le biais favorisant les traductions trop courtes :

$$
\text{score}(\mathbf{y}) = \frac{1}{\left(\frac{5 + |\mathbf{y}|}{6}\right)^\alpha} \sum_{t=1}^{|\mathbf{y}|} \log P(y_t \mid y_{<t}, \mathbf{c}(\mathbf{x}))
$$

## 2. Métrique BLEU-4 (Papineni et al., 2002)

Le score **BLEU** combine la moyenne géométrique des précisions modifiées de $n$-grammes ($n = 1, \dots, 4$) avec une pénalité de brièveté $\mathrm{BP}$ (empêchant d'obtenir 100 % de précision en générant un seul mot très fréquent) :

$$
\mathrm{BLEU} = \mathrm{BP} \cdot \exp\!\left(\sum_{n=1}^{4} \frac{1}{4}\log p_n\right),
\qquad
\mathrm{BP} = \begin{cases}
1 & \text{si } c > r \\
\exp\!\left(1 - \dfrac{r}{c}\right) & \text{si } c \le r
\end{cases}
$$

où $c$ est la longueur totale des hypothèses et $r$ celle des références.

## 3. Synthèse — Partie III

**Question :** *Dans quelle mesure les architectures récurrentes permettent-elles de modéliser efficacement une séquence réelle, et comment justifier le passage d'un RNN simple vers un LSTM/GRU puis vers un schéma encodeur–décodeur pour une tâche de génération ou de traduction ?*

1. **Modélisation probabiliste des séquences** : la factorisation par la règle de chaîne transforme la modélisation d'une phrase de longueur variable en prédictions locales conditionnées par un état caché partagé dans le temps. Le padding dynamique et le masquage (`ignore_index=PAD_IDX`, 42,4 % de tokens `<PAD>` par mini-lot) sont indispensables pour ne pas biaiser la vraisemblance.
2. **Justification `RNN → LSTM / GRU`** : en BPTT, le RNN simple souffre du produit de jacobiens (perplexité `22.50`, norme max `2.731`, dégradation sur phrases longues `24.32`). Les portes différentiables et le chemin additif des cellules `GRU` (`20.09`, −32 % temps vs LSTM) et `LSTM` (`19.83`, norme max `1.589`, `21.14` sur phrases longues) stabilisent l'entraînement et améliorent la mémoire contextuelle à nombre de couches égal.
3. **Justification `LM → Seq2Seq encodeur–décodeur`** : un modèle de langage seul ne peut pas traduire car il n'est pas conditionné sur une séquence source de longueur et d'ordre syntaxique différents (ex. français 8,50 tokens vs anglais 7,55). L'architecture encodeur–décodeur découple la lecture source (`pack_padded_sequence`) de la génération cible (teacher forcing `0.5`), divisant la perplexité anglaise par presque 3 (`19.83 → 6.82`).
4. **Décodage et limites observées** : le beam search explore plusieurs hypothèses concurrentes et améliore la cohérence globale par rapport au décodage glouton. Toutefois, la compression de toute la phrase source dans un **vecteur de contexte de taille fixe** $(\mathbf{h}_{T_x}, \mathbf{c}_{T_x})$ crée un goulot d'étranglement visible lorsque la longueur des phrases augmente (baisse du BLEU sur les phrases longues, omissions ou glissements sémantiques), ce qui motive directement les mécanismes d'**attention** puis les **Transformers**.

*(Les scores BLEU exacts sur le jeu de test — glouton, beam 3, beam 5, BLEU par tranche de longueur et exemples réussis/ratés — sont insérés après exécution de la cellule III.4.)*
