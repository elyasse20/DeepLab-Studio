"""Métriques et visualisations pour l'évaluation en classification (Parties I et II)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Calcule les métriques de classification binaire pour un seuil donné."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "seuil": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def find_best_f1_threshold(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Trouve le seuil maximisant le F1-score EXCLUSIVEMENT sur la validation."""
    if grid is None:
        grid = np.linspace(0.10, 0.90, 81)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        score = f1_score(y_val, (prob_val >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return round(best_t, 3), round(best_f1, 4)


def plot_binary_evaluation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold_default: float = 0.5,
    threshold_cal: float | None = None,
    save_path: str | Path | None = None,
) -> None:
    """Trace la matrice de confusion (seuil 0.5) et la courbe Precision-Recall."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # 1. Matrice de confusion au seuil 0.5
    y_pred = (y_prob >= threshold_default).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    im = axes[0].imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = ["<=50K (0)", ">50K (1)"]
    axes[0].set_xticks([0, 1], labels)
    axes[0].set_yticks([0, 1], labels)
    axes[0].set_xlabel("Classe prédite")
    axes[0].set_ylabel("Classe réelle")
    axes[0].set_title(f"Matrice de confusion — Test (seuil={threshold_default:.2f})")

    for i in range(2):
        for j in range(2):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            axes[0].text(
                j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.1%})",
                ha="center", va="center", color=color, fontsize=10,
            )
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # 2. Courbe Precision-Recall (plus informative que ROC en classes déséquilibrées)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    baseline = float(y_true.mean())

    axes[1].plot(rec, prec, label=f"MLP (PR-AUC = {pr_auc:.4f})")
    axes[1].axhline(baseline, color="gray", linestyle="--", label=f"Aléatoire ({baseline:.3f})")

    # Repère des deux seuils sur la courbe PR
    p0 = precision_score(y_true, (y_prob >= threshold_default).astype(int), zero_division=0)
    r0 = recall_score(y_true, (y_prob >= threshold_default).astype(int), zero_division=0)
    axes[1].scatter([r0], [p0], color="tab:orange", s=60, zorder=5,
                    label=f"Seuil {threshold_default:.2f} (P={p0:.2f}, R={r0:.2f})")

    if threshold_cal is not None:
        p1 = precision_score(y_true, (y_prob >= threshold_cal).astype(int), zero_division=0)
        r1 = recall_score(y_true, (y_prob >= threshold_cal).astype(int), zero_division=0)
        axes[1].scatter([r1], [p1], color="tab:red", marker="^", s=70, zorder=5,
                        label=f"Seuil val* {threshold_cal:.2f} (P={p1:.2f}, R={r1:.2f})")

    axes[1].set_xlabel("Recall (Rappel)")
    axes[1].set_ylabel("Precision (Précision)")
    axes[1].set_title("Courbe Precision–Recall — Test")
    axes[1].legend(loc="lower left", fontsize=8.5)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()


# --------------------------------------------------------------------------
# Évaluation multiclasse et visualisation des cartes de caractéristiques (Partie II)
# --------------------------------------------------------------------------
def multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calcule accuracy, precision/recall/F1 macro et F1 weighted."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }


def top_confusions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    top_k: int = 8,
) -> pd.DataFrame:
    """Retourne les paires (vraie classe, classe prédite) les plus fréquemment confondues."""
    cm = confusion_matrix(y_true, y_pred)
    rows = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                rows.append({
                    "vraie_classe": class_names[i],
                    "classe_predite": class_names[j],
                    "nb_erreurs": int(cm[i, j]),
                    "pct_vraie_classe": round(100.0 * cm[i, j] / cm[i].sum(), 2),
                })
    df = pd.DataFrame(rows).sort_values("nb_erreurs", ascending=False).head(top_k)
    return df.reset_index(drop=True)


def plot_multiclass_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    title: str = "Matrice de confusion — Test EuroSAT",
    save_path: str | Path | None = None,
) -> None:
    """Affiche une matrice de confusion 10x10 normalisée par ligne avec effectifs bruts."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n_c = len(class_names)

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(n_c), class_names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(n_c), class_names, fontsize=8.5)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title)

    for i in range(n_c):
        for j in range(n_c):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.0%})",
                ha="center", va="center", color=color, fontsize=7.5,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()


def plot_feature_maps(
    model,
    img_tensor: torch.Tensor,
    img_rgb_np: np.ndarray,
    class_name: str,
    device: torch.device,
    n_maps: int = 8,
    save_path: str | Path | None = None,
) -> None:
    """Visualise l'image RGB d'origine et n_maps cartes de caractéristiques par bloc."""
    x = img_tensor.unsqueeze(0).to(device)
    fmaps = model.extract_feature_maps(x)
    layer_names = ["block1", "block2", "block3", "conv1x1"]

    fig, axes = plt.subplots(len(layer_names), n_maps + 1, figsize=(13.5, 6.2))
    for r, lname in enumerate(layer_names):
        fm = fmaps[lname][0].detach().cpu().numpy()   # (C, H, W)
        # Colonne 0 : image RGB d'entrée (répétée sur la ligne 0, étiquette de couche ailleurs)
        axes[r, 0].imshow(img_rgb_np)
        axes[r, 0].set_title(
            f"Entrée\n({class_name})" if r == 0 else f"{lname}\n{fm.shape}",
            fontsize=8,
        )
        axes[r, 0].axis("off")

        # Sélectionne les n_maps canaux les plus actifs (énergie L2 moyenne la plus élevée)
        energies = (fm ** 2).mean(axis=(1, 2))
        top_ch = np.argsort(energies)[::-1][:n_maps]

        for k, ch in enumerate(top_ch):
            ax = axes[r, k + 1]
            ax.imshow(fm[ch], cmap="viridis")
            ax.set_title(f"ch {ch}", fontsize=7.5)
            ax.axis("off")

    fig.suptitle(
        f"Hiérarchie des cartes de caractéristiques — {class_name} (canaux les plus actifs par bloc)",
        fontsize=11,
    )
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()

