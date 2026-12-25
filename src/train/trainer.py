"""Partie I - Boucle d'entraînement, early stopping et sauvegarde/rechargement."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader


@torch.no_grad()
def predict_binary(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inférence en mode eval() sans graphe autograd.

    Retourne (logits, probs, targets) sur CPU, chacun de forme (N,).
    """
    model.eval()
    logits_list, targets_list = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb).squeeze(-1)          # (B, 1) -> (B,)
        logits_list.append(logits.cpu())
        targets_list.append(yb.cpu())

    logits_all = torch.cat(logits_list)
    targets_all = torch.cat(targets_list)
    probs_all = torch.sigmoid(logits_all)
    return logits_all, probs_all, targets_all


@torch.no_grad()
def evaluate_binary_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Évalue perte moyenne, accuracy et F1 (seuil 0.5) sur un DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds_all, targets_all = [], []

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb).squeeze(-1)
        loss = criterion(logits, yb)

        bs = xb.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        preds_all.append((torch.sigmoid(logits) >= 0.5).long().cpu().numpy())
        targets_all.append(yb.long().cpu().numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)
    return {
        "loss": total_loss / total_samples,
        "acc": float((y_pred == y_true).mean()),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: dict | None = None,
) -> Path:
    """Sauvegarde state_dict (sur CPU pour portabilité) + métadonnées."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload = {"state_dict": state_cpu, "metadata": metadata or {}}
    torch.save(payload, path)
    return path


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    device: torch.device,
) -> dict:
    """Recharge un checkpoint sur le device cible et retourne ses métadonnées.

    Utilise weights_only=True (recommandé en PyTorch >= 2.4) pour éviter
    toute désérialisation arbitraire de code pickle.
    """
    payload = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    return payload.get("metadata", {})


def train_binary_mlp(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 50,
    patience: int = 7,
    min_delta: float = 1e-4,
    checkpoint_path: str | Path | None = None,
    model_config: dict | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Entraîne un MLP binaire avec Adam, BCEWithLogitsLoss et early stopping.

    - L'early stopping surveille exclusivement val_loss (jamais le test).
    - Les meilleurs poids sont restaurés dans `model` en fin d'entraînement
      et sauvegardés dans `checkpoint_path` si fourni.
    """
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    t_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_train = 0
        correct_train = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()               # 1. réinitialisation des gradients
            logits = model(xb).squeeze(-1)      # 2. propagation avant
            loss = criterion(logits, yb)        # 3. entropie croisée binaire (logits)
            loss.backward()                     # 4. rétropropagation
            optimizer.step()                    # 5. mise à jour des paramètres

            bs = xb.size(0)
            running_loss += loss.item() * bs
            n_train += bs
            correct_train += ((logits.detach() >= 0.0).float() == yb).sum().item()

        train_loss = running_loss / n_train
        train_acc = correct_train / n_train
        val_metrics = evaluate_binary_epoch(model, val_loader, criterion, device)
        dt = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "train_acc": train_acc,
            "val_acc": val_metrics["acc"],
            "val_f1": val_metrics["f1"],
            "time_s": dt,
        }
        history.append(row)

        improved = val_metrics["loss"] < best_val_loss - min_delta
        if improved:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
            if checkpoint_path is not None:
                save_checkpoint(
                    model,
                    checkpoint_path,
                    metadata={
                        "best_epoch": best_epoch,
                        "best_val_loss": round(best_val_loss, 6),
                        "best_val_acc": round(val_metrics["acc"], 6),
                        "best_val_f1": round(val_metrics["f1"], 6),
                        "model_config": model_config or {},
                    },
                )
        else:
            wait += 1

        if verbose and (epoch == 1 or improved or epoch % 5 == 0 or wait >= patience):
            mark = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{max_epochs} | "
                f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} acc={val_metrics['acc']:.4f} "
                f"f1={val_metrics['f1']:.4f} | {dt:.2f}s{mark}"
            )

        if wait >= patience:
            if verbose:
                print(
                    f"Early stopping à l'époque {epoch} "
                    f"(meilleure époque : {best_epoch}, val_loss={best_val_loss:.4f})."
                )
            break

    total_time = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    hist_df = pd.DataFrame(history)
    best_row = hist_df.loc[hist_df["epoch"] == best_epoch].iloc[0]
    summary = {
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(hist_df)),
        "best_val_loss": float(best_row["val_loss"]),
        "best_val_acc": float(best_row["val_acc"]),
        "best_val_f1": float(best_row["val_f1"]),
        "total_time_s": round(total_time, 2),
    }
    return hist_df, summary


# --------------------------------------------------------------------------
# Classification multiclasse (Partie II : Fashion-MNIST)
# --------------------------------------------------------------------------
@torch.no_grad()
def predict_multiclass(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inférence multiclasse en mode eval() : retourne (logits, preds, targets) sur CPU."""
    model.eval()
    logits_list, targets_list = [], []
    for xb, yb in loader:
        logits_list.append(model(xb.to(device)).cpu())
        targets_list.append(yb.cpu())
    logits_all = torch.cat(logits_list)
    targets_all = torch.cat(targets_list)
    preds_all = logits_all.argmax(dim=-1)
    return logits_all, preds_all, targets_all


@torch.no_grad()
def evaluate_multiclass_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Évalue perte moyenne, accuracy et F1-macro sur un DataLoader multiclasse."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds_all, targets_all = [], []

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)

        bs = xb.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        preds_all.append(logits.argmax(dim=-1).cpu().numpy())
        targets_all.append(yb.cpu().numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)
    return {
        "loss": total_loss / total_samples,
        "acc": float((y_pred == y_true).mean()),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def train_multiclass(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 15,
    patience: int = 4,
    min_delta: float = 1e-4,
    checkpoint_path: str | Path | None = None,
    model_config: dict | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Entraîne un classifieur multiclasse avec CrossEntropyLoss, Adam et early stopping."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    t_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_train = 0
        correct_train = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            bs = xb.size(0)
            running_loss += loss.item() * bs
            n_train += bs
            correct_train += (logits.detach().argmax(dim=-1) == yb).sum().item()

        train_loss = running_loss / n_train
        train_acc = correct_train / n_train
        val_m = evaluate_multiclass_epoch(model, val_loader, criterion, device)
        dt = time.perf_counter() - t0

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_m["loss"],
            "train_acc": train_acc,
            "val_acc": val_m["acc"],
            "val_f1_macro": val_m["f1_macro"],
            "time_s": dt,
        })

        improved = val_m["loss"] < best_val_loss - min_delta
        if improved:
            best_val_loss = val_m["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
            if checkpoint_path is not None:
                save_checkpoint(
                    model,
                    checkpoint_path,
                    metadata={
                        "best_epoch": best_epoch,
                        "best_val_loss": round(best_val_loss, 6),
                        "best_val_acc": round(val_m["acc"], 6),
                        "best_val_f1_macro": round(val_m["f1_macro"], 6),
                        "model_config": model_config or {},
                    },
                )
        else:
            wait += 1

        if verbose and (epoch == 1 or improved or epoch % 5 == 0 or wait >= patience):
            mark = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{max_epochs} | "
                f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"val_loss={val_m['loss']:.4f} acc={val_m['acc']:.4f} "
                f"f1={val_m['f1_macro']:.4f} | {dt:.2f}s{mark}"
            )

        if wait >= patience:
            if verbose:
                print(
                    f"Early stopping à l'époque {epoch} "
                    f"(meilleure époque : {best_epoch}, val_loss={best_val_loss:.4f})."
                )
            break

    total_time = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    hist_df = pd.DataFrame(history)
    best_row = hist_df.loc[hist_df["epoch"] == best_epoch].iloc[0]
    summary = {
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(hist_df)),
        "best_val_loss": float(best_row["val_loss"]),
        "best_val_acc": float(best_row["val_acc"]),
        "best_val_f1_macro": float(best_row["val_f1_macro"]),
        "total_time_s": round(total_time, 2),
    }
    return hist_df, summary

