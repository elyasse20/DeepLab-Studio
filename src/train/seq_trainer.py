"""Partie III - Entraînement des modèles de langage (avec suivi de norme du gradient)
et évaluation de la perplexité globale et par tranche de longueur.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.tatoeba import PAD_IDX
from src.train.trainer import save_checkpoint


def _global_grad_norm(parameters) -> float:
    """Calcule la norme L2 globale des gradients courants sans les modifier."""
    total_sq = 0.0
    for p in parameters:
        if p.grad is not None:
            param_norm = p.grad.detach().data.norm(2).item()
            total_sq += param_norm ** 2
    return math.sqrt(total_sq)


@torch.no_grad()
def evaluate_lm(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Calcule la perte CE masquée (par token non-PAD) et la perplexité exp(loss)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, reduction="sum")
    total_loss = 0.0
    total_tokens = 0

    for xb, yb, mask in loader:
        xb, yb, mask = xb.to(device), yb.to(device), mask.to(device)
        logits = model(xb)                                  # (B, T, V)
        loss = criterion(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        total_loss += loss.item()
        total_tokens += int(mask.sum().item())

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 50.0))                     # évite overflow en cas de divergence
    return {"loss": avg_loss, "ppl": ppl}


@torch.no_grad()
def evaluate_lm_by_length(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    buckets: tuple[tuple[str, int, int], ...] = (
        ("courtes (<=6)", 1, 6),
        ("moyennes (7-10)", 7, 10),
        ("longues (>=11)", 11, 100),
    ),
) -> dict[str, float]:
    """Évalue la perplexité par tranche de longueur de phrase (mesure la mémoire contextuelle)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, reduction="none")
    bucket_loss = {name: 0.0 for name, _, _ in buckets}
    bucket_toks = {name: 0 for name, _, _ in buckets}

    for xb, yb, mask in loader:
        xb, yb, mask = xb.to(device), yb.to(device), mask.to(device)
        logits = model(xb)                                  # (B, T, V)
        per_tok = criterion(logits.reshape(-1, logits.size(-1)), yb.reshape(-1)).view_as(yb)
        sent_lens = mask.sum(dim=1)                         # (B,) nombre de vrais tokens (incl. EOS)
        sent_losses = (per_tok * mask.float()).sum(dim=1)   # (B,)

        for name, lo, hi in buckets:
            sel = (sent_lens >= lo) & (sent_lens <= hi)
            if sel.any():
                bucket_loss[name] += float(sent_losses[sel].sum().item())
                bucket_toks[name] += int(sent_lens[sel].sum().item())

    return {
        name: round(math.exp(min(bucket_loss[name] / max(bucket_toks[name], 1), 50.0)), 2)
        for name, _, _ in buckets
    }


def train_lm(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 2e-3,
    weight_decay: float = 1e-5,
    max_epochs: int = 20,
    patience: int = 4,
    min_delta: float = 1e-3,
    grad_clip: float | None = 1.0,
    checkpoint_path: str | Path | None = None,
    model_config: dict | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, list[float], dict]:
    """Entraîne un modèle de langage avec perte masquée (ignore_index=PAD_IDX) et suivi des gradients.

    Retourne :
    - hist_df    : métriques par époque (train/val loss, ppl, grad_norm moyen/max, temps)
    - step_norms : liste des normes L2 brutes du gradient à chaque mini-lot (avant clipping)
    - summary    : dictionnaire synthétique (meilleure époque, meilleure val_ppl, temps)
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: list[dict] = []
    step_norms: list[float] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    diverged = False
    t_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        total_tokens = 0
        epoch_norms: list[float] = []

        for xb, yb, mask in train_loader:
            xb, yb, mask = xb.to(device), yb.to(device), mask.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))

            if not torch.isfinite(loss):
                diverged = True
                break

            loss.backward()

            # Enregistre la norme globale BRUTE (avant clipping) pour l'analyse de stabilité
            if grad_clip is not None:
                raw_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            else:
                raw_norm = _global_grad_norm(model.parameters())

            if not math.isfinite(raw_norm):
                diverged = True
                break

            step_norms.append(raw_norm)
            epoch_norms.append(raw_norm)
            optimizer.step()

            n_tok = int(mask.sum().item())
            running_loss += loss.item() * n_tok
            total_tokens += n_tok

        if diverged:
            if verbose:
                print(f"Epoch {epoch:02d} | DIVERGENCE détectée (NaN/Inf), arrêt.")
            break

        train_loss = running_loss / max(total_tokens, 1)
        train_ppl = math.exp(min(train_loss, 50.0))
        val_m = evaluate_lm(model, val_loader, device)
        dt = time.perf_counter() - t0

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_ppl": train_ppl,
            "val_loss": val_m["loss"],
            "val_ppl": val_m["ppl"],
            "grad_norm_mean": float(np.mean(epoch_norms)),
            "grad_norm_max": float(np.max(epoch_norms)),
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
                        "best_val_ppl": round(val_m["ppl"], 4),
                        "model_config": model_config or {},
                    },
                )
        else:
            wait += 1

        if verbose and (epoch == 1 or improved or epoch % 5 == 0 or wait >= patience):
            mark = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{max_epochs} | "
                f"train_ppl={train_ppl:6.2f} | val_loss={val_m['loss']:.4f} val_ppl={val_m['ppl']:6.2f} | "
                f"grad_max={epoch_norms and max(epoch_norms):.2f} | {dt:.2f}s{mark}"
            )

        if patience > 0 and wait >= patience:
            if verbose:
                print(f"Early stopping à l'époque {epoch} (best_epoch={best_epoch}, val_ppl={math.exp(best_val_loss):.2f}).")
            break

    total_time = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    hist_df = pd.DataFrame(history)
    if len(hist_df) > 0 and best_epoch > 0:
        best_row = hist_df.loc[hist_df["epoch"] == best_epoch].iloc[0]
        summary = {
            "best_epoch": int(best_epoch),
            "epochs_run": int(len(hist_df)),
            "best_val_loss": round(float(best_row["val_loss"]), 4),
            "best_val_ppl": round(float(best_row["val_ppl"]), 2),
            "max_grad_norm": round(float(hist_df["grad_norm_max"].max()), 3),
            "total_time_s": round(total_time, 2),
            "time_per_epoch_s": round(total_time / len(hist_df), 2),
            "diverged": diverged,
        }
    else:
        summary = {
            "best_epoch": 0, "epochs_run": 0, "best_val_loss": float("nan"),
            "best_val_ppl": float("nan"), "max_grad_norm": float("nan"),
            "total_time_s": round(total_time, 2), "time_per_epoch_s": float("nan"),
            "diverged": True,
        }
    return hist_df, step_norms, summary


# --------------------------------------------------------------------------
# Entraînement et évaluation du système Seq2Seq (FR -> EN)
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate_seq2seq(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Évalue la perte CE masquée et la perplexité Seq2Seq (teacher forcing = 1.0)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, reduction="sum")
    total_loss = 0.0
    total_tokens = 0

    for src, src_lens, tgt_in, tgt_out, tgt_mask in loader:
        src, src_lens = src.to(device), src_lens.to(device)
        tgt_in, tgt_out, tgt_mask = tgt_in.to(device), tgt_out.to(device), tgt_mask.to(device)
        logits = model(src, src_lens, tgt_in, teacher_forcing_ratio=1.0)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        total_loss += loss.item()
        total_tokens += int(tgt_mask.sum().item())

    avg_loss = total_loss / max(total_tokens, 1)
    return {"loss": avg_loss, "ppl": math.exp(min(avg_loss, 50.0))}


def train_seq2seq(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    max_epochs: int = 25,
    patience: int = 5,
    min_delta: float = 1e-3,
    teacher_forcing_ratio: float = 0.5,
    grad_clip: float = 1.0,
    checkpoint_path: str | Path | None = None,
    model_config: dict | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Entraîne un modèle Seq2Seq avec teacher forcing, perte masquée et early stopping."""
    model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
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
        total_tokens = 0
        max_norm = 0.0

        for src, src_lens, tgt_in, tgt_out, tgt_mask in train_loader:
            src, src_lens = src.to(device), src_lens.to(device)
            tgt_in, tgt_out, tgt_mask = tgt_in.to(device), tgt_out.to(device), tgt_mask.to(device)

            optimizer.zero_grad()
            logits = model(src, src_lens, tgt_in, teacher_forcing_ratio=teacher_forcing_ratio)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            loss.backward()
            raw_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            max_norm = max(max_norm, raw_norm)
            optimizer.step()

            n_tok = int(tgt_mask.sum().item())
            running_loss += loss.item() * n_tok
            total_tokens += n_tok

        train_loss = running_loss / max(total_tokens, 1)
        train_ppl = math.exp(min(train_loss, 50.0))
        val_m = evaluate_seq2seq(model, val_loader, device)
        dt = time.perf_counter() - t0

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_ppl": train_ppl,
            "val_loss": val_m["loss"],
            "val_ppl": val_m["ppl"],
            "grad_norm_max": max_norm,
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
                        "best_val_ppl": round(val_m["ppl"], 4),
                        "model_config": model_config or {},
                    },
                )
        else:
            wait += 1

        if verbose and (epoch == 1 or improved or epoch % 5 == 0 or wait >= patience):
            mark = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{max_epochs} | "
                f"train_loss={train_loss:.4f} (ppl={train_ppl:6.2f}) | "
                f"val_loss={val_m['loss']:.4f} (ppl={val_m['ppl']:6.2f}) | "
                f"grad_max={max_norm:.2f} | {dt:.2f}s{mark}"
            )

        if wait >= patience:
            if verbose:
                print(
                    f"Early stopping à l'époque {epoch} "
                    f"(best_epoch={best_epoch}, val_loss={best_val_loss:.4f}, val_ppl={math.exp(best_val_loss):.2f})."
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
        "best_val_loss": round(float(best_row["val_loss"]), 4),
        "best_val_ppl": round(float(best_row["val_ppl"]), 2),
        "total_time_s": round(total_time, 2),
    }
    return hist_df, summary

