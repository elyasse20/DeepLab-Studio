"""Partie II - Implémentations manuelles de la corrélation croisée 2D et du pooling.

Chaque fonction implémente explicitement le balayage spatial (fenêtre glissante)
et la formule de sortie floor((n + 2p - k) / s) + 1, sans appeler F.conv2d ni
F.max_pool2d / F.avg_pool2d, afin de vérifier l'exactitude contre PyTorch via
torch.allclose().
"""

from __future__ import annotations

import torch


def _pad2d(x: torch.Tensor, padding: int, value: float = 0.0) -> torch.Tensor:
    """Ajoute un padding constant sur les deux dernières dimensions (H, W)."""
    if padding == 0:
        return x
    *lead, h, w = x.shape
    out = torch.full((*lead, h + 2 * padding, w + 2 * padding), value, dtype=x.dtype, device=x.device)
    out[..., padding : padding + h, padding : padding + w] = x
    return out


def corr2d_manual(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
) -> torch.Tensor:
    """Corrélation croisée 2D manuelle.

    Supporte :
    - 2D simple : x (H, W), weight (kH, kW) -> sortie (H_out, W_out)
    - 4D multi-canaux : x (N, C_in, H, W), weight (C_out, C_in, kH, kW),
      bias optionnel (C_out,) -> sortie (N, C_out, H_out, W_out)
    """
    squeeze_2d = x.ndim == 2
    if squeeze_2d:
        x = x.unsqueeze(0).unsqueeze(0)
        weight = weight.unsqueeze(0).unsqueeze(0)

    n, c_in, h, w = x.shape
    c_out, c_in_k, kh, kw = weight.shape
    assert c_in == c_in_k, f"Incompatibilité de canaux : {c_in} vs {c_in_k}"

    x_pad = _pad2d(x, padding, value=0.0)
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w + 2 * padding - kw) // stride + 1

    out = torch.zeros((n, c_out, h_out, w_out), dtype=x.dtype, device=x.device)

    for i in range(h_out):
        r0 = i * stride
        for j in range(w_out):
            c0 = j * stride
            # Patch local : (N, C_in, kH, kW)
            patch = x_pad[:, :, r0 : r0 + kh, c0 : c0 + kw]
            # Produit terme à terme et somme sur (C_in, kH, kW) pour chaque filtre C_out
            out[:, :, i, j] = torch.einsum("nchw,ochw->no", patch, weight)

    if bias is not None:
        out = out + bias.view(1, c_out, 1, 1)

    return out[0, 0] if squeeze_2d else out


def pool2d_manual(
    x: torch.Tensor,
    kernel_size: int,
    stride: int | None = None,
    padding: int = 0,
    mode: str = "max",
) -> torch.Tensor:
    """Max-pooling ou Average-pooling 2D manuel sur tenseur 2D (H, W) ou 4D (N, C, H, W)."""
    if stride is None:
        stride = kernel_size
    if mode not in ("max", "avg"):
        raise ValueError(f"Mode inconnu : {mode} (attendu 'max' ou 'avg')")

    squeeze_2d = x.ndim == 2
    if squeeze_2d:
        x = x.unsqueeze(0).unsqueeze(0)

    n, c, h, w = x.shape
    # Pour max-pooling, le padding doit être -inf pour ne jamais gagner le maximum.
    pad_val = float("-inf") if mode == "max" else 0.0
    x_pad = _pad2d(x, padding, value=pad_val)

    h_out = (h + 2 * padding - kernel_size) // stride + 1
    w_out = (w + 2 * padding - kernel_size) // stride + 1
    out = torch.zeros((n, c, h_out, w_out), dtype=x.dtype, device=x.device)

    for i in range(h_out):
        r0 = i * stride
        for j in range(w_out):
            c0 = j * stride
            patch = x_pad[:, :, r0 : r0 + kernel_size, c0 : c0 + kernel_size]
            if mode == "max":
                out[:, :, i, j] = patch.amax(dim=(-2, -1))
            else:
                out[:, :, i, j] = patch.mean(dim=(-2, -1))

    return out[0, 0] if squeeze_2d else out


def max_pool2d_manual(
    x: torch.Tensor, kernel_size: int, stride: int | None = None, padding: int = 0
) -> torch.Tensor:
    """Max-pooling 2D manuel."""
    return pool2d_manual(x, kernel_size=kernel_size, stride=stride, padding=padding, mode="max")


def avg_pool2d_manual(
    x: torch.Tensor, kernel_size: int, stride: int | None = None, padding: int = 0
) -> torch.Tensor:
    """Average-pooling 2D manuel."""
    return pool2d_manual(x, kernel_size=kernel_size, stride=stride, padding=padding, mode="avg")
