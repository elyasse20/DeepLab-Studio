"""Partie III - Architecture Seq2Seq encodeur-décodeur récurrent (FR -> EN).

Composants :
    - Encoder : Embedding + LSTM 2 couches avec pack_padded_sequence afin que
                l'état final (h_n, c_n) corresponde exactement au dernier vrai
                token (<EOS>) de la phrase source, sans être dilué par <PAD>.
    - Decoder : Embedding + LSTM 2 couches initialisé par (h_n, c_n) de l'encodeur,
                générant la séquence cible pas à pas.
    - Seq2Seq : combine Encoder + Decoder avec teacher forcing probabiliste
                (teacher_forcing_ratio) pendant l'entraînement.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.data.tatoeba import PAD_IDX


class Encoder(nn.Module):
    """Encode une phrase source FR en un état caché final (h_n, c_n) de taille fixe."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        padding_idx: int = PAD_IDX,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """src : (B, S), src_lens : (B,) -> (h_n, c_n) chacun de forme (num_layers, B, H)."""
        emb = self.drop(self.embedding(src))
        packed = pack_padded_sequence(
            emb, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, c_n) = self.lstm(packed)
        return h_n, c_n


class Decoder(nn.Module):
    """Décodeur LSTM autorégressif conditionné par l'état final de l'encodeur."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        padding_idx: int = PAD_IDX,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward_step(
        self,
        token: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Un pas de décodage : token (B,) -> (logits (B, V), next_hidden)."""
        emb = self.drop(self.embedding(token).unsqueeze(1))     # (B, 1, E)
        out, hidden = self.lstm(emb, hidden)                    # (B, 1, H)
        logits = self.fc(self.out_drop(out.squeeze(1)))         # (B, V)
        return logits, hidden


class Seq2Seq(nn.Module):
    """Système encodeur-décodeur LSTM complet avec teacher forcing."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int = 256,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(src_vocab_size, embed_dim, hidden_size, num_layers, dropout)
        self.decoder = Decoder(tgt_vocab_size, embed_dim, hidden_size, num_layers, dropout)
        self.tgt_vocab_size = tgt_vocab_size

    def forward(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_in: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        """Propagation avant Seq2Seq.

        - src    : (B, S) tokens source FR
        - tgt_in : (B, T) entrées cible [BOS, u_1, ..., u_{T-1}]
        - Retourne logits : (B, T, tgt_vocab_size)
        """
        bs, t_len = tgt_in.shape
        hidden = self.encoder(src, src_lens)

        logits_all = torch.zeros(
            (bs, t_len, self.tgt_vocab_size),
            dtype=torch.float32,
            device=src.device,
        )

        inp = tgt_in[:, 0]                                      # <BOS> pour tout le lot
        for t in range(t_len):
            logits_t, hidden = self.decoder.forward_step(inp, hidden)
            logits_all[:, t, :] = logits_t
            if t + 1 < t_len:
                use_tf = random.random() < teacher_forcing_ratio
                inp = tgt_in[:, t + 1] if use_tf else logits_t.argmax(dim=-1)

        return logits_all
