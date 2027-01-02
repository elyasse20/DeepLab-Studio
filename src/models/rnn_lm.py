"""Partie III - Modèles de langage autorégressifs : RNN simple, LSTM et GRU.

Les trois architectures partagent exactement la même enveloppe (Embedding,
projection de sortie, Dropout, dimensions embed_dim et hidden_size, num_layers)
afin de comparer les cellules récurrentes à conditions strictement égales.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data.tatoeba import PAD_IDX


class RecurrentLM(nn.Module):
    """Modèle de langage récurrent configurable ('rnn', 'lstm', 'gru')."""

    CELL_MAP = {
        "rnn": nn.RNN,
        "lstm": nn.LSTM,
        "gru": nn.GRU,
    }

    def __init__(
        self,
        vocab_size: int,
        cell_type: str = "lstm",
        embed_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        padding_idx: int = PAD_IDX,
    ) -> None:
        super().__init__()
        cell_key = cell_type.lower()
        if cell_key not in self.CELL_MAP:
            raise ValueError(f"cell_type inconnu : {cell_type} (attendu 'rnn', 'lstm' ou 'gru')")

        self.cell_type = cell_key
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.emb_drop = nn.Dropout(dropout)

        rnn_cls = self.CELL_MAP[cell_key]
        self.rnn = rnn_cls(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, T) d'indices de tokens -> logits : (B, T, vocab_size)."""
        emb = self.emb_drop(self.embedding(x))
        out, _ = self.rnn(emb)
        return self.fc(self.out_drop(out))
