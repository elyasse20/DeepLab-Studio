"""Partie III - Chargement, tokenisation, vocabulaire et DataLoaders pour Tatoeba (fra-eng).

Corpus parallèle anglais-français issu de Tatoeba (archive officielle PyTorch :
https://download.pytorch.org/tutorial/data.zip -> data/eng-fra.txt).

Protocole anti-fuite :
    1. Nettoyage, tokenisation word-level avec séparation de la ponctuation et dédoublonnage.
    2. Filtrage des phrases de longueur [min_len, max_len] (par défaut 3 à 15 mots).
    3. Split 70 % train / 15 % validation / 15 % test avec graine fixée.
    4. Vocabulaires (FR et EN) construits EXCLUSIVEMENT sur le train (min_freq=2),
       avec les 4 tokens spéciaux : <PAD>=0, <BOS>=1, <EOS>=2, <UNK>=3.
    5. DataLoaders à padding dynamique par mini-lot et masques explicites :
       - Modèle de langage (LM) sur la langue cible (EN) : x = seq[:-1], y = seq[1:]
       - Traduction Seq2Seq (FR -> EN) : src, src_len, tgt_in, tgt_out, tgt_mask.
"""

from __future__ import annotations

import re
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN = "<PAD>", "<BOS>", "<EOS>", "<UNK>"
PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

TATOEBA_URL = "https://download.pytorch.org/tutorial/data.zip"


def download_tatoeba(data_home: str = "data") -> Path:
    """Télécharge et extrait eng-fra.txt depuis l'archive officielle PyTorch (avec cache)."""
    out_dir = Path(data_home) / "tatoeba"
    txt_path = out_dir / "eng-fra.txt"
    if txt_path.exists():
        return txt_path

    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "data.zip"
    if not zip_path.exists():
        print(f"Téléchargement de Tatoeba fra-eng depuis {TATOEBA_URL} ...")
        urllib.request.urlretrieve(TATOEBA_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        member = next(m for m in zf.namelist() if m.endswith("eng-fra.txt"))
        with zf.open(member) as src_f, open(txt_path, "wb") as dst_f:
            dst_f.write(src_f.read())
    zip_path.unlink(missing_ok=True)
    return txt_path


def normalize_and_tokenize(text: str) -> list[str]:
    """Normalise une phrase (Unicode NFKC, minuscules) et la découpe en tokens."""
    text = unicodedata.normalize("NFKC", text.strip().lower())
    # Uniformise les apostrophes typographiques et sépare la ponctuation
    text = text.replace("’", "'").replace("«", " ").replace("»", " ")
    text = re.sub(r"([.,!?;:])", r" \1 ", text)
    text = re.sub(r"(['\-])", r" \1 ", text)
    # Conserve lettres (y compris accents français), chiffres et ponctuation simple
    text = re.sub(r"[^a-zàâäéèêëîïôöùûüçœæ0-9.,!?;:'\-]+", " ", text)
    return [tok for tok in text.split() if tok]


class Vocab:
    """Vocabulaire bidirectionnel mot <-> identifiant avec tokens spéciaux."""

    def __init__(self, name: str, min_freq: int = 2, max_size: int | None = None) -> None:
        self.name = name
        self.min_freq = min_freq
        self.max_size = max_size
        self.itos: list[str] = list(SPECIAL_TOKENS)
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        self.freqs: Counter[str] = Counter()

    def build(self, tokenized_sentences: list[list[str]]) -> Vocab:
        """Construit le vocabulaire EXCLUSIVEMENT sur les phrases d'entraînement."""
        for sent in tokenized_sentences:
            self.freqs.update(sent)

        candidates = [
            (tok, cnt) for tok, cnt in self.freqs.most_common()
            if cnt >= self.min_freq and tok not in self.stoi
        ]
        if self.max_size is not None:
            candidates = candidates[: max(0, self.max_size - len(self.itos))]

        for tok, _ in candidates:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)
        return self

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(t, UNK_IDX) for t in tokens]
        if add_bos:
            ids = [BOS_IDX] + ids
        if add_eos:
            ids = ids + [EOS_IDX]
        return ids

    def decode(self, ids: list[int], stop_at_eos: bool = True) -> list[str]:
        words = []
        for idx in ids:
            if idx == BOS_IDX or idx == PAD_IDX:
                continue
            if stop_at_eos and idx == EOS_IDX:
                break
            words.append(self.itos[idx] if 0 <= idx < len(self.itos) else UNK_TOKEN)
        return words

    def unk_rate(self, tokenized_sentences: list[list[str]]) -> float:
        """Proportion de tokens mappés vers <UNK> sur un ensemble de phrases."""
        total = sum(len(s) for s in tokenized_sentences)
        if total == 0:
            return 0.0
        n_unk = sum(1 for s in tokenized_sentences for t in s if t not in self.stoi)
        return n_unk / total


@dataclass
class TatoebaData:
    """Conteneur des splits parallèles (FR, EN) et des vocabulaires appris sur le train."""
    train_pairs: list[tuple[list[str], list[str]]]
    val_pairs: list[tuple[list[str], list[str]]]
    test_pairs: list[tuple[list[str], list[str]]]
    vocab_fr: Vocab
    vocab_en: Vocab
    report: dict


def prepare_tatoeba(
    data_home: str = "data",
    min_len: int = 3,
    max_len: int = 15,
    max_pairs: int = 30_000,
    min_freq: int = 2,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> TatoebaData:
    """Télécharge, nettoie, filtre, découpe (70/15/15) et construit les vocabulaires train."""
    txt_path = download_tatoeba(data_home)
    raw_lines = txt_path.read_text(encoding="utf-8").splitlines()

    seen: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    pairs: list[tuple[list[str], list[str]]] = []

    for line in raw_lines:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        # Le fichier eng-fra.txt contient : colonne 0 = anglais, colonne 1 = français
        en_toks = normalize_and_tokenize(parts[0])
        fr_toks = normalize_and_tokenize(parts[1])
        if not (min_len <= len(fr_toks) <= max_len and min_len <= len(en_toks) <= max_len):
            continue
        key = (tuple(fr_toks), tuple(en_toks))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((fr_toks, en_toks))

    # Sous-échantillonnage reproductible si le corpus filtré dépasse max_pairs
    rng = np.random.default_rng(seed)
    if max_pairs is not None and len(pairs) > max_pairs:
        chosen = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[int(i)] for i in chosen]

    # Split 70 / 15 / 15 (stratifié par tranche de longueur cible pour équilibrer les longueurs)
    lengths_bin = np.array([min(len(en) // 3, 4) for _, en in pairs])
    idx = np.arange(len(pairs))
    holdout = val_size + test_size
    idx_tr, idx_tmp, _, y_tmp = train_test_split(
        idx, lengths_bin, test_size=holdout, stratify=lengths_bin, random_state=seed
    )
    idx_va, idx_te = train_test_split(
        idx_tmp, test_size=test_size / holdout, stratify=y_tmp, random_state=seed
    )

    train_pairs = [pairs[i] for i in idx_tr]
    val_pairs = [pairs[i] for i in idx_va]
    test_pairs = [pairs[i] for i in idx_te]

    # Vocabulaires construits EXCLUSIVEMENT sur le train
    vocab_fr = Vocab("fr", min_freq=min_freq).build([fr for fr, _ in train_pairs])
    vocab_en = Vocab("en", min_freq=min_freq).build([en for _, en in train_pairs])

    report = {
        "lignes_brutes": len(raw_lines),
        "paires_retenues": len(pairs),
        "n_train": len(train_pairs),
        "n_val": len(val_pairs),
        "n_test": len(test_pairs),
        "vocab_fr": len(vocab_fr),
        "vocab_en": len(vocab_en),
        "unk_fr_train": round(100 * vocab_fr.unk_rate([fr for fr, _ in train_pairs]), 2),
        "unk_fr_val": round(100 * vocab_fr.unk_rate([fr for fr, _ in val_pairs]), 2),
        "unk_en_train": round(100 * vocab_en.unk_rate([en for _, en in train_pairs]), 2),
        "unk_en_val": round(100 * vocab_en.unk_rate([en for _, en in val_pairs]), 2),
    }
    return TatoebaData(train_pairs, val_pairs, test_pairs, vocab_fr, vocab_en, report)


# --------------------------------------------------------------------------
# Datasets & collate_fn (padding dynamique + masquage) pour LM et Seq2Seq
# --------------------------------------------------------------------------
class LanguageModelDataset(Dataset):
    """Séquences encodées [BOS, w_1, ..., w_T, EOS] pour le modèle de langage."""

    def __init__(self, sentences: list[list[str]], vocab: Vocab) -> None:
        self.encoded = [vocab.encode(s, add_bos=True, add_eos=True) for s in sentences]

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> list[int]:
        return self.encoded[idx]


def collate_lm(batch: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Padding dynamique d'un mini-lot LM.

    Retourne :
    - x    : (B, L_max - 1) entrées  [BOS, w_1, ..., w_T]
    - y    : (B, L_max - 1) cibles   [w_1, ..., w_T, EOS]
    - mask : (B, L_max - 1) booléen, True sur les vrais tokens (y != PAD_IDX)
    """
    max_len = max(len(seq) for seq in batch) - 1
    bs = len(batch)
    x = torch.full((bs, max_len), PAD_IDX, dtype=torch.long)
    y = torch.full((bs, max_len), PAD_IDX, dtype=torch.long)

    for i, seq in enumerate(batch):
        L = len(seq) - 1
        x[i, :L] = torch.tensor(seq[:-1], dtype=torch.long)
        y[i, :L] = torch.tensor(seq[1:], dtype=torch.long)

    mask = y != PAD_IDX
    return x, y, mask


class Seq2SeqDataset(Dataset):
    """Paires encodées (src FR + EOS, tgt BOS + EN + EOS) pour la traduction Seq2Seq."""

    def __init__(
        self,
        pairs: list[tuple[list[str], list[str]]],
        vocab_src: Vocab,
        vocab_tgt: Vocab,
    ) -> None:
        self.items = [
            (
                vocab_src.encode(fr, add_bos=False, add_eos=True),
                vocab_tgt.encode(en, add_bos=True, add_eos=True),
            )
            for fr, en in pairs
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.items[idx]


def collate_seq2seq(
    batch: list[tuple[list[int], list[int]]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Padding dynamique pour Seq2Seq.

    Retourne (src, src_lens, tgt_in, tgt_out, tgt_mask) :
    - src      : (B, S_max) séquence source FR paddée
    - src_lens : (B,) longueurs réelles de src (pour pack_padded_sequence)
    - tgt_in   : (B, T_max - 1) entrées du décodeur [BOS, u_1, ..., u_T]
    - tgt_out  : (B, T_max - 1) cibles du décodeur  [u_1, ..., u_T, EOS]
    - tgt_mask : (B, T_max - 1) masque booléen (tgt_out != PAD_IDX)
    """
    bs = len(batch)
    s_max = max(len(s) for s, _ in batch)
    t_max = max(len(t) for _, t in batch) - 1

    src = torch.full((bs, s_max), PAD_IDX, dtype=torch.long)
    src_lens = torch.zeros(bs, dtype=torch.long)
    tgt_in = torch.full((bs, t_max), PAD_IDX, dtype=torch.long)
    tgt_out = torch.full((bs, t_max), PAD_IDX, dtype=torch.long)

    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        src_lens[i] = len(s)
        lt = len(t) - 1
        tgt_in[i, :lt] = torch.tensor(t[:-1], dtype=torch.long)
        tgt_out[i, :lt] = torch.tensor(t[1:], dtype=torch.long)

    tgt_mask = tgt_out != PAD_IDX
    return src, src_lens, tgt_in, tgt_out, tgt_mask


def make_lm_loaders(
    data: TatoebaData,
    batch_size: int = 128,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """DataLoaders pour le modèle de langage sur les phrases anglaises (cible)."""
    tr_ds = LanguageModelDataset([en for _, en in data.train_pairs], data.vocab_en)
    va_ds = LanguageModelDataset([en for _, en in data.val_pairs], data.vocab_en)
    te_ds = LanguageModelDataset([en for _, en in data.test_pairs], data.vocab_en)

    g = torch.Generator().manual_seed(seed)
    pin = torch.cuda.is_available()
    return (
        DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g, collate_fn=collate_lm, pin_memory=pin),
        DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_lm, pin_memory=pin),
        DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_lm, pin_memory=pin),
    )


def make_seq2seq_loaders(
    data: TatoebaData,
    batch_size: int = 128,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """DataLoaders pour la traduction Seq2Seq FR -> EN."""
    tr_ds = Seq2SeqDataset(data.train_pairs, data.vocab_fr, data.vocab_en)
    va_ds = Seq2SeqDataset(data.val_pairs, data.vocab_fr, data.vocab_en)
    te_ds = Seq2SeqDataset(data.test_pairs, data.vocab_fr, data.vocab_en)

    g = torch.Generator().manual_seed(seed)
    pin = torch.cuda.is_available()
    return (
        DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g, collate_fn=collate_seq2seq, pin_memory=pin),
        DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_seq2seq, pin_memory=pin),
        DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_seq2seq, pin_memory=pin),
    )
