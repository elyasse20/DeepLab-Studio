"""Partie III - Décodage Seq2Seq (glouton & beam search) et évaluation BLEU-4."""

from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.tatoeba import BOS_IDX, EOS_IDX, PAD_IDX, Vocab
from src.models.seq2seq import Seq2Seq


@torch.no_grad()
def greedy_decode_batch(
    model: Seq2Seq,
    src: torch.Tensor,
    src_lens: torch.Tensor,
    max_len: int = 20,
) -> list[list[int]]:
    """Décodage glouton vectorisé sur un mini-lot (B, S) -> liste de B séquences d'IDs."""
    model.eval()
    bs = src.size(0)
    hidden = model.encoder(src, src_lens)
    inp = torch.full((bs,), BOS_IDX, dtype=torch.long, device=src.device)

    finished = torch.zeros(bs, dtype=torch.bool, device=src.device)
    outputs: list[list[int]] = [[] for _ in range(bs)]

    for _ in range(max_len):
        logits, hidden = model.decoder.forward_step(inp, hidden)
        next_tok = logits.argmax(dim=-1)                        # (B,)
        for i in range(bs):
            if not finished[i]:
                tok_id = int(next_tok[i].item())
                if tok_id == EOS_IDX:
                    finished[i] = True
                else:
                    outputs[i].append(tok_id)
        if finished.all():
            break
        inp = next_tok
    return outputs


@torch.no_grad()
def beam_search_decode_one(
    model: Seq2Seq,
    src_1: torch.Tensor,
    src_len_1: torch.Tensor,
    beam_width: int = 3,
    max_len: int = 20,
    length_penalty: float = 0.6,
) -> list[int]:
    """Beam search avec normalisation par la longueur (Wu et al., 2016) sur une phrase."""
    model.eval()
    h0, c0 = model.encoder(src_1, src_len_1)                    # (L, 1, H)

    # Chaque faisceau : (log_prob_cumulee, sequence_ids, (h, c), termine)
    beams: list[tuple[float, list[int], tuple[torch.Tensor, torch.Tensor], bool]] = [
        (0.0, [BOS_IDX], (h0, c0), False)
    ]
    completed: list[tuple[float, list[int]]] = []

    def norm_score(log_p: float, seq_len: int) -> float:
        lp = ((5.0 + max(seq_len, 1)) / 6.0) ** length_penalty
        return log_p / lp

    for _ in range(max_len):
        active = [b for b in beams if not b[3]]
        if not active:
            break

        # Regroupe les faisceaux actifs en un seul mini-lot de taille len(active)
        tokens = torch.tensor([b[1][-1] for b in active], dtype=torch.long, device=src_1.device)
        h_cat = torch.cat([b[2][0] for b in active], dim=1)     # (L, K, H)
        c_cat = torch.cat([b[2][1] for b in active], dim=1)

        logits, (h_next, c_next) = model.decoder.forward_step(tokens, (h_cat, c_cat))
        log_probs = F.log_softmax(logits, dim=-1)               # (K, V)
        top_lp, top_ids = log_probs.topk(beam_width, dim=-1)    # (K, B)

        candidates = []
        for k, (score_k, seq_k, _, _) in enumerate(active):
            hk = h_next[:, k : k + 1, :].contiguous()
            ck = c_next[:, k : k + 1, :].contiguous()
            for r in range(beam_width):
                tok_id = int(top_ids[k, r].item())
                new_lp = score_k + float(top_lp[k, r].item())
                if tok_id == EOS_IDX:
                    completed.append((norm_score(new_lp, len(seq_k) - 1), seq_k[1:]))
                else:
                    candidates.append((new_lp, seq_k + [tok_id], (hk, ck), False))

        candidates.sort(key=lambda item: norm_score(item[0], len(item[1]) - 1), reverse=True)
        beams = candidates[:beam_width]

    if completed:
        completed.sort(key=lambda item: item[0], reverse=True)
        return completed[0][1]
    if beams:
        return beams[0][1][1:]
    return []


def compute_corpus_bleu(
    hypotheses: list[list[str]],
    references: list[list[str]],
    max_n: int = 4,
) -> dict[str, float]:
    """Calcule le corpus BLEU-4 (Papineni et al., 2002) + précisions p_1..p_4 et BP.

    Implémentation exacte sans dépendance externe (valeurs exprimées sur [0, 100]).
    """
    clipped = [0] * max_n
    totals = [0] * max_n
    hyp_len = 0
    ref_len = 0

    for hyp, ref in zip(hypotheses, references):
        hyp_len += len(hyp)
        ref_len += len(ref)
        for n in range(1, max_n + 1):
            if len(hyp) < n:
                continue
            hyp_ngrams = Counter(tuple(hyp[i : i + n]) for i in range(len(hyp) - n + 1))
            ref_ngrams = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
            totals[n - 1] += sum(hyp_ngrams.values())
            for ng, cnt in hyp_ngrams.items():
                clipped[n - 1] += min(cnt, ref_ngrams.get(ng, 0))

    precisions = []
    for n in range(max_n):
        p = (clipped[n] / totals[n]) if totals[n] > 0 else 0.0
        precisions.append(p)

    if hyp_len == 0:
        bp = 0.0
    elif hyp_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - ref_len / hyp_len)

    if all(p > 0 for p in precisions):
        bleu = bp * math.exp(sum(math.log(p) for p in precisions) / max_n)
    else:
        bleu = 0.0

    return {
        "bleu": round(100.0 * bleu, 2),
        "p1": round(100.0 * precisions[0], 2),
        "p2": round(100.0 * precisions[1], 2),
        "p3": round(100.0 * precisions[2], 2),
        "p4": round(100.0 * precisions[3], 2),
        "bp": round(bp, 4),
    }


def sentence_bleu_smooth(hyp: list[str], ref: list[str]) -> float:
    """BLEU-4 lissé (+1 smoothing) au niveau phrase pour trier exemples réussis et ratés."""
    if not hyp:
        return 0.0
    log_sum = 0.0
    for n in range(1, 5):
        h_ng = Counter(tuple(hyp[i : i + n]) for i in range(max(0, len(hyp) - n + 1)))
        r_ng = Counter(tuple(ref[i : i + n]) for i in range(max(0, len(ref) - n + 1)))
        tot = sum(h_ng.values())
        clip = sum(min(c, r_ng.get(ng, 0)) for ng, c in h_ng.items())
        p = (clip + 1.0) / (tot + 1.0) if n > 1 else (clip / max(tot, 1))
        if p <= 0:
            return 0.0
        log_sum += math.log(p)
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1.0 - len(ref) / max(len(hyp), 1))
    return 100.0 * bp * math.exp(log_sum / 4.0)


def translate_pairs(
    model: Seq2Seq,
    pairs: list[tuple[list[str], list[str]]],
    vocab_src: Vocab,
    vocab_tgt: Vocab,
    device: torch.device,
    strategy: str = "greedy",
    beam_width: int = 3,
    batch_size: int = 128,
    max_len: int = 20,
) -> tuple[list[list[str]], float]:
    """Traduit une liste de paires (fr, en) avec 'greedy' ou 'beam' et mesure le temps."""
    model.eval()
    t0 = time.perf_counter()
    hyps: list[list[str]] = []

    if strategy == "greedy":
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            enc = [vocab_src.encode(fr, add_bos=False, add_eos=True) for fr, _ in chunk]
            s_max = max(len(s) for s in enc)
            src = torch.full((len(chunk), s_max), PAD_IDX, dtype=torch.long, device=device)
            lens = torch.zeros(len(chunk), dtype=torch.long, device=device)
            for i, s in enumerate(enc):
                src[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                lens[i] = len(s)
            ids_batch = greedy_decode_batch(model, src, lens, max_len=max_len)
            for ids in ids_batch:
                hyps.append(vocab_tgt.decode(ids, stop_at_eos=True))
    elif strategy == "beam":
        for fr, _ in pairs:
            enc = vocab_src.encode(fr, add_bos=False, add_eos=True)
            src_1 = torch.tensor([enc], dtype=torch.long, device=device)
            len_1 = torch.tensor([len(enc)], dtype=torch.long, device=device)
            ids = beam_search_decode_one(model, src_1, len_1, beam_width=beam_width, max_len=max_len)
            hyps.append(vocab_tgt.decode(ids, stop_at_eos=True))
    else:
        raise ValueError(f"Stratégie inconnue : {strategy}")

    elapsed = round(time.perf_counter() - t0, 2)
    return hyps, elapsed


def bleu_by_source_length(
    pairs: list[tuple[list[str], list[str]]],
    hyps: list[list[str]],
    buckets: tuple[tuple[str, int, int], ...] = (
        ("courtes (<=6)", 1, 6),
        ("moyennes (7-10)", 7, 10),
        ("longues (>=11)", 11, 100),
    ),
) -> dict[str, float]:
    """Calcule le corpus BLEU-4 par tranche de longueur de phrase source (mesure le goulot Seq2Seq)."""
    out = {}
    for name, lo, hi in buckets:
        h_sub, r_sub = [], []
        for (fr, en), h in zip(pairs, hyps):
            if lo <= len(fr) <= hi:
                h_sub.append(h)
                r_sub.append(en)
        out[name] = compute_corpus_bleu(h_sub, r_sub)["bleu"] if h_sub else 0.0
    return out
