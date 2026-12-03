"""Exact probabilities of valid answers, and decision-state analyses (first-token readout, temperature oracle,
logit lens, residual norms).

Notation: for prompt x and candidate token sequence v,
    log P(v, end | x) = sum_j log p(v_j | x, v_<j) + log sum_{t in T} p(t | x, v)
where T is the shared terminator set (prompts.terminator_ids). Nothing here samples.
"""
from __future__ import annotations

import math
from typing import Dict, Hashable, List, Sequence, Tuple

import numpy as np
import torch

from .models import _move, decoder_layers, layer_output_tensor, readout


def _pad_left(seqs: List[List[int]], pad_id: int, device):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, T - len(s):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), mask.to(device), pos.to(device)


def _forward_last_k(model, ids, mask, pos, k: int):
    """Logits for the last k positions only (saves memory on large vocabularies)."""
    try:
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=k, use_cache=False)
        logits = out.logits
        if logits.shape[1] != k:  # older versions ignore the argument
            logits = logits[:, -k:, :]
    except TypeError:
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
        logits = out.logits[:, -k:, :]
    return logits


def _batches(lengths: Sequence[int], max_tokens: int, max_batch: int):
    order = np.argsort(np.asarray(lengths), kind="stable")
    batch, cur_max = [], 0
    for i in order:
        L = lengths[i]
        new_max = max(cur_max, L)
        if batch and (new_max * (len(batch) + 1) > max_tokens or len(batch) >= max_batch):
            yield batch
            batch, new_max = [], L
        batch.append(int(i))
        cur_max = new_max
    if batch:
        yield batch


@torch.no_grad()
def score_sequences(model, items: List[Tuple[Hashable, List[int], List[int]]], term_ids: Sequence[int],
                    pad_id: int, device, max_tokens: int = 16384, max_batch: int = 256) -> Dict[Hashable, Tuple[float, float]]:
    """items: (key, prompt_ids, cand_ids). Returns key -> (log P(cand | prompt), log P(end | prompt, cand))."""
    lengths = [len(p) + len(c) for _, p, c in items]
    res: Dict[Hashable, Tuple[float, float]] = {}
    for bidx in _batches(lengths, max_tokens, max_batch):
        seqs = [items[i][1] + items[i][2] for i in bidx]
        clens = [len(items[i][2]) for i in bidx]
        k = max(clens) + 1
        ids, mask, pos = _pad_left(seqs, pad_id, device)
        logits = _forward_last_k(model, ids, mask, pos, k).float()
        logp = torch.log_softmax(logits, dim=-1)  # [B, k, V]
        dev = logp.device               # the unembedding's device (differs from `device` for a split model)
        term = torch.tensor(list(term_ids), dtype=torch.long, device=dev)
        for r, i in enumerate(bidx):
            cand = items[i][2]
            lc = len(cand)
            idx = torch.arange(k - lc - 1, k - 1, device=dev)
            tok = torch.tensor(cand, dtype=torch.long, device=dev)
            lp_c = logp[r, idx, tok].sum().item()
            lp_t = torch.logsumexp(logp[r, k - 1, term], dim=0).item()
            res[items[i][0]] = (lp_c, lp_t)
    return res


def _first_token_stats(logp_row: torch.Tensor, ft_ids: torch.Tensor) -> Tuple[float, float, List[float]]:
    """Valid first-token mass, N1 over valid first tokens, and their log-probs."""
    lp = logp_row[ft_ids]
    lse = torch.logsumexp(lp, dim=0)
    q = torch.exp(lp - lse)
    H = -(q * torch.log(q.clamp_min(1e-45))).sum()
    return float(torch.exp(lse)), float(torch.exp(H)), lp.tolist()


@torch.no_grad()
def decision_states(model, prompts: List[List[int]], ft_ids_list: List[List[int]], pad_id: int, device,
                    temps: Sequence[float], lens: bool = True, max_tokens: int = 16384,
                    max_batch: int = 64) -> List[dict]:
    """Analyses at the decision position (the last prompt token).

    Returns per prompt: first-token log-probs over the valid first tokens, valid first-token mass, N1 over valid
    first tokens, entropy of the full next-token distribution, top-10 tokens, a temperature curve, and per-layer
    logit-lens statistics and residual RMS.
    """
    layers = decoder_layers(model)
    captured: Dict[int, torch.Tensor] = {}

    def mk_hook(li):
        def hook(_m, _inp, out):
            captured[li] = layer_output_tensor(out)[:, -1, :].detach().float()
        return hook

    handles = [l.register_forward_hook(mk_hook(i)) for i, l in enumerate(layers)] if lens else []
    results: List[dict] = [None] * len(prompts)  # type: ignore
    try:
        for bidx in _batches([len(p) for p in prompts], max_tokens, max_batch):
            captured.clear()
            ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad_id, device)
            logits = _forward_last_k(model, ids, mask, pos, 1)[:, -1, :].float()
            logp = torch.log_softmax(logits, dim=-1)
            lens_lp = []
            if lens:
                for li in range(len(layers)):
                    z = _move(readout(model, captured[li]), logp.device)
                    lens_lp.append(torch.log_softmax(z, dim=-1))  # [B, V]
            for r, i in enumerate(bidx):
                ft = torch.tensor(ft_ids_list[i], dtype=torch.long, device=logp.device)
                vm, n1, ft_lp = _first_token_stats(logp[r], ft)
                p = torch.exp(logp[r])
                H_full = float(-(p * logp[r]).sum())
                top = torch.topk(logp[r], 10)
                curve = []
                for T in temps:
                    lpT = torch.log_softmax(logits[r] / T, dim=-1)
                    vmT, n1T, _ = _first_token_stats(lpT, ft)
                    curve.append((float(T), vmT, n1T))
                rec = {"ft_logp": ft_lp, "ft_vm": vm, "ft_n1": n1, "H_full": H_full,
                       "top10_ids": top.indices.tolist(), "top10_logp": top.values.tolist(), "temp_curve": curve}
                if lens:
                    lv, ln1, lkl, rms = [], [], [], []
                    for li in range(len(layers)):
                        rms.append(float(captured[li][r].pow(2).mean().sqrt()))
                        lpl = lens_lp[li][r]
                        a, b, _ = _first_token_stats(lpl, ft)
                        lv.append(a)
                        ln1.append(b)
                        lkl.append(float((p * (logp[r] - lpl)).sum()))  # KL(final || lens)
                    rec.update({"lens_vm": lv, "lens_n1": ln1, "lens_kl": lkl, "resid_rms": rms})
                results[i] = rec
    finally:
        for h in handles:
            h.remove()
    return results
