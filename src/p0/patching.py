"""Coarse activation-patching screen: base residual stream -> post-trained model, same token ids (chat context).

For each layer l and each prompt, we replace the post-trained model's residual stream after decoder layer l with
the base model's, either at the decision position only ("last") or at every position ("all"), and read the
decision-position first-token distribution. Two controls at the decision position, matched in what they change:
  shuffle   : base residual from a different prompt of the same task (tests wording specificity)
  cross_task: base residual from a prompt of a different task of the same tier (amendment A4, registered
              2026-11-25 before any phase-1 task was scored; separates a task-specific state from a generic
              base-versus-post shift)
  random    : post residual plus a random direction with the norm of (base - post) (tests direction specificity)
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from .models import decoder_layers, layer_output_tensor, replace_layer_output
from .scoring import _batches, _first_token_stats, _forward_last_k, _pad_left


@torch.no_grad()
def safe_to(t: torch.Tensor, device) -> torch.Tensor:
    """Move a tensor to another device. GPU-to-GPU copies are routed through host memory: on some platforms
    (observed on an AMD EPYC server with 20 GB RTX A4500 cards, 2026-11-25) direct peer-to-peer copies silently corrupt
    data; integer token ids then go out of range, and float activations would be corrupted without any error."""
    device = torch.device(device)
    if t.device == device:
        return t
    if t.device.type == "cuda" and device.type == "cuda":
        return t.cpu().to(device)
    return t.to(device)


def p2p_selftest(dev_a, dev_b, n: int = 1 << 20) -> dict:
    """Copy the same data GPU->GPU directly and via host memory; report whether the direct copy is intact."""
    a, b = torch.device(dev_a), torch.device(dev_b)
    if a == b or a.type != "cuda" or b.type != "cuda":
        return {"checked": False}
    x = torch.randint(0, 100_000, (n,), device=a)
    f = torch.randn(n, device=a)
    direct_ok = bool((x.to(b).cpu() == x.cpu()).all()) and bool(torch.equal(f.to(b).cpu(), f.cpu()))
    host_ok = bool((safe_to(x, b).cpu() == x.cpu()).all()) and bool(torch.equal(safe_to(f, b).cpu(), f.cpu()))
    return {"checked": True, "direct_p2p_intact": direct_ok, "via_host_intact": host_ok,
            "can_access_peer": bool(torch.cuda.can_device_access_peer(a.index or 0, b.index or 0))}


def _device_guard(model):
    """Make the model's GPU the current CUDA device during its forward pass. With two models on two GPUs, library
    code that allocates on the *current* device (rather than the input's device) would otherwise mix devices.
    A no-op on CPU and for single-GPU runs."""
    import contextlib
    dev = next(model.parameters()).device
    return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()


def capture_all_layers(model, ids, mask, pos) -> List[torch.Tensor]:
    layers = decoder_layers(model)
    store: Dict[int, torch.Tensor] = {}

    def mk(li):
        def hook(_m, _i, out):
            store[li] = layer_output_tensor(out).detach().clone()
        return hook

    hs = [l.register_forward_hook(mk(i)) for i, l in enumerate(layers)]
    try:
        with _device_guard(model):
            logits = _forward_last_k(model, ids, mask, pos, 1)[:, -1, :].float()
    finally:
        for h in hs:
            h.remove()
    return [store[i] for i in range(len(layers))], logits


@torch.no_grad()
def run_patched(model, ids, mask, pos, layer: int, new_hidden_fn):
    layers = decoder_layers(model)

    def hook(_m, _i, out):
        h = layer_output_tensor(out)
        return replace_layer_output(out, new_hidden_fn(h))

    hd = layers[layer].register_forward_hook(hook)
    try:
        with _device_guard(model):
            logits = _forward_last_k(model, ids, mask, pos, 1)[:, -1, :].float()
    finally:
        hd.remove()
    return logits


def _stats(logits: torch.Tensor, ft_lists: List[List[int]], device) -> List[tuple]:
    lp = torch.log_softmax(logits, dim=-1)
    out = []
    for r, ft in enumerate(ft_lists):
        vm, n1, _ = _first_token_stats(lp[r], torch.tensor(ft, dtype=torch.long, device=lp.device))
        out.append((vm, n1))
    return out


@torch.no_grad()
def patch_screen(base, post, prompts: List[List[int]], ft_lists: List[List[int]], shuffle_partner: Sequence[int],
                 pad_id: int, device, seed: int = 0, max_tokens: int = 8192, max_batch: int = 16,
                 variants=("last", "all", "shuffle", "random"), base_device=None,
                 cross_partner: Sequence[int] | None = None) -> List[dict]:
    """Returns one record per prompt with clean stats for both models and per-layer patched stats per variant.

    shuffle_partner[i] is the index of another prompt of the same task; cross_partner[i] (needed for the cross_task
    variant) is the index of a prompt of a different task of the same tier. Left padding aligns the decision
    position (index -1) across a batch, so last-position replacements are exact.
    device: where the post model lives (all patched runs happen there). base_device: where the base model lives
    (default: same device). With two devices, base residuals are moved to the post device before replacement;
    the computation is otherwise identical to the single-device case.
    """
    base_device = base_device or device
    if "cross_task" in variants and cross_partner is None:
        raise ValueError("the cross_task variant needs cross_partner")
    n_layers = len(decoder_layers(post))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    recs = [dict(base=None, post=None, layers={v: [None] * n_layers for v in variants}) for _ in prompts]
    batches = list(_batches([len(p) for p in prompts], max_tokens, max_batch))

    # Pass 1: base residuals at the decision position for every prompt (small), used by the shuffle control.
    base_last = [None] * len(prompts)
    for bidx in batches:
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad_id, base_device)
        hb, _ = capture_all_layers(base, ids, mask, pos)
        for r, i in enumerate(bidx):
            base_last[i] = torch.stack([hb[l][r, -1, :] for l in range(n_layers)]).cpu()
        del hb

    # Pass 2: clean stats and patched runs, one batch at a time.
    for bidx in batches:
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad_id, device)
        fts = [ft_lists[i] for i in bidx]
        hb, lb = capture_all_layers(base, safe_to(ids, base_device), safe_to(mask, base_device),
                                    safe_to(pos, base_device))
        if torch.device(base_device) != torch.device(device):
            hb = [safe_to(h, device) for h in hb]
            lb = safe_to(lb, device)
        hp, lpst = capture_all_layers(post, ids, mask, pos)
        hp = [safe_to(h, device) for h in hp]      # one compute device even if the post model is split
        sb, sp = _stats(lb, fts, device), _stats(lpst, fts, device)
        for r, i in enumerate(bidx):
            recs[i]["base"], recs[i]["post"] = sb[r], sp[r]
        for l in range(n_layers):
            for v in variants:
                if v == "last":
                    def fn(h, l=l):
                        h = h.clone(); h[:, -1, :] = safe_to(hb[l][:, -1, :], h.device).to(h.dtype); return h
                elif v == "all":
                    def fn(h, l=l):
                        return safe_to(hb[l], h.device).to(h.dtype)
                elif v == "shuffle":
                    donor = safe_to(torch.stack([base_last[shuffle_partner[i]][l] for i in bidx]), device)

                    def fn(h, donor=donor):
                        h = h.clone(); h[:, -1, :] = safe_to(donor, h.device).to(h.dtype); return h
                elif v == "cross_task":
                    donor = safe_to(torch.stack([base_last[cross_partner[i]][l] for i in bidx]), device)

                    def fn(h, donor=donor):
                        h = h.clone(); h[:, -1, :] = safe_to(donor, h.device).to(h.dtype); return h
                elif v == "random":
                    delta = (hb[l][:, -1, :] - hp[l][:, -1, :]).float()
                    norms = delta.norm(dim=-1, keepdim=True)
                    u = safe_to(torch.randn(tuple(delta.shape), generator=gen), delta.device)
                    u = u / u.norm(dim=-1, keepdim=True)
                    repl = hp[l][:, -1, :].float() + norms * u

                    def fn(h, repl=repl):
                        h = h.clone(); h[:, -1, :] = safe_to(repl, h.device).to(h.dtype); return h
                else:
                    raise ValueError(v)
                st = _stats(run_patched(post, ids, mask, pos, l, fn), fts, device)
                for r, i in enumerate(bidx):
                    recs[i]["layers"][v][l] = st[r]
        del hb, hp
    return recs
