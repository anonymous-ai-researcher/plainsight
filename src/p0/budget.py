"""Bounded-budget patching (phase 2, amendment A6): interventions at the decision position that copy a bounded amount
of the base model's state into the post-trained model, and the readout-scale intervention of H1.

Edits, all at the decision position (index -1 after left padding) of the post-trained model:
  resid(l, P, target)   residual stream after decoder layer l:  h <- h + P (target - h)   (P: k-dim projector);
                        with target = h + mu this is the base-free steering variant h <- h + P mu
  heads(l, S, c)        attention heads S of layer l: the o_proj output (the sum of per-head contributions
                        W_O[:, h] z_h) gets  sum_{h in S} (c_h - W_O,post[:, h] z_h,post), c_h = the base model's
                        contribution of head h (computed with the base model's W_O)
  mlp(l, v)             MLP output of layer l replaced by v (for post-norm architectures such as OLMo 2 this is the
                        MLP output before the layer's output norm, as for the heads)
  neurons(idx, a)       inputs of the last layer's down projection at indices idx replaced by a (entropy neurons)
  norm_scale(r)         final norm output multiplied by rms(x_post) / r with r = rms(x_base): the final normalisation
                        uses the base model's scale (H1, total effect through the final norm)
Components are identified by tuples ("head", layer, h) and ("mlp", layer).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .models import decoder_layers, final_norm, layer_output_tensor, readout, replace_layer_output, unembed
from .patching import _device_guard, safe_to
from .scoring import _forward_last_k


# ----------------------------------------------------------------------------------------------- model structure
def attn_out_proj(layer) -> torch.nn.Module:
    a = layer.self_attn
    return a.o_proj


def n_heads(model) -> Tuple[int, int]:
    c = model.config
    H = c.num_attention_heads
    hd = getattr(c, "head_dim", None) or c.hidden_size // H
    return H, hd


def mlp_module(layer) -> torch.nn.Module:
    return layer.mlp


def down_proj(model) -> torch.nn.Module:
    return decoder_layers(model)[-1].mlp.down_proj


def all_components(model) -> List[tuple]:
    L = len(decoder_layers(model))
    H, _ = n_heads(model)
    return [("head", l, h) for l in range(L) for h in range(H)] + [("mlp", l) for l in range(L)]


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.sqrt(x.float().pow(2).mean(-1) + eps)


def _norm_eps(m) -> float:
    for k in ("variance_epsilon", "eps", "epsilon"):
        if hasattr(m, k):
            return float(getattr(m, k))
    return 1e-6


# ----------------------------------------------------------------------------------------------- capture
@torch.no_grad()
def capture(model, ids, mask, pos, want_heads: bool = True) -> dict:
    """One forward pass; returns decision-position tensors (float32, on the model's output device):
    resid [L, B, d] (after each layer), z [L, B, H*hd] (o_proj input), mlp [L, B, d], down_in [B, ffn] (last layer),
    final_rms [B], logits [B, V]."""
    layers = decoder_layers(model)
    L = len(layers)
    st: Dict[str, Dict[int, torch.Tensor]] = {"resid": {}, "z": {}, "mlp": {}}
    hs = []

    def mk_resid(l):
        def hook(_m, _i, out):
            st["resid"][l] = layer_output_tensor(out)[:, -1, :].detach().float()
        return hook

    def mk_z(l):
        def hook(_m, args):
            st["z"][l] = args[0][:, -1, :].detach().float()
        return hook

    def mk_mlp(l):
        def hook(_m, _i, out):
            st["mlp"][l] = layer_output_tensor(out)[:, -1, :].detach().float()
        return hook

    def down_hook(_m, args):
        st["down_in"] = args[0][:, -1, :].detach().float()

    fn = final_norm(model)
    eps = _norm_eps(fn)

    def norm_hook(_m, args):
        st["final_rms"] = _rms(args[0][:, -1, :], eps)

    for l, layer in enumerate(layers):
        hs.append(layer.register_forward_hook(mk_resid(l)))
        if want_heads:
            hs.append(attn_out_proj(layer).register_forward_pre_hook(mk_z(l)))
            hs.append(mlp_module(layer).register_forward_hook(mk_mlp(l)))
    hs.append(down_proj(model).register_forward_pre_hook(down_hook))
    hs.append(fn.register_forward_pre_hook(norm_hook))
    try:
        with _device_guard(model):
            logits = _forward_last_k(model, ids, mask, pos, 1)[:, -1, :].float()
    finally:
        for h in hs:
            h.remove()
    dev = logits.device
    out = dict(resid=torch.stack([safe_to(st["resid"][l], dev) for l in range(L)]),
               down_in=safe_to(st["down_in"], dev), final_rms=safe_to(st["final_rms"], dev), logits=logits)
    if want_heads:
        out["z"] = torch.stack([safe_to(st["z"][l], dev) for l in range(L)])
        out["mlp"] = torch.stack([safe_to(st["mlp"][l], dev) for l in range(L)])
    return out


@torch.no_grad()
def head_contributions(model, z: torch.Tensor, layer: int, heads: Sequence[int]) -> torch.Tensor:
    """Per-head contributions W_O[:, h] z_h of the given heads at one layer: [B, len(heads), d] (float32).
    z: [B, H*hd] o_proj input at the decision position. A bias of o_proj, if any, is not attributed to heads."""
    W = attn_out_proj(decoder_layers(model)[layer]).weight          # [d, H*hd]
    H, hd = n_heads(model)
    zz = safe_to(z, W.device).float().view(z.shape[0], H, hd)
    outs = []
    for h in heads:
        outs.append(zz[:, h, :] @ W[:, h * hd:(h + 1) * hd].float().T)
    return torch.stack(outs, dim=1)


# ----------------------------------------------------------------------------------------------- edited forward
@torch.no_grad()
def run_edited(model, ids, mask, pos, edits: List[tuple]) -> torch.Tensor:
    """Forward pass of the post-trained model with decision-position edits; returns last-position logits [B, V].
    edits: list of
      ("resid", l, P, target)       P [d, d] projector (float32), target [B, d]
      ("heads", l, heads, c_base)   c_base [B, len(heads), d]
      ("mlp", l, v)                 v [B, d]
      ("neurons", idx, a)           idx LongTensor [n], a [B, n]
      ("norm_scale", r_base)        r_base [B]
    """
    layers = decoder_layers(model)
    H, hd = n_heads(model)
    hooks = []
    per_resid: Dict[int, list] = {}
    per_heads: Dict[int, list] = {}
    per_mlp: Dict[int, torch.Tensor] = {}
    neurons, norm_r = None, None
    for e in edits:
        if e[0] == "resid":
            per_resid.setdefault(e[1], []).append((e[2], e[3]))
        elif e[0] == "heads":
            per_heads.setdefault(e[1], []).append((list(e[2]), e[3]))
        elif e[0] == "mlp":
            per_mlp[e[1]] = e[2]
        elif e[0] == "neurons":
            neurons = (e[1], e[2])
        elif e[0] == "norm_scale":
            norm_r = e[1]
        else:
            raise ValueError(e[0])

    for l, items in per_resid.items():
        def hook(_m, _i, out, items=items):
            h = layer_output_tensor(out)
            x = h[:, -1, :].float()
            for P, target in items:
                P = safe_to(P, x.device); t = safe_to(target, x.device)
                x = x + (t - x) @ P
            h = h.clone(); h[:, -1, :] = x.to(h.dtype)
            return replace_layer_output(out, h)
        hooks.append(layers[l].register_forward_hook(hook))

    for l, items in per_heads.items():
        proj = attn_out_proj(layers[l])

        def hook(m, args, out, items=items):
            z = args[0][:, -1, :].float().view(args[0].shape[0], H, hd)
            W = m.weight.float()
            delta = torch.zeros(out.shape[0], out.shape[-1], device=out.device, dtype=torch.float32)
            for heads, cb in items:
                cb = safe_to(cb, out.device)
                for j, h in enumerate(heads):
                    own = z[:, h, :] @ W[:, h * hd:(h + 1) * hd].T
                    delta = delta + cb[:, j, :] - own
            out = out.clone(); out[:, -1, :] = (out[:, -1, :].float() + delta).to(out.dtype)
            return out
        hooks.append(proj.register_forward_hook(hook))

    for l, v in per_mlp.items():
        def hook(_m, _i, out, v=v):
            o = layer_output_tensor(out)
            o = o.clone(); o[:, -1, :] = safe_to(v, o.device).to(o.dtype)
            return replace_layer_output(out, o)
        hooks.append(mlp_module(layers[l]).register_forward_hook(hook))

    if neurons is not None:
        idx, a = neurons

        def nhook(_m, args):
            x = args[0].clone()
            ii = safe_to(idx, x.device)
            x[:, -1, ii] = safe_to(a, x.device).to(x.dtype)
            return (x,) + tuple(args[1:])
        hooks.append(down_proj(model).register_forward_pre_hook(nhook))

    if norm_r is not None:
        fn = final_norm(model)
        eps = _norm_eps(fn)

        def fhook(_m, args, out):
            r_post = _rms(args[0][:, -1, :], eps)
            scale = (r_post / safe_to(norm_r, r_post.device)).to(out.dtype)
            out = out.clone(); out[:, -1, :] = out[:, -1, :] * scale[:, None]
            return out
        hooks.append(fn.register_forward_hook(fhook))
    try:
        with _device_guard(model):
            logits = _forward_last_k(model, ids, mask, pos, 1)[:, -1, :].float()
    finally:
        for h in hooks:
            h.remove()
    return logits


# ----------------------------------------------------------------------------------------------- directions
def difference_basis(delta: torch.Tensor, k_max: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """delta [n, d] = base - post residuals at one layer (discovery prompts). Returns the top-k_max right singular
    vectors of the uncentred matrix [d, k_max] (so that the mean difference is represented) and the mean [d]."""
    d = delta.double()
    _, _, Vh = torch.linalg.svd(d, full_matrices=False)
    k = min(k_max, Vh.shape[0])
    return Vh[:k].T.float().contiguous(), d.mean(0).float()


def projector(U: torch.Tensor) -> torch.Tensor:
    return (U @ U.T).float()


def random_basis(d: int, k: int, gen: torch.Generator) -> torch.Tensor:
    """Haar-random orthonormal basis of a k-dim subspace of R^d."""
    A = torch.randn(d, k, generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R))[None, :]
    return Q.float()


# ----------------------------------------------------------------------------------------------- entropy neurons
@torch.no_grad()
def entropy_neurons(model, n: int = 10, var_quantile: float = 0.10) -> dict:
    """Entropy-neuron candidates of the last MLP layer (Stolfo et al.): among neurons whose output direction, passed
    through the final norm weight and the unembedding, has a logit variance over the vocabulary in the lowest
    var_quantile, the n with the largest output-weight norm. LogitVar of a unit vector v is computed exactly as
    v^T C v - (m . v)^2 with C = W_U^T W_U / V and m = mean row of W_U, without forming the vocabulary-size logits."""
    Wd = down_proj(model).weight.float()                          # [d, ffn]
    WU = unembed(model).weight.float()                            # [V, d]
    g = getattr(final_norm(model), "weight", None)
    g = g.float() if g is not None else torch.ones(Wd.shape[0], device=Wd.device)
    dev = WU.device
    C = (WU.T @ WU) / WU.shape[0]
    mvec = WU.mean(0)
    norms = Wd.norm(dim=0)
    V = (safe_to(g, dev)[:, None] * safe_to(Wd, dev))
    V = V / V.norm(dim=0, keepdim=True).clamp_min(1e-12)
    lv = ((C @ V) * V).sum(0) - (mvec @ V) ** 2
    lv, norms = lv.cpu(), norms.cpu()
    thr = torch.quantile(lv, var_quantile)
    cand = torch.nonzero(lv <= thr).flatten()
    order = cand[torch.argsort(norms[cand], descending=True)][:n]
    return dict(idx=order.tolist(), norm=norms[order].tolist(), logit_var=lv[order].tolist(),
                norm_median=float(norms.median()), logit_var_median=float(lv.median()))


# ----------------------------------------------------------------------------------------------- readout swap
@torch.no_grad()
def readout_swap(base, post, h_base_last: torch.Tensor, h_post_last: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Logits of the post residual read by the base readout, and of the base residual read by the post readout
    (final norm, unembedding). Diagnostic only: shows whether the collapse sits in the readout weights."""
    dev_b = next(unembed(base).parameters()).device
    dev_p = next(unembed(post).parameters()).device
    pb = readout(base, safe_to(h_post_last, dev_b)[:, None, :])[:, -1, :]
    bp = readout(post, safe_to(h_base_last, dev_p)[:, None, :])[:, -1, :]
    return pb.float(), bp.float()
