"""A13: top-p and top-k against min-p, temperature, and steering (preregistration/PREREG_A13_A15.md).

The A8 design (scripts/run_pareto.py) with two more truncation samplers. One family per job on one GPU: the
post-trained model first (all methods), then the base model alone (reference point). Prompt sets as A8 (select: A6
held-out tasks, test: A7 confirmation tasks, single: single-answer questions), in every context of a13.contexts.
Methods on the post-trained model's next-token distribution at the decision position:
  steer_a{a}           the registered A6 steering vector (A7 layer, the context's discovery file), scaled by a
  temp_T{T}            temperature T on the full vocabulary
  minp_m{m}_T{T}       temperature T, then keep tokens with p >= m * max p
  topp_p{p}_T{T}       temperature T, then keep the smallest set of most likely tokens whose mass reaches p
  topk_k{k}_T{T}       temperature T, then keep the k most likely tokens
Every cell stores [valid first-token mass, N1 over the valid first tokens]; truncation cells add [kept, inv], a bitmask
over the prompt's valid first tokens (bit i: ft_ids[i] kept), and whether the post-trained model's most
likely invalid token is kept. Rows also store the base and post-trained log-probabilities of the valid first tokens.
Writes results_dir/trunc/{family}__trunc.jsonl.gz and {family}__trunc_meta.json.
Usage: python scripts/run_trunc.py --config configs/robust.yaml --family olmo2_7b --device cuda:0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time

import torch

from common import (family_tokenizer, load_config, load_family_model, prepare, require_lineage, results_dir,
                    tokenizer_gate, used_ids, write_jsonl_gz)
from p0 import budget as B
from p0.scoring import _batches, _first_token_stats, _pad_left
from run_pareto import edits_add, fmt, prompt_sets


def truncate(lp: torch.Tensor, kind: str, x: float) -> torch.Tensor:
    """Boolean keep-mask [B, V] for log-probabilities lp [B, V] (already at temperature T)."""
    if kind == "minp":
        return lp >= lp.max(dim=-1, keepdim=True).values + math.log(x)
    if kind == "topk":
        kth = torch.topk(lp, min(int(x), lp.shape[-1]), dim=-1).values[:, -1:]
        return lp >= kth
    if kind == "topp":
        s, idx = torch.sort(lp, dim=-1, descending=True)
        p = torch.exp(s)
        before = torch.cumsum(p, dim=-1) - p          # mass of the strictly more likely tokens
        keep_sorted = before < x
        keep_sorted[:, 0] = True
        keep = torch.zeros_like(keep_sorted)
        keep.scatter_(1, idx, keep_sorted)
        return keep
    raise ValueError(kind)


def stats(lp: torch.Tensor, fts, keep: torch.Tensor | None = None, inv=None):
    """Per row: [valid mass, N1] (+ [kept valid indices, invalid kept] when keep is given)."""
    if keep is not None:
        lp = torch.log_softmax(torch.where(keep, lp, torch.full_like(lp, -float("inf"))), dim=-1)
    out = []
    for r, ft in enumerate(fts):
        idx = torch.tensor(ft, dtype=torch.long, device=lp.device)
        row = lp[r, idx]
        if torch.isinf(row).all():
            cell = [0.0, float("nan")]
        else:
            vm, n1, _ = _first_token_stats(lp[r], idx)
            cell = [vm, n1]
        if keep is not None:
            k = keep[r, idx]
            cell += [sum(1 << int(i) for i in torch.nonzero(k).flatten().tolist()), int(bool(keep[r, inv[r]]))]
        out.append(cell)
    return out


def top_invalid(z: torch.Tensor, fts) -> list:
    out = []
    for r, ft in enumerate(fts):
        zz = z[r].float().clone()
        zz[torch.tensor(ft, dtype=torch.long, device=zz.device)] = -float("inf")
        out.append(int(torch.argmax(zz)))
    return out


@torch.no_grad()
def run_post(model, P, layer, v, C, device, mt, mb):
    prompts, fts, pad = [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P], P[0]["pad"]
    cells = [dict() for _ in P]
    clean, lpft, inv_all = [None] * len(P), [None] * len(P), [None] * len(P)
    d = v.shape[0]
    I_d = None
    for bidx in _batches([len(p) for p in prompts], mt, mb):
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, device)
        f = [fts[i] for i in bidx]
        c = B.capture(model, ids, mask, pos, want_heads=False)
        h = c["resid"][layer].float()
        if I_d is None:
            I_d = torch.eye(d, device=h.device)
        z0 = c["logits"].float()
        inv = top_invalid(z0, f)
        lp1 = torch.log_softmax(z0, dim=-1)
        st = stats(lp1, f)
        for r, i in enumerate(bidx):
            clean[i] = st[r]
            lpft[i] = lp1[r, torch.tensor(fts[i], dtype=torch.long, device=lp1.device)].tolist()
            inv_all[i] = inv[r]
        put = lambda name, s: [cells[i].__setitem__(name, s[r]) for r, i in enumerate(bidx)]  # noqa: E731
        for T in C["temps"]:
            lp = torch.log_softmax(z0 / T, dim=-1)
            put(f"temp_T{fmt(T)}", stats(lp, f))
            for m in C["min_p"]:
                put(f"minp_m{fmt(m)}_T{fmt(T)}", stats(lp, f, truncate(lp, "minp", m), inv))
            for p in C["top_p"]:
                put(f"topp_p{fmt(p)}_T{fmt(T)}", stats(lp, f, truncate(lp, "topp", p), inv))
            for k in C["top_k"]:
                put(f"topk_k{k}_T{fmt(T)}", stats(lp, f, truncate(lp, "topk", k), inv))
        for a in C["alphas"]:
            if a == 0:
                put("steer_a0", st)
                continue
            z = B.run_edited(model, ids, mask, pos, edits_add(layer, I_d, h, a * v)).float()
            put(f"steer_a{fmt(a)}", stats(torch.log_softmax(z, dim=-1), f))
    return clean, lpft, inv_all, cells


@torch.no_grad()
def run_base(model, P, device, mt, mb):
    prompts, fts, pad = [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P], P[0]["pad"]
    st, lpft = [None] * len(P), [None] * len(P)
    for bidx in _batches([len(p) for p in prompts], mt, mb):
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, device)
        c = B.capture(model, ids, mask, pos, want_heads=False)
        lp = torch.log_softmax(c["logits"].float(), dim=-1)
        f = [fts[i] for i in bidx]
        for r, (i, s) in enumerate(zip(bidx, stats(lp, f))):
            st[i] = s
            lpft[i] = lp[r, torch.tensor(fts[i], dtype=torch.long, device=lp.device)].tolist()
    return st, lpft


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None, help="quick tests: first N prompts of each set (*_test files)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    C, bc, A7 = cfg["a13"], cfg["budget"], cfg["a7"]
    fam = a.family
    post_key = cfg["families"][fam]["main_post"]
    layer = A7["layers"][fam]["steer"]
    out_dir = results_dir(cfg) / "trunc"
    out_dir.mkdir(exist_ok=True)
    sfx = "_test" if a.limit else ""
    t0 = time.time()
    require_lineage(cfg, fam, ["base", post_key])
    tok = family_tokenizer(cfg, fam)
    sets = prompt_sets(cfg)
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    disc_root = (results_dir(cfg).parent / A7["discovery_results_dir"]) / "budget"
    work = []
    for ctx in C["contexts"]:
        disc = disc_root / f"{fam}__{post_key}__{ctx}__discovery.pt"
        if not disc.exists():
            print(f"[skip] {ctx}: no discovery file {disc}", flush=True)
            continue
        basis = torch.load(disc, weights_only=False)["basis"]
        u, mu = basis[layer]["U"][:, 0].float(), basis[layer]["mu"].float()
        v = (u @ mu) * u
        for sname, insts in sets.items():
            P = prepare(cfg, fam, tok, ctx, insts)
            for p in P:
                p["pad"] = tok.pad_token_id
            work.append((ctx, sname, insts, P, v, str(disc)))
    if not work:
        raise SystemExit("no discovery files found: check a7.discovery_results_dir")
    used = set().union(*(used_ids(w[3], []) for w in work))
    for key in ("base", post_key):
        tokenizer_gate(cfg, fam, key, tok, used, out_dir / f"{fam}__trunc_tokcheck_{key}{sfx}.json")
    post = load_family_model(cfg, fam, post_key, a.device)
    print(f"[load post] {time.time() - t0:.0f}s; layer {layer}", flush=True)
    res = {}
    for ctx, sname, insts, P, v, disc in work:
        res[(ctx, sname)] = run_post(post, P, layer, v, C, a.device, bc["max_tokens"], bc["max_batch"])
        print(f"[post] {ctx}/{sname}: {len(P)} prompts, |v| = {float(v.norm()):.3f}, {time.time() - t0:.0f}s", flush=True)
    del post
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    base = load_family_model(cfg, fam, "base", a.device)
    rows = []
    for ctx, sname, insts, P, v, disc in work:
        sb, lb = run_base(base, P, a.device, bc["max_tokens"], bc["max_batch"])
        clean, lp_post, inv, cells = res[(ctx, sname)]
        rows += [dict(uid=i.uid, task=i.task, tier=i.tier, template_id=i.template_id, set=sname, context=ctx,
                      ft_ids=P[k]["ft_ids"], base=sb[k], base_lp_ft=lb[k], post_clean=clean[k], post_lp_ft=lp_post[k],
                      top_invalid=inv[k], cells=cells[k]) for k, i in enumerate(insts)]
    write_jsonl_gz(out_dir / f"{fam}__trunc{sfx}.jsonl.gz", rows)
    meta = dict(family=fam, post=post_key, layer=layer, contexts=sorted({w[0] for w in work}),
                steer_norm={w[0]: float(w[4].norm()) for w in work}, discovery_files={w[0]: w[5] for w in work},
                n_prompts={f"{w[0]}/{w[1]}": len(w[2]) for w in work}, seconds=time.time() - t0,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    (out_dir / f"{fam}__trunc_meta{sfx}.json").write_text(json.dumps(meta, indent=1))
    print(f"[done] trunc {fam}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
