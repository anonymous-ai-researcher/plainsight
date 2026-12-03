"""A8: diversity against validity at the decision position (preregistration/PREREG_A8.md).

One family per job, post-trained model only for the interventions (the base model is loaded afterwards, alone, for the
reference point), so one 20 GB GPU suffices for the 7B and 8B models. Prompt sets (each in every context of
pareto.contexts):
  select   A6 held-out knowledge tasks (split heldout, tier 2): operating points are chosen here
  test     A7 confirmation tasks (split confirm): operating points are judged here
  single   single-answer questions (tier 0): diversity here is a cost, reported
Methods, all applied to the post-trained model's next-token distribution at the decision position:
  steer_a{a}           the registered A6 steering vector v = (u.mu)u (A7 layer, the context's own discovery file),
                       scaled by a, added to the residual
  temp_T{T}            temperature T on the full vocabulary
  minp_m{m}_T{T}       temperature T, then min-p filtering (keep tokens with p >= m * max p), renormalized
  combo_a{a}_T{T}      steering by a, then temperature T (reported)
  rand{r}_a{a}         a random direction with the norm of v, scaled by a (control)
Each cell stores [valid first-token mass, N1 over the valid first tokens], as in A6 and A7.
Writes results_dir/pareto/{family}__pareto.jsonl.gz and {family}__pareto_meta.json.
Usage: python scripts/run_pareto.py --config configs/pareto.yaml --family olmo2_7b --device cuda:0
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import torch

from common import (family_tokenizer, instances, load_config, load_family_model, prepare, require_lineage,
                    results_dir, tokenizer_gate, used_ids, write_jsonl_gz)
from p0 import budget as B
from p0.scoring import _batches, _first_token_stats, _pad_left


def fmt(x) -> str:
    return f"{float(x):g}"


def stats_from_logits(z: torch.Tensor, fts, T: float = 1.0, min_p: float | None = None):
    """[valid mass, N1] for each row of last-position logits z [B, V] after temperature T and optional min-p."""
    lp = torch.log_softmax(z.float() / T, dim=-1)
    if min_p is not None:
        keep = lp >= (lp.max(dim=-1, keepdim=True).values + torch.log(torch.tensor(min_p, device=lp.device)))
        lp = torch.log_softmax(torch.where(keep, lp, torch.full_like(lp, -float("inf"))), dim=-1)
    out = []
    for r, ft in enumerate(fts):
        idx = torch.tensor(ft, dtype=torch.long, device=lp.device)
        if torch.isinf(lp[r, idx]).all():
            out.append([0.0, float("nan")])
            continue
        vm, n1, _ = _first_token_stats(lp[r], idx)
        out.append([vm, n1])
    return out


def edits_add(layer, I_d, h, vec):
    """Replace the decision-position residual of `layer` by h + vec (h [B, d] on the model's device)."""
    return [("resid", layer, I_d, h + vec.to(h.device))]


@torch.no_grad()
def run_post(model, P, layer, v, PC, device, mt, mb, gen):
    """All cells for one prompt set in one context. Returns (clean stats, cells per prompt)."""
    prompts, fts, pad = [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P], P[0]["pad"]
    cells = [dict() for _ in P]
    clean = [None] * len(P)
    d = v.shape[0]
    R = [torch.nn.functional.normalize(torch.randn(d, generator=gen), dim=0) * v.norm() for _ in range(PC["n_random"])]
    I_d = None
    for bidx in _batches([len(p) for p in prompts], mt, mb):
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, device)
        f = [fts[i] for i in bidx]
        c = B.capture(model, ids, mask, pos, want_heads=False)
        h = c["resid"][layer].float()
        if I_d is None:
            I_d = torch.eye(d, device=h.device)
        z0 = c["logits"]
        st = stats_from_logits(z0, f)
        for r, i in enumerate(bidx):
            clean[i] = st[r]
        put = lambda name, s: [cells[i].__setitem__(name, s[r]) for r, i in enumerate(bidx)]
        for T in PC["temps"]:
            put(f"temp_T{fmt(T)}", stats_from_logits(z0, f, T))
            for m in PC["min_p"]:
                put(f"minp_m{fmt(m)}_T{fmt(T)}", stats_from_logits(z0, f, T, m))
        for a in PC["alphas"]:
            if a == 0:
                put("steer_a0", st)
                for k in range(len(R)):
                    put(f"rand{k}_a0", st)
                continue
            z = B.run_edited(model, ids, mask, pos, edits_add(layer, I_d, h, a * v))
            put(f"steer_a{fmt(a)}", stats_from_logits(z, f))
            if a in PC["combo_alphas"]:
                for T in PC["combo_temps"]:
                    put(f"combo_a{fmt(a)}_T{fmt(T)}", stats_from_logits(z, f, T))
            for k, w in enumerate(R):
                zr = B.run_edited(model, ids, mask, pos, edits_add(layer, I_d, h, a * w))
                put(f"rand{k}_a{fmt(a)}", stats_from_logits(zr, f))
    return clean, cells


@torch.no_grad()
def run_clean(model, P, device, mt, mb):
    prompts, fts, pad = [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P], P[0]["pad"]
    out = [None] * len(P)
    for bidx in _batches([len(p) for p in prompts], mt, mb):
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, device)
        c = B.capture(model, ids, mask, pos, want_heads=False)
        for r, s in zip(bidx, stats_from_logits(c["logits"], [fts[i] for i in bidx])):
            out[r] = s
    return out


def prompt_sets(cfg):
    I = instances(cfg)
    return {"select": [i for i in I if i.split == "heldout" and i.tier == 2],
            "test": [i for i in I if i.split == "confirm"],
            "single": [i for i in I if i.tier == 0]}


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()          # P0_RESERVE_MIB: claim the GPU before the weights are read
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None, help="quick tests: first N prompts of each set (*_test files)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    PC, bc, A7 = cfg["pareto"], cfg["budget"], cfg["a7"]
    fam = a.family
    post_key = cfg["families"][fam]["main_post"]
    layer = A7["layers"][fam]["steer"]
    out_dir = results_dir(cfg) / "pareto"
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
    for ctx in PC["contexts"]:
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
    used = set().union(*(used_ids(w[3], []) for w in work))
    for key in ("base", post_key):
        tokenizer_gate(cfg, fam, key, tok, used, out_dir / f"{fam}__pareto_tokcheck_{key}.json")
    gen = torch.Generator().manual_seed(cfg["seed"] + 808)
    post = load_family_model(cfg, fam, post_key, a.device)
    print(f"[load post] {time.time() - t0:.0f}s; layer {layer}", flush=True)
    res = {}
    for ctx, sname, insts, P, v, disc in work:
        res[(ctx, sname)] = run_post(post, P, layer, v, PC, a.device, bc["max_tokens"], bc["max_batch"], gen)
        print(f"[post] {ctx}/{sname}: {len(P)} prompts, |v| = {float(v.norm()):.3f}, {time.time() - t0:.0f}s", flush=True)
    del post
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    base = load_family_model(cfg, fam, "base", a.device)
    rows = []
    for ctx, sname, insts, P, v, disc in work:
        sb = run_clean(base, P, a.device, bc["max_tokens"], bc["max_batch"])
        clean, cells = res[(ctx, sname)]
        rows += [dict(uid=i.uid, task=i.task, tier=i.tier, template_id=i.template_id, set=sname, context=ctx,
                      base=sb[k], post_clean=clean[k], cells=cells[k]) for k, i in enumerate(insts)]
    write_jsonl_gz(out_dir / f"{fam}__pareto{sfx}.jsonl.gz", rows)
    meta = dict(family=fam, post=post_key, layer=layer, contexts=[w[0] for w in work][::3],
                steer_norm={w[0]: float(w[4].norm()) for w in work}, discovery_files={w[0]: w[5] for w in work},
                n_prompts={f"{w[0]}/{w[1]}": len(w[2]) for w in work}, seconds=time.time() - t0)
    (out_dir / f"{fam}__pareto_meta{sfx}.json").write_text(json.dumps(meta, indent=1))
    print(f"[done] pareto {fam}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
