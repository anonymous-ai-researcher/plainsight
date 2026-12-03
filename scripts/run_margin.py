"""A12a (exploratory; preregistration/EXPLORATORY_A12.md): what one-dimensional steering does to the margin and the order of the
valid answers. For one family, the post-trained model on the A7 confirmation tasks and the tier-1 sampling tasks in
the contexts of margin.contexts: at the decision position, the full-vocabulary rank statistics of run_rank.py
(valid_lp, valid_rank, top, inv, n_inv_above_k) for
  post            no edit
  steer_a{a}      the registered A6 vector v = (u.mu)u at the A7 layer, scaled by a, added to the residual
  rand{k}_a{a}    a random direction of the same norm, scaled by a (k < margin.n_random)
for a in margin.alphas (which contain every A8 operating point). The base model is not loaded: its rows come from
A10 (results_rank), run on the same GPUs.
Writes results_dir/margin/{family}__steer.jsonl.gz and {family}__steer_meta.json.
Usage: python scripts/run_margin.py --config configs/margin.yaml --family olmo2_7b --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from common import (family_tokenizer, load_config, load_family_model, prepare, require_lineage, results_dir,
                    tokenizer_gate, used_ids, write_jsonl_gz)
from p0 import budget as B
from p0.scoring import _batches, _pad_left
from run_pareto import edits_add, fmt
from run_rank import prompt_sets, rank_stats


@torch.no_grad()
def margin_cells(model, prompts, fts, pad, layer, v, alphas, n_random, device, mt, mb, gen):
    """Per prompt, a dict cell name -> rank statistics."""
    cells = [dict() for _ in prompts]
    d = v.shape[0]
    R = [torch.nn.functional.normalize(torch.randn(d, generator=gen), dim=0) * v.norm() for _ in range(n_random)]
    I_d = None

    def put(name, z, bidx):
        lp = torch.log_softmax(z.float(), dim=-1)
        for r, i in enumerate(bidx):
            cells[i][name] = rank_stats(lp[r], fts[i])

    for bidx in _batches([len(p) for p in prompts], mt, mb):
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, device)
        c = B.capture(model, ids, mask, pos, want_heads=False)
        h = c["resid"][layer].float()
        if I_d is None:
            I_d = torch.eye(d, device=h.device)
        put("post", c["logits"], bidx)
        for a in alphas:
            put(f"steer_a{fmt(a)}", B.run_edited(model, ids, mask, pos, edits_add(layer, I_d, h, a * v)), bidx)
            for k, w in enumerate(R):
                put(f"rand{k}_a{fmt(a)}", B.run_edited(model, ids, mask, pos, edits_add(layer, I_d, h, a * w)), bidx)
    return cells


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
    MC, bc, A7 = cfg["margin"], cfg["budget"], cfg["a7"]
    fam = a.family
    post_key = cfg["families"][fam]["main_post"]
    layer = A7["layers"][fam]["steer"]
    out_dir = results_dir(cfg) / "margin"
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
    for ctx in MC["contexts"]:
        disc = disc_root / f"{fam}__{post_key}__{ctx}__discovery.pt"
        basis = torch.load(disc, weights_only=False)["basis"]
        u, mu = basis[layer]["U"][:, 0].float(), basis[layer]["mu"].float()
        v = (u @ mu) * u
        for sname, insts in sets.items():
            work.append((ctx, sname, insts, prepare(cfg, fam, tok, ctx, insts), v, str(disc)))
    used = set().union(*(used_ids(w[3], []) for w in work))
    tokenizer_gate(cfg, fam, post_key, tok, used, out_dir / f"{fam}__margin_tokcheck_{post_key}.json")
    gen = torch.Generator().manual_seed(cfg["seed"] + 1212)
    model = load_family_model(cfg, fam, post_key, a.device)
    print(f"[load] {fam}/{post_key}: {time.time() - t0:.0f}s; layer {layer}", flush=True)
    rows = []
    for ctx, sname, insts, P, v, disc in work:
        cells = margin_cells(model, [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P], tok.pad_token_id, layer, v,
                             MC["alphas"], MC["n_random"], a.device, bc["max_tokens"], bc["max_batch"], gen)
        rows += [dict(uid=x.uid, task=x.task, tier=x.tier, template_id=x.template_id, set=sname, context=ctx,
                      ft_ids=P[k]["ft_ids"], cells=cells[k]) for k, x in enumerate(insts)]
        print(f"[{ctx}/{sname}] {len(P)} prompts, |v| = {float(v.norm()):.4f}, {time.time() - t0:.0f}s", flush=True)
    write_jsonl_gz(out_dir / f"{fam}__steer{sfx}.jsonl.gz", rows)
    (out_dir / f"{fam}__steer_meta{sfx}.json").write_text(json.dumps(
        dict(family=fam, post=post_key, layer=layer, alphas=MC["alphas"], n_random=MC["n_random"],
             steer_norm={w[0]: float(w[4].norm()) for w in work}, discovery_files={w[0]: w[5] for w in work},
             n_rows=len(rows), seconds=time.time() - t0), indent=1))
    print(f"[done] margin {fam}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
