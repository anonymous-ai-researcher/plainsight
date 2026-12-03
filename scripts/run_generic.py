"""A14: a steering direction learned on generic text, against the registered A6 direction (preregistration/PREREG_A13_A15.md).

One family per job on one GPU, completion format, at the A7 steering layer L:
  1. base model: residual at L at the last token of every generic prompt (a14.passages, cut at a14.cut_points of
     their words), and the reference statistics of the A8 prompt sets; then the base model is released;
  2. post-trained model: the same generic residuals; v_g = (u_g . mu_g) u_g from the base-minus-post differences
     (p0.budget.difference_basis, as A6), rescaled to the norm of the registered vector v; then, on the A8 prompt sets
     (select, test, single), steering by a * v, by a * v_g, and by a * w for a14.n_random random directions w of the
     norm of v.
Cells store [valid first-token mass, N1 over the valid first tokens]: steer_a{a}, gen_a{a}, rand{k}_a{a}.
Writes results_dir/generic/{family}__generic.jsonl.gz and {family}__generic_meta.json (cosines, norms, null).
Usage: python scripts/run_generic.py --config configs/robust.yaml --family olmo2_7b --device cuda:0
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import (ROOT, family_tokenizer, load_config, load_family_model, prepare, require_lineage, results_dir,
                    tokenizer_gate, used_ids, write_jsonl_gz)
from p0 import budget as B
from p0.scoring import _batches, _pad_left
from run_pareto import edits_add, fmt, prompt_sets, stats_from_logits


def read_passages(path: Path):
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def generic_prompts(tok, passages, cut_points):
    """Token ids of every passage cut after the given fraction of its words (completion-format tokenization)."""
    out = []
    for i, text in enumerate(passages):
        w = text.split()
        for c in cut_points:
            n = max(1, int(round(c * len(w))))
            out.append(dict(pid=i, cut=c, ids=tok(" ".join(w[:n]), add_special_tokens=True)["input_ids"]))
    return out


@torch.no_grad()
def residuals(model, prompts, layer, pad, device, mt, mb):
    H = [None] * len(prompts)
    for bidx in _batches([len(p) for p in prompts], mt, mb):
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, device)
        c = B.capture(model, ids, mask, pos, want_heads=False)
        for r, i in enumerate(bidx):
            H[i] = c["resid"][layer][r].float().cpu()
    return torch.stack(H)


@torch.no_grad()
def clean_stats(model, P, device, mt, mb):
    prompts, fts, pad = [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P], P[0]["pad"]
    out = [None] * len(P)
    for bidx in _batches([len(p) for p in prompts], mt, mb):
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, device)
        c = B.capture(model, ids, mask, pos, want_heads=False)
        for r, s in zip(bidx, stats_from_logits(c["logits"], [fts[i] for i in bidx])):
            out[r] = s
    return out


@torch.no_grad()
def run_steer(model, P, layer, dirs, alphas, device, mt, mb):
    """dirs: name -> vector [d]. Cells '{name}_a{a}'."""
    prompts, fts, pad = [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P], P[0]["pad"]
    cells = [dict() for _ in P]
    clean = [None] * len(P)
    I_d = None
    for bidx in _batches([len(p) for p in prompts], mt, mb):
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, device)
        f = [fts[i] for i in bidx]
        c = B.capture(model, ids, mask, pos, want_heads=False)
        h = c["resid"][layer].float()
        if I_d is None:
            I_d = torch.eye(h.shape[1], device=h.device)
        st = stats_from_logits(c["logits"], f)
        for r, i in enumerate(bidx):
            clean[i] = st[r]
        put = lambda name, s: [cells[i].__setitem__(name, s[r]) for r, i in enumerate(bidx)]  # noqa: E731
        for a in alphas:
            for name, vec in dirs.items():
                if a == 0:
                    put(f"{name}_a0", st)
                    continue
                z = B.run_edited(model, ids, mask, pos, edits_add(layer, I_d, h, a * vec))
                put(f"{name}_a{fmt(a)}", stats_from_logits(z, f))
    return clean, cells


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None, help="quick tests: first N prompts of each set and passages")
    a = ap.parse_args()
    cfg = load_config(a.config)
    C, bc, A7 = cfg["a14"], cfg["budget"], cfg["a7"]
    fam = a.family
    post_key = cfg["families"][fam]["main_post"]
    layer = A7["layers"][fam]["steer"]
    ctx = "base"
    out_dir = results_dir(cfg) / "generic"
    out_dir.mkdir(exist_ok=True)
    sfx = "_test" if a.limit else ""
    t0 = time.time()
    require_lineage(cfg, fam, ["base", post_key])
    tok = family_tokenizer(cfg, fam)
    pad = tok.pad_token_id
    passages = read_passages(ROOT / C["passages"])
    sets = prompt_sets(cfg)
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
        passages = passages[: max(8, a.limit)]
    G = generic_prompts(tok, passages, C["cut_points"])
    disc = (results_dir(cfg).parent / A7["discovery_results_dir"]) / "budget" / f"{fam}__{post_key}__{ctx}__discovery.pt"
    basis = torch.load(disc, weights_only=False)["basis"]
    u, mu = basis[layer]["U"][:, 0].float(), basis[layer]["mu"].float()
    v = (u @ mu) * u
    PS = {}
    for sname, insts in sets.items():
        P = prepare(cfg, fam, tok, ctx, insts)
        for p in P:
            p["pad"] = pad
        PS[sname] = (insts, P)
    used = set().union(*(used_ids(P, []) for _, P in PS.values()))
    used |= {i for g in G for i in g["ids"]}
    for key in ("base", post_key):
        tokenizer_gate(cfg, fam, key, tok, used, out_dir / f"{fam}__generic_tokcheck_{key}{sfx}.json")
    gp = [g["ids"] for g in G]

    base = load_family_model(cfg, fam, "base", a.device)
    Hb = residuals(base, gp, layer, pad, a.device, bc["max_tokens"], bc["max_batch"])
    sb = {s: clean_stats(base, P, a.device, bc["max_tokens"], bc["max_batch"]) for s, (_, P) in PS.items()}
    print(f"[base] {len(gp)} generic prompts, reference sets done, {time.time() - t0:.0f}s", flush=True)
    del base
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    post = load_family_model(cfg, fam, post_key, a.device)
    Hp = residuals(post, gp, layer, pad, a.device, bc["max_tokens"], bc["max_batch"])
    U_g, mu_g = B.difference_basis(Hb - Hp, 1)
    u_g = U_g[:, 0]
    v_g_raw = (u_g @ mu_g) * u_g
    v_g = v_g_raw * (v.norm() / v_g_raw.norm())
    cos = float(torch.nn.functional.cosine_similarity(v, v_g, dim=0))
    gen = torch.Generator().manual_seed(cfg["seed"] + 1414)
    d = v.shape[0]
    W = torch.nn.functional.normalize(torch.randn(C["n_null"], d, generator=gen), dim=1)
    null = (W @ (v / v.norm())).abs().numpy()
    R = [torch.nn.functional.normalize(torch.randn(d, generator=gen), dim=0) * v.norm() for _ in range(C["n_random"])]
    dirs = {"steer": v, "gen": v_g, **{f"rand{k}": w for k, w in enumerate(R)}}
    rows = []
    for sname, (insts, P) in PS.items():
        clean, cells = run_steer(post, P, layer, dirs, C["alphas"], a.device, bc["max_tokens"], bc["max_batch"])
        rows += [dict(uid=i.uid, task=i.task, tier=i.tier, template_id=i.template_id, set=sname, context=ctx,
                      base=sb[sname][k], post_clean=clean[k], cells=cells[k]) for k, i in enumerate(insts)]
        print(f"[post] {sname}: {len(P)} prompts, {time.time() - t0:.0f}s", flush=True)
    write_jsonl_gz(out_dir / f"{fam}__generic{sfx}.jsonl.gz", rows)
    meta = dict(family=fam, post=post_key, layer=layer, discovery_file=str(disc), n_passages=len(passages),
                n_generic_prompts=len(gp), cut_points=C["cut_points"],
                norm_v=float(v.norm()), norm_v_g_raw=float(v_g_raw.norm()), cos_v_vg=cos,
                cos_null_q99=float(np.quantile(null, 0.99)), cos_null_mean=float(null.mean()),
                mu_g_along_v=float(mu_g @ (v / v.norm())), mu_g_norm=float(mu_g.norm()),
                seconds=time.time() - t0,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    (out_dir / f"{fam}__generic_meta{sfx}.json").write_text(json.dumps(meta, indent=1))
    torch.save(dict(v=v, v_g=v_g, v_g_raw=v_g_raw, mu_g=mu_g), out_dir / f"{fam}__generic_dirs{sfx}.pt")
    print(f"[done] generic {fam}: cos(v, v_g) = {cos:+.3f} (null q99 {meta['cos_null_q99']:.3f}), "
          f"|v_g|/|v| = {meta['norm_v_g_raw'] / meta['norm_v']:.2f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
