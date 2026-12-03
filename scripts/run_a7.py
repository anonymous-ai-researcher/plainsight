"""A7: confirmation of the bounded steering effect and of the single-layer patch on 28 new tasks (preregistration/PREREG_A7.md).

One family per job, completion format, the confirmation tasks (split "confirm", 20 templates each), decision position.
Each family has two cells fixed in advance (config a7.layers):
  steer  the registered A6 steering vector at the registered layer: (u.mu)u with u the top direction and mu the mean
         base-minus-post difference of the registered A6 discovery file (results_phase1/budget), added to the
         post-trained residual; control: 10 random directions with the same norm
  a4     the base residual replaces the post-trained residual at the registered A4 layer (the A4 "last" patch);
         controls: 10 random directions with the norm of (base - post) added to the post residual (per prompt), and
         the base residual of the same template of the next task (another task's donor)
Writes results_dir/a7/{family}__a7.jsonl.gz (one row per prompt) and {family}__a7_meta.json.
Usage: python scripts/run_a7.py --config configs/a7.yaml --family olmo2_7b --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from common import (family_tokenizer, instances, load_config, load_family_model, prepare, require_lineage,
                    results_dir, tokenizer_gate, used_ids, write_jsonl_gz)
from run_h2bc import Runner, unit


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()          # P0_RESERVE_MIB: claim the GPU before the weights are read
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base_device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="quick tests: first N prompts (writes *_test files)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    A7, bc = cfg["a7"], cfg["budget"]
    fam = a.family
    post_key = cfg["families"][fam]["main_post"]
    L_s, L_p = A7["layers"][fam]["steer"], A7["layers"][fam]["a4"]
    n_rand = int(A7["n_random"])
    out_dir = results_dir(cfg) / "a7"
    out_dir.mkdir(exist_ok=True)
    sfx = "_test" if a.limit else ""
    t0 = time.time()
    require_lineage(cfg, fam, ["base", post_key])
    insts = [i for i in instances(cfg) if i.split == "confirm"]
    tasks = sorted({i.task for i in insts})
    by_key = {(i.task, i.template_id): k for k, i in enumerate(insts)}
    partner = [by_key[(tasks[(tasks.index(i.task) + 1) % len(tasks)], i.template_id)] for i in insts]
    if a.limit:
        insts, partner = insts[:a.limit], [p % a.limit for p in partner[:a.limit]]
    tok = family_tokenizer(cfg, fam)
    P = prepare(cfg, fam, tok, "base", insts)
    used = used_ids(P, [])
    for key in ("base", post_key):
        tokenizer_gate(cfg, fam, key, tok, used, out_dir / f"{fam}__a7_tokcheck_{key}.json")
    disc = results_dir_of(cfg, A7["discovery_results_dir"]) / "budget" / f"{fam}__{post_key}__base__discovery.pt"
    basis = torch.load(disc, weights_only=False)["basis"]
    u, mu = basis[L_s]["U"][:, 0].float(), basis[L_s]["mu"].float()
    v = (u @ mu) * u
    base_device = a.base_device or a.device
    base = load_family_model(cfg, fam, "base", base_device)
    post = load_family_model(cfg, fam, post_key, a.device)
    print(f"[load] {time.time() - t0:.0f}s; steer layer {L_s} (|v| = {float(v.norm()):.3f}), a4 layer {L_p}", flush=True)
    prompts, fts, pad = [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P], tok.pad_token_id
    Rp = Runner(post, prompts, fts, pad, a.device, bc["max_tokens"], bc["max_batch"])
    Rb = Runner(base, prompts, fts, pad, base_device, bc["max_tokens"], bc["max_batch"])
    hp, sp, _ = Rp.capture()
    hb, sb, _ = Rb.capture()
    d = hp[0].shape[-1]
    I_d = torch.eye(d)
    gen = torch.Generator().manual_seed(cfg["seed"] + 707)
    cells = {i: {} for i in range(len(insts))}

    def put(name, res):
        for i, st in res.items():
            cells[i][name] = st

    def add(l, vec_of):
        return lambda bidx: [("resid", l, I_d, torch.stack([hp[i][l] + vec_of(i) for i in bidx]))]

    put("steer", Rp.run(add(L_s, lambda i: v)))
    for r in range(n_rand):
        w = unit(torch.randn(d, generator=gen)) * v.norm()
        put(f"steer_rand{r}", Rp.run(add(L_s, lambda i, w=w: w)))
    put("a4", Rp.run(lambda bidx: [("resid", L_p, I_d, torch.stack([hb[i][L_p] for i in bidx]))]))
    put("a4_cross", Rp.run(lambda bidx: [("resid", L_p, I_d, torch.stack([hb[partner[i]][L_p] for i in bidx]))]))
    for r in range(n_rand):
        W = [unit(torch.randn(d, generator=gen)) for _ in insts]
        put(f"a4_rand{r}", Rp.run(add(L_p, lambda i, W=W: W[i] * (hb[i][L_p] - hp[i][L_p]).norm())))
    rows = [dict(uid=insts[i].uid, task=insts[i].task, template_id=insts[i].template_id, base=sb[i], post_clean=sp[i],
                 cells=cells[i]) for i in range(len(insts))]
    write_jsonl_gz(out_dir / f"{fam}__a7{sfx}.jsonl.gz", rows)
    meta = dict(family=fam, post=post_key, steer_layer=L_s, a4_layer=L_p, steer_norm=float(v.norm()),
                discovery_file=str(disc), n_prompts=len(insts), n_tasks=len({i.task for i in insts}),
                seconds=time.time() - t0)
    (out_dir / f"{fam}__a7_meta{sfx}.json").write_text(json.dumps(meta, indent=1))
    print(f"[done] a7 {fam}: {len(insts)} prompts, {time.time() - t0:.0f}s", flush=True)


def results_dir_of(cfg, name):
    from common import ROOT
    return ROOT / name


if __name__ == "__main__":
    main()
