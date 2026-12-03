"""Server check before any multi-GPU or dose-response run (needs 2 GPUs).

1. Split placement: the same checkpoint on one GPU and split over two GPUs (split_across, host-routed transfers)
   must give the same answer log-probabilities, first-token statistics and logit-lens values.
2. Interpolation endpoints: alpha = 0 must reproduce the base checkpoint and alpha = 1 the post checkpoint exactly,
   and alpha = 0.5 must lie between them.
Writes <results_dir>/diagnostics/check_split_<family>.json; exits 1 on failure.

Usage: python scripts/check_split.py --config configs/phase1_pinned.yaml --family olmo2_1b --n 24
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from common import (family_terminators, family_tokenizer, instances, load_config, load_family_model, prepare,
                    results_dir)
from p0.models import interpolate_into, load_model
from p0.scoring import decision_states, score_sequences


def run(model, P, term, pad, device, temps):
    items = [((k, e, s), p["rendered"].prompt_ids, ids) for k, p in enumerate(P)
             for e, surf in enumerate(p["cands"]) for s, ids in enumerate(surf)]
    sc = score_sequences(model, items, term, pad, device, 4096, 64)
    ds = decision_states(model, [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P], pad, device, temps,
                         lens=True, max_tokens=4096, max_batch=16)
    return sc, ds


def diff(a, b):
    sa, da = a
    sb, db = b
    d_seq = max(abs(sa[k][0] - sb[k][0]) + abs(sa[k][1] - sb[k][1]) for k in sa)
    d_ft = max(max(abs(x - y) for x, y in zip(p["ft_logp"], q["ft_logp"])) for p, q in zip(da, db))
    d_lens = max(float(np.max(np.abs(np.log(p["lens_n1"]) - np.log(q["lens_n1"])))) for p, q in zip(da, db))
    return dict(seq_logp=d_seq, first_token_logp=d_ft, lens_logN1=d_lens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", default="olmo2_1b")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--reference", default="single", choices=("single", "split3"),
                    help="single: one GPU against two (needs the model to fit one GPU); split3: two GPUs against "
                         "three, i.e. two different placements (for models that do not fit one GPU)")
    ap.add_argument("--skip_interpolation", action="store_true")
    a = ap.parse_args()
    need = 3 if a.reference == "split3" else 2
    if torch.cuda.device_count() < need:
        sys.exit(f"needs {need} visible GPUs")
    cfg = load_config(a.config)
    fam = cfg["families"][a.family]
    tok = family_tokenizer(cfg, a.family)
    insts = instances(cfg)
    step = max(1, len(insts) // a.n)
    insts = insts[::step][: a.n]
    P = prepare(cfg, a.family, tok, "chat", insts)
    term = family_terminators(cfg, a.family, tok)
    pad, temps = tok.pad_token_id, cfg["scoring"]["temperatures"]
    rep = {"family": a.family, "n_instances": len(insts), "tol": a.tol}

    rep["reference"] = a.reference
    ref_dev = "cuda:0" if a.reference == "single" else ["cuda:0", "cuda:1", "cuda:2"]
    one = load_family_model(cfg, a.family, "base", ref_dev)
    r1 = run(one, P, term, pad, "cuda:0", temps)
    del one; torch.cuda.empty_cache()
    two = load_family_model(cfg, a.family, "base", ["cuda:0", "cuda:1"])
    r2 = run(two, P, term, pad, "cuda:0", temps)
    del two; torch.cuda.empty_cache()
    rep["split_vs_single"] = diff(r1, r2)
    if a.skip_interpolation:
        rep["ok"] = all(v <= a.tol for v in rep["split_vs_single"].values())
        od = results_dir(cfg) / "diagnostics"
        od.mkdir(parents=True, exist_ok=True)
        (od / f"check_split_{a.family}.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        sys.exit(0 if rep["ok"] else 1)

    post_key = fam["main_post"]
    attn = fam.get("attn_implementation")
    base = load_model(fam["base"], "cpu", cfg["dtype"], attn_implementation=attn)
    post = load_model(fam["post"][post_key], "cpu", cfg["dtype"], attn_implementation=attn)
    b0 = {k: v.clone() for k, v in base.named_parameters()}
    interpolate_into(base, post, 0.0)
    rep["alpha0_equals_base"] = all(torch.equal(v, b0[k]) for k, v in base.named_parameters())
    interpolate_into(base, post, 1.0)
    rep["alpha1_equals_post"] = all(torch.equal(v, w) for (k, v), (_, w) in
                                    zip(base.named_parameters(), post.named_parameters()))
    mid = load_model(fam["base"], "cpu", cfg["dtype"], attn_implementation=attn)
    interpolate_into(mid, post, 0.5)
    ok = True
    for (k, m), (_, p) in zip(mid.named_parameters(), post.named_parameters()):
        lo, hi = torch.minimum(b0[k], p).float(), torch.maximum(b0[k], p).float()
        mf = m.float()
        ok &= bool(((mf >= lo - 1e-2 * lo.abs() - 1e-6) & (mf <= hi + 1e-2 * hi.abs() + 1e-6)).all())
    rep["alpha05_between"] = ok
    rep["ok"] = (all(v <= a.tol for v in rep["split_vs_single"].values()) and rep["alpha0_equals_base"]
                 and rep["alpha1_equals_post"] and rep["alpha05_between"])
    od = results_dir(cfg) / "diagnostics"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"check_split_{a.family}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
