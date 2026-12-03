"""Diagnostic for the cross-checkpoint patching result on OLMo 2 1B (2026-11-25).

Observation: in the 3-shot context, where both base and post answer validly, replacing the post model's residual
stream with the base model's (any layer, last or all positions) drives the post model's valid first-token mass to ~0,
while a random direction of the same norm barely changes it. Hooks were verified exact on the OLMo 2 architecture,
so the effect is real. This script separates the candidate explanations:

  (a) residual SCALE shift: OLMo 2 normalizes sublayer outputs, not the residual stream, so a donor residual with a
      different norm changes the relative weight of every later sublayer. Test: norm-matched replacement
      h_donor * |h_recipient| / |h_donor| (per position).
  (b) readout DIRECTION shift: the post model's final norm + unembedding cannot read the base model's final residual.
      Test: the four readout crossings head_{base,post}(norm_{base,post}(h_{base,post})).
  (c) weight drift by component: relative Frobenius change of embeddings, each layer, final norm, unembedding.

Usage (CPU is enough for 1B; ~5 GB RAM in float32):
  python scripts/diag_patching.py --family olmo2_1b --post final --n 48 --device cpu
Output: results/diagnostics/patching_diag_<family>_<post>_<context>.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from common import ROOT, instances, load_config, model_name, prepare, results_dir
from p0.models import decoder_layers, final_norm, unembed
from common import family_tokenizer, load_family_model
from p0.patching import capture_all_layers, run_patched
from p0.scoring import _first_token_stats, _pad_left


def vm_n1(logits, fts):
    lp = torch.log_softmax(logits.float(), -1)
    out = []
    for r, ft in enumerate(fts):
        vm, n1, _ = _first_token_stats(lp[r], torch.tensor(ft, dtype=torch.long, device=lp.device))
        out.append((float(vm), float(n1)))
    return out


def rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().float(), b.detach().float()
    return float((a - b).norm() / (a.norm() + 1e-12))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--family", default="olmo2_1b")
    ap.add_argument("--post", default="final")
    ap.add_argument("--context", default="base")
    ap.add_argument("--n", type=int, default=48, help="number of prompts (spread across tasks)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default=None, help="default: float32 on cpu, config dtype on gpu")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config)
    dtype = args.dtype or ("float32" if args.device == "cpu" else cfg["dtype"])
    torch.manual_seed(cfg["seed"])

    tok = family_tokenizer(cfg, args.family)
    insts = instances(cfg)
    P = prepare(cfg, args.family, tok, args.context, insts)
    # round-robin over tasks so every task family is represented
    by_task = {}
    for inst, p in zip(insts, P):
        if len(inst.entities) > 1:
            by_task.setdefault(inst.task, []).append((inst, p))
    picked = []
    while len(picked) < args.n and any(by_task.values()):
        for t in sorted(by_task):
            if by_task[t] and len(picked) < args.n:
                picked.append(by_task[t].pop(0))
    prompts = [p["ds_prompt"] for _, p in picked]
    fts = [p["ft_ids"] for _, p in picked]
    print(f"[diag] {len(picked)} prompts from {len({i.task for i, _ in picked})} tasks; dtype={dtype}", flush=True)

    t0 = time.time()
    from p0.models import load_model
    attn = cfg["families"][args.family].get("attn_implementation")
    base = load_model(model_name(cfg, args.family, "base"), args.device, dtype, attn_implementation=attn)
    post = load_model(model_name(cfg, args.family, args.post), args.device, dtype, attn_implementation=attn)
    print(f"[diag] models loaded in {time.time() - t0:.0f}s", flush=True)

    # (c) weight drift
    W = {"embed": rel_diff(base.get_input_embeddings().weight, post.get_input_embeddings().weight),
         "unembed": rel_diff(unembed(base).weight, unembed(post).weight),
         "final_norm": rel_diff(final_norm(base).weight, final_norm(post).weight)}
    W["layers"] = []
    for lb, lp in zip(decoder_layers(base), decoder_layers(post)):
        num = sum(float((a.float() - b.float()).norm() ** 2) for a, b in zip(lb.parameters(), lp.parameters()))
        den = sum(float(a.float().norm() ** 2) for a in lb.parameters())
        W["layers"].append((num / den) ** 0.5)

    n_layers = len(decoder_layers(post))
    acc = {k: [] for k in ("clean_base", "clean_post", "head_post_on_base", "head_base_on_post")}
    per_layer = {k: [[] for _ in range(n_layers)] for k in
                 ("norm_ratio_last", "cos_last", "plain_last", "plain_all", "scaled_last", "scaled_all")}
    for s in range(0, len(prompts), args.batch):
        pr, ft = prompts[s:s + args.batch], fts[s:s + args.batch]
        ids, mask, pos = _pad_left(pr, tok.pad_token_id, args.device)
        hb, lb = capture_all_layers(base, ids, mask, pos)
        hp, lpst = capture_all_layers(post, ids, mask, pos)
        acc["clean_base"] += vm_n1(lb, ft)
        acc["clean_post"] += vm_n1(lpst, ft)
        L = n_layers - 1
        acc["head_post_on_base"] += vm_n1(unembed(post)(final_norm(post)(hb[L]))[:, -1, :], ft)
        acc["head_base_on_post"] += vm_n1(unembed(base)(final_norm(base)(hp[L]))[:, -1, :], ft)
        for l in range(n_layers):
            a, b = hb[l][:, -1, :].float(), hp[l][:, -1, :].float()
            per_layer["norm_ratio_last"][l] += (a.norm(dim=-1) / b.norm(dim=-1)).tolist()
            per_layer["cos_last"][l] += torch.nn.functional.cosine_similarity(a, b, dim=-1).tolist()

            def plain_last(h, l=l):
                h = h.clone(); h[:, -1, :] = hb[l][:, -1, :].to(h.dtype); return h

            def plain_all(h, l=l):
                return hb[l].to(h.dtype)

            def scaled_last(h, l=l):
                h = h.clone()
                d = hb[l][:, -1, :].float()
                h[:, -1, :] = (d * (h[:, -1, :].float().norm(dim=-1, keepdim=True) / d.norm(dim=-1, keepdim=True))).to(h.dtype)
                return h

            def scaled_all(h, l=l):
                d = hb[l].float()
                return (d * (h.float().norm(dim=-1, keepdim=True) / d.norm(dim=-1, keepdim=True).clamp_min(1e-12))).to(h.dtype)

            for name, fn in (("plain_last", plain_last), ("plain_all", plain_all),
                             ("scaled_last", scaled_last), ("scaled_all", scaled_all)):
                per_layer[name][l] += vm_n1(run_patched(post, ids, mask, pos, l, fn), ft)
        print(f"[diag] {min(s + args.batch, len(prompts))}/{len(prompts)} prompts", flush=True)

    def summ(v):
        v = np.asarray(v, float)
        return {"vm": float(v[:, 0].mean()), "log_n1": float(np.log(v[:, 1]).mean())}

    out = {"family": args.family, "post": args.post, "context": args.context, "n_prompts": len(prompts),
           "dtype": dtype, "weight_rel_change": W,
           "readout": {k: summ(v) for k, v in acc.items()},
           "per_layer": {
               "norm_ratio_base_over_post_last": [float(np.mean(x)) for x in per_layer["norm_ratio_last"]],
               "cos_base_post_last": [float(np.mean(x)) for x in per_layer["cos_last"]],
               **{k: [summ(x) for x in per_layer[k]] for k in ("plain_last", "plain_all", "scaled_last", "scaled_all")}}}
    od = results_dir(cfg) / "diagnostics"
    od.mkdir(parents=True, exist_ok=True)
    f = od / f"patching_diag_{args.family}_{args.post}_{args.context}.json"
    f.write_text(json.dumps(out, indent=1))
    r = out["readout"]
    print(f"[diag] readout valid mass: base {r['clean_base']['vm']:.3f}  post {r['clean_post']['vm']:.3f}  "
          f"post-head-on-base {r['head_post_on_base']['vm']:.3f}  base-head-on-post {r['head_base_on_post']['vm']:.3f}")
    print("[diag] layer  norm(b/p)  cos   vm: plain_last plain_all scaled_last scaled_all")
    pl = out["per_layer"]
    for l in range(n_layers):
        print(f"       {l:3d}  {pl['norm_ratio_base_over_post_last'][l]:8.3f} {pl['cos_base_post_last'][l]:6.3f}"
              f"      {pl['plain_last'][l]['vm']:.3f}     {pl['plain_all'][l]['vm']:.3f}"
              f"     {pl['scaled_last'][l]['vm']:.3f}      {pl['scaled_all'][l]['vm']:.3f}")
    print(f"[diag] weight change: embed {W['embed']:.4f} unembed {W['unembed']:.4f} final_norm {W['final_norm']:.4f} "
          f"layers {[round(x, 4) for x in W['layers']]}")
    print(f"[diag] wrote {f}")


if __name__ == "__main__":
    main()
