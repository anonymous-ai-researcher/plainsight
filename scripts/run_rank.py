"""A10: where the valid answers sit in the full next-token ranking at the decision position (preregistration/PREREG_A10.md).

For one family and one checkpoint (base or the main post-trained one), a forward pass over every prompt of the
A7 confirmation tasks (split confirm, tier 2) and the tier-1 sampling tasks (split phase0, tier 1), in each context of
rank.contexts. Per prompt, from the full-vocabulary log-probabilities at the decision position, it stores:
  valid_lp   log-probability of every valid first token (order of ft_ids)
  valid_rank rank of every valid first token in the full vocabulary (0 = most likely; ties broken by token id)
  top        [token id, log-probability] of the most likely token, and whether it is valid
  inv        [token id, log-probability, rank] of the most likely invalid token
  n_inv_above_k  number of invalid tokens ranked above the k-th most likely valid first token, k = 1..K (K = 20)
No intervention; the model is not modified. One job per (family, checkpoint); a family given several GPUs is split.
Writes results_dir/rank/{family}__{model}.jsonl.gz and {family}__{model}__rank_meta.json.
Usage: python scripts/run_rank.py --config configs/rank.yaml --family olmo2_7b --model base --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from common import (family_devices, family_tokenizer, instances, load_config, load_family_model, prepare,
                    require_lineage, results_dir, tokenizer_gate, used_ids, write_jsonl_gz)
from p0.patching import _device_guard
from p0.scoring import _batches, _forward_last_k, _pad_left

K = 20


@torch.no_grad()
def rank_stats(lp: torch.Tensor, ft: list) -> dict:
    """lp: [V] full-vocabulary log-probabilities at the decision position; ft: valid first-token ids."""
    V = lp.shape[0]
    idx = torch.tensor(ft, dtype=torch.long, device=lp.device)
    vl = lp[idx]
    # rank = number of tokens strictly more likely (ties by id: count equal-probability tokens with a smaller id)
    order = torch.argsort(-lp, stable=True)
    rank = torch.empty(V, dtype=torch.long, device=lp.device)
    rank[order] = torch.arange(V, device=lp.device)
    valid_mask = torch.zeros(V, dtype=torch.bool, device=lp.device)
    valid_mask[idx] = True
    inv_lp = lp.masked_fill(valid_mask, -float("inf"))
    j = int(torch.argmax(inv_lp))
    vr = rank[idx]
    srt = torch.sort(vr).values
    # invalid tokens above the k-th most likely valid token = its rank minus the (k-1) valid tokens above it
    n_inv = [int(srt[k] - k) for k in range(min(K, len(ft)))]
    t = int(order[0])
    return {"valid_lp": [float(x) for x in vl], "valid_rank": [int(x) for x in vr],
            "top": [t, float(lp[t]), bool(valid_mask[t])], "inv": [j, float(lp[j]), int(rank[j])],
            "n_inv_above_k": n_inv}


def prompt_sets(cfg):
    I = instances(cfg)
    return {"confirm": [i for i in I if i.split == "confirm"],
            "tier1": [i for i in I if i.split == "phase0" and i.tier == 1]}


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--model", required=True, help="base or the family's main post-trained key")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_gpus", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="quick tests: first N prompts per set (*_test files)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    RC, bc = cfg["rank"], cfg["budget"]
    fam = a.family
    fc = cfg["families"][fam]
    key = fc["main_post"] if a.model == "post" else a.model
    out_dir = results_dir(cfg) / "rank"
    out_dir.mkdir(exist_ok=True)
    sfx = "_test" if a.limit else ""
    t0 = time.time()
    require_lineage(cfg, fam, ["base", key])
    tok = family_tokenizer(cfg, fam)
    sets = prompt_sets(cfg)
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    work = []
    for ctx in RC["contexts"]:
        for sname, insts in sets.items():
            work.append((ctx, sname, insts, prepare(cfg, fam, tok, ctx, insts)))
    used = set().union(*(used_ids(w[3], []) for w in work))
    tokenizer_gate(cfg, fam, key, tok, used, out_dir / f"{fam}__{key}__rank_tokcheck.json")
    devices = family_devices(a.device, a.n_gpus or fc.get("gpus", 1))
    model = load_family_model(cfg, fam, key, devices)
    dev0 = devices if isinstance(devices, str) else devices[0]
    print(f"[load] {fam}/{key} on {devices}: {time.time() - t0:.0f}s", flush=True)
    rows = []
    for ctx, sname, insts, P in work:
        prompts, fts = [p["ds_prompt"] for p in P], [p["ft_ids"] for p in P]
        res = [None] * len(P)
        for bidx in _batches([len(p) for p in prompts], bc["max_tokens"], bc["max_batch"]):
            ids, mask, pos = _pad_left([prompts[i] for i in bidx], tok.pad_token_id, dev0)
            with _device_guard(model):
                lp = torch.log_softmax(_forward_last_k(model, ids, mask, pos, 1)[:, -1, :].float(), dim=-1)
            for r, i in enumerate(bidx):
                res[i] = rank_stats(lp[r], fts[i])
        rows += [dict(uid=x.uid, task=x.task, tier=x.tier, template_id=x.template_id, set=sname, context=ctx,
                      model=a.model, ft_ids=fts[k], **res[k]) for k, x in enumerate(insts)]
        print(f"[{ctx}/{sname}] {len(P)} prompts, {time.time() - t0:.0f}s", flush=True)
    write_jsonl_gz(out_dir / f"{fam}__{a.model}{sfx}.jsonl.gz", rows)
    (out_dir / f"{fam}__{a.model}__rank_meta{sfx}.json").write_text(json.dumps(
        dict(family=fam, checkpoint=key, devices=devices, n_rows=len(rows), seconds=time.time() - t0), indent=1))
    print(f"[done] rank {fam}/{a.model}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
