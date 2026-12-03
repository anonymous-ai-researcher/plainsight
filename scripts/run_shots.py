"""A15: exact answer probabilities of one model in every context of a15.contexts (preregistration/PREREG_A13_A15.md).

Sequence scoring only, as in run_scoring.py but without the decision-state analyses (lens, temperature curves), on the
main-study instances (tiers 1 and 2, the A7 confirmation tasks excluded). The registered three-shot context 'base' is
scored again on the same GPU, so that every comparison between completion formats is made on one kind of GPU.
Writes results_dir/shots/{family}__{model}__{context}.jsonl.gz.
Usage: python scripts/run_shots.py --config configs/robust.yaml --family olmo2_7b --model base --device cuda:0
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import (family_devices, family_terminators, family_tokenizer, instances, load_config, load_family_model,
                    prepare, require_lineage, results_dir, tokenizer_gate, used_ids, write_jsonl_gz)
from p0.metrics import hill1, hill2, logsumexp, valid_mass
from p0.scoring import score_sequences


def a15_instances(cfg):
    return [i for i in instances(cfg) if i.split != "confirm" and i.tier in (1, 2)]


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()          # P0_RESERVE_MIB: claim the GPU before the weights are read
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--model", required=True, help="'base' or the family's main_post")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None, help="quick tests: first N instances (*_test files)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    torch.manual_seed(cfg["seed"])
    C = cfg["a15"]
    fam = a.family
    assert a.model in ("base", cfg["families"][fam]["main_post"]), a.model
    require_lineage(cfg, fam, [a.model])
    out_dir = results_dir(cfg) / "shots"
    out_dir.mkdir(exist_ok=True)
    sfx = "_test" if a.limit else ""
    stem = lambda c: f"{fam}__{a.model}__{c}{sfx}"  # noqa: E731
    todo = [c for c in C["contexts"] if not (out_dir / f"{stem(c)}.jsonl.gz").exists()]
    if not todo:
        print("[skip] all outputs exist", flush=True)
        return
    tok = family_tokenizer(cfg, fam)
    insts = a15_instances(cfg)
    if a.limit:
        insts = insts[: a.limit]
    term = family_terminators(cfg, fam, tok)
    prepared = {c: prepare(cfg, fam, tok, c, insts) for c in todo}
    used = set().union(*(used_ids(p, term) for p in prepared.values()))
    tokenizer_gate(cfg, fam, a.model, tok, used, out_dir / f"{fam}__{a.model}__tokcheck{sfx}.json")
    t0 = time.time()
    n_gpus = C.get("gpus", {}).get(fam, 1)
    devices = family_devices(a.device, n_gpus)
    model = load_family_model(cfg, fam, a.model, devices)
    print(f"[load] {fam}/{a.model} on {n_gpus} GPU(s) in {time.time() - t0:.0f}s", flush=True)
    sc = cfg["scoring"]
    for ctx in todo:
        t1 = time.time()
        P = prepared[ctx]
        items = []
        for k, p in enumerate(P):
            for e, surfaces in enumerate(p["cands"]):
                for s, ids in enumerate(surfaces):
                    items.append(((k, e, s), p["rendered"].prompt_ids, ids))
        mt, mb = sc["max_tokens"], sc["max_batch"]
        while True:      # on out-of-memory, halve the batch and retry (results do not depend on batching)
            try:
                scores = score_sequences(model, items, term, tok.pad_token_id, a.device, mt, mb)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                mt, mb = mt // 2, max(1, mb // 2)
                print(f"[oom] retrying with max_tokens={mt}, max_batch={mb}", flush=True)
                if mt < 256:
                    raise
        rows = []
        for k, inst in enumerate(insts):
            ent_lp = []
            for e, (_, surfaces) in enumerate(inst.entities):
                vals = [scores[(k, e, s)] for s in range(len(surfaces))]
                ent_lp.append(logsumexp(np.array([x + y for x, y in vals])))
            rows.append(dict(uid=inst.uid, tier=inst.tier, task=inst.task, split=inst.split,
                             template_id=inst.template_id, model_family=fam, model_key=a.model, context=ctx,
                             entity_logp=ent_lp, valid_mass=valid_mass(ent_lp), N1=hill1(ent_lp), N2=hill2(ent_lp),
                             prompt_len=len(P[k]["rendered"].prompt_ids)))
        write_jsonl_gz(out_dir / f"{stem(ctx)}.jsonl.gz", rows)
        print(f"[done] {fam}/{a.model}/{ctx}: {len(rows)} instances, {time.time() - t1:.0f}s", flush=True)
    print(f"[done] shots {fam}/{a.model}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
