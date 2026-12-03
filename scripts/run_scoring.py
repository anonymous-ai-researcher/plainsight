"""Exact valid-answer probabilities and decision-state analyses for one model in each context.

Usage:
  python scripts/run_scoring.py --family olmo3_7b --model base --device cuda:0
Writes results/scores/{family}__{model}__{context}.jsonl.gz (one row per instance).
--lang es|fr|zh (H2a, conjugate prompts): results/scores_h2/{family}__{model}__{context}__{lang}.jsonl.gz
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from common import (ROOT, all_model_keys, family_devices, family_terminators, family_tokenizer, instances, load_config,
                    load_family_model, model_name, prepare, require_lineage, results_dir, tokenizer_gate, used_ids,
                    write_jsonl_gz)
from p0.metrics import hill1, hill2, logsumexp, valid_mass
from p0.scoring import decision_states, score_sequences


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()          # P0_RESERVE_MIB: claim the GPU before the weights are read
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--model", required=True, help="'base' or a key under families.<family>.post")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_gpus", type=int, default=None,
                    help="split the model over cuda:0..n-1 (default: families.<f>.gpus, else 1)")
    ap.add_argument("--contexts", default=None, help="comma-separated; default from config")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N instances")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max_tokens", type=int, default=None, help="override scoring.max_tokens (memory only)")
    ap.add_argument("--lang", default="en", choices=("en", "es", "fr", "zh"), help="H2a conjugate prompts")
    args = ap.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    fam = cfg["families"][args.family]
    assert args.model in all_model_keys(cfg, args.family), args.model
    require_lineage(cfg, args.family, [args.model])
    name = model_name(cfg, args.family, args.model)
    contexts = args.contexts.split(",") if args.contexts else cfg["contexts"]
    out_dir = results_dir(cfg) / ("scores" if args.lang == "en" else "scores_h2")
    out_dir.mkdir(exist_ok=True)
    sfx = "" if args.lang == "en" else f"__{args.lang}"
    stem = lambda c: f"{args.family}__{args.model}__{c}{sfx}"  # noqa: E731

    todo = [c for c in contexts if args.overwrite or not (out_dir / f"{stem(c)}.jsonl.gz").exists()]
    if not todo:
        print("[skip] all outputs exist"); return

    tok = family_tokenizer(cfg, args.family)
    insts = instances(cfg, args.lang)
    if args.limit:
        insts = insts[: args.limit]
    term = family_terminators(cfg, args.family, tok)
    prepared = {ctx: prepare(cfg, args.family, tok, ctx, insts, args.lang) for ctx in todo}
    used = set().union(*(used_ids(p, term) for p in prepared.values()))
    tokenizer_gate(cfg, args.family, args.model, tok, used, out_dir / f"{args.family}__{args.model}{sfx}__tokcheck.json")
    t0 = time.time()
    devices = family_devices(args.device, args.n_gpus or fam.get("gpus", 1))
    model = load_family_model(cfg, args.family, args.model, devices)
    print(f"[load] {name} in {time.time() - t0:.0f}s")
    pad = tok.pad_token_id
    sc = cfg["scoring"]

    for ctx in todo:
        t1 = time.time()
        P = prepared[ctx]
        rendered = [p["rendered"] for p in P]
        items, ft_lists = [], [p["ft_ids"] for p in P]
        for k, p in enumerate(P):
            for e, surfaces in enumerate(p["cands"]):
                for s, ids in enumerate(surfaces):
                    items.append(((k, e, s), p["rendered"].prompt_ids, ids))
        mt, mb, lb = args.max_tokens or sc["max_tokens"], sc["max_batch"], sc["lens_max_batch"]
        while True:      # on out-of-memory, halve the batch and retry (results do not depend on batching)
            try:
                scores = score_sequences(model, items, term, pad, args.device, mt, mb)
                ds = decision_states(model, [p["ds_prompt"] for p in P], ft_lists, pad, args.device,
                                     sc["temperatures"], lens=sc["lens"], max_tokens=mt, max_batch=lb)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                mt, mb, lb = mt // 2, max(1, mb // 2), max(1, lb // 2)
                print(f"[oom] retrying with max_tokens={mt}, max_batch={mb}, lens_max_batch={lb}", flush=True)
                if mt < 256:
                    raise
        rows = []
        for k, (inst, r) in enumerate(zip(insts, rendered)):
            ent_lp, ent_lp_noterm = [], []
            for e, (_, surfaces) in enumerate(inst.entities):
                vals = [scores[(k, e, s)] for s in range(len(surfaces))]
                ent_lp.append(logsumexp(np.array([a + b for a, b in vals])))
                ent_lp_noterm.append(logsumexp(np.array([a for a, _ in vals])))
            row = dict(uid=inst.uid, tier=inst.tier, family_task=inst.family, task=inst.task,
                       template_id=inst.template_id, model_family=args.family, model_key=args.model,
                       model_name=name, context=ctx, n_entities=len(inst.entities),
                       entity_logp=ent_lp, entity_logp_noterm=ent_lp_noterm,
                       valid_mass=valid_mass(ent_lp), N1=hill1(ent_lp), N2=hill2(ent_lp),
                       target=inst.target, split=inst.split, correct=inst.correct,
                       ft_ids=ft_lists[k], decision_prefix=P[k]["prefix"],
                       prompt_len=len(r.prompt_ids), lang=args.lang)
            row.update(ds[k])
            rows.append(row)
        write_jsonl_gz(out_dir / f"{stem(ctx)}.jsonl.gz", rows)
        # Rendered prompt audit: first instance of every task.
        seen, audit = set(), []
        for inst, r in zip(insts, rendered):
            if inst.task not in seen:
                seen.add(inst.task)
                pk = P[insts.index(inst)]
                audit.append({"uid": inst.uid, "text": r.text, "n_prompt_tokens": len(r.prompt_ids),
                              "answer_lead": r.answer_lead, "decision_prefix": tok.decode(pk["prefix"]),
                              "n_first_divergence_tokens": len(pk["ft_ids"])})
        (out_dir / f"{stem(ctx)}__prompts.json").write_text(
            json.dumps({"terminator_ids": term, "terminators": [tok.decode([t]) for t in term], "prompts": audit},
                       ensure_ascii=False, indent=1))
        print(f"[done] {args.family}/{args.model}/{ctx}/{args.lang}: {len(rows)} instances, {len(items)} sequences, "
              f"{time.time() - t1:.0f}s")
    if fam.get("purge_after_scoring") and not args.model.startswith("dose_"):
        from common import purge_from_cache
        del model
        freed = purge_from_cache(name)
        print(f"[purge] removed {name} from the Hugging Face cache ({freed / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
