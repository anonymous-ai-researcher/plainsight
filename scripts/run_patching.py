"""Coarse patching screen (base -> post-trained) at the decision position, chat context.

Usage:
  python scripts/run_patching.py --family olmo3_7b --post instruct_final --device cuda:0
Both models are loaded on the same GPU (a 7B pair needs about 31 GB in bfloat16).
Writes results/patching/{family}__{post}__{context}.jsonl.gz
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import torch

from common import (family_tokenizer, instances, load_config, load_family_model, model_name, prepare, require_lineage,
                    results_dir, tokenizer_gate, used_ids, write_jsonl_gz)
from p0.patching import patch_screen


def partners(insts):
    """shuffle: next instance of the same task (cyclic). cross_task (amendment A4): the instance at the same position
    in the next task of the same tier (tasks in sorted order, cyclic); None if the tier has a single task."""
    idx_by_task = defaultdict(list)
    for j, inst in enumerate(insts):
        idx_by_task[inst.task].append(j)
    shuffle = [0] * len(insts)
    for task, js in idx_by_task.items():
        for a, j in enumerate(js):
            shuffle[j] = js[(a + 1) % len(js)] if len(js) > 1 else j
    tasks_by_tier = defaultdict(list)
    for task, js in idx_by_task.items():
        tasks_by_tier[insts[js[0]].tier].append(task)
    cross = [None] * len(insts)
    for tier, tasks in tasks_by_tier.items():
        tasks = sorted(tasks)
        if len(tasks) < 2:
            continue
        for ti, task in enumerate(tasks):
            other = idx_by_task[tasks[(ti + 1) % len(tasks)]]
            for a, j in enumerate(idx_by_task[task]):
                cross[j] = other[a % len(other)]
    return shuffle, cross


def select(insts, k: int):
    by_task = defaultdict(list)
    for i in insts:
        by_task[i.task].append(i)
    chosen = []
    for task, lst in by_task.items():
        lst = sorted(lst, key=lambda x: x.uid)
        if k >= len(lst):
            chosen += lst
        else:
            step = len(lst) / k
            chosen += [lst[int(j * step)] for j in range(k)]
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--device", default="cuda:0", help="device of the post model")
    ap.add_argument("--base_device", default=None, help="device of the base model (default: same as --device)")
    ap.add_argument("--max_tokens", type=int, default=None, help="override patching.max_tokens (memory only)")
    ap.add_argument("--instances_per_task", type=int, default=None,
                    help="override patching.instances_per_task (quick tests; writes to a *_test file)")
    ap.add_argument("--contexts", default=None, help="comma-separated subset of patching.contexts")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit_tasks", type=int, default=None, help="debug: only the first N tasks")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pc = cfg["patching"]
    fam = cfg["families"][args.family]
    out_dir = results_dir(cfg) / "patching"
    out_dir.mkdir(exist_ok=True)
    require_lineage(cfg, args.family, ["base", args.post])
    tok = family_tokenizer(cfg, args.family)

    test_mode = args.instances_per_task is not None
    pool = [i for i in instances(cfg)
            if i.split in pc.get("splits", ["phase0"]) and i.tier in pc.get("tiers", [1, 2])]
    insts = select(pool, args.instances_per_task or pc["instances_per_task"])
    sfx = "_test" if test_mode else ""
    if args.contexts:
        pc = dict(pc, contexts=[c for c in args.contexts.split(",") if c])
    if args.limit_tasks:
        keep = sorted({i.task for i in insts})[: args.limit_tasks]
        insts = [i for i in insts if i.task in keep]

    todo = [c for c in pc["contexts"]
            if args.overwrite or test_mode or not (out_dir / f"{args.family}__{args.post}__{c}{sfx}.jsonl.gz").exists()]
    if not todo:
        print("[skip] all outputs exist"); return
    prepared = {ctx: prepare(cfg, args.family, tok, ctx, insts) for ctx in todo}
    used = set().union(*(used_ids(p, []) for p in prepared.values()))
    for key in ("base", args.post):
        tokenizer_gate(cfg, args.family, key, tok, used, out_dir / f"{args.family}__{args.post}__tokcheck_{key}.json")
    t0 = time.time()
    base = load_family_model(cfg, args.family, "base", args.base_device or args.device)
    post = load_family_model(cfg, args.family, args.post, args.device)
    from p0.patching import p2p_selftest
    if args.base_device and args.base_device != args.device:
        st = p2p_selftest(args.base_device, args.device)
        print(f"[p2p] {st}  (all cross-GPU copies go through host memory regardless)", flush=True)
        (out_dir / f"{args.family}__{args.post}__p2p_selftest.json").write_text(json.dumps(st))
    print(f"[load] both models in {time.time() - t0:.0f}s")

    for ctx in todo:
        t1 = time.time()
        P = prepared[ctx]
        ft_lists = [p["ft_ids"] for p in P]
        partner, cross = partners(insts)
        variants = tuple(pc["variants"])
        if "cross_task" in variants and any(c is None for c in cross):
            raise SystemExit("cross_task control needs at least two tasks in every tier of the patching set")
        mt = args.max_tokens or pc["max_tokens"]
        mb = pc["max_batch"]
        while True:      # on out-of-memory, halve the batch and retry (results do not depend on batching)
            try:
                recs = patch_screen(base, post, [p["ds_prompt"] for p in P], ft_lists, partner, tok.pad_token_id,
                                    args.device, seed=cfg["seed"], max_tokens=mt, max_batch=mb,
                                    variants=variants, base_device=args.base_device,
                                    cross_partner=cross if "cross_task" in variants else None)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                mt, mb = mt // 2, max(1, mb // 2)
                print(f"[oom] retrying with max_tokens={mt}, max_batch={mb}", flush=True)
                if mt < 256:
                    raise
        rows = []
        for inst, rec in zip(insts, recs):
            rows.append(dict(uid=inst.uid, tier=inst.tier, task=inst.task, template_id=inst.template_id,
                             split=inst.split,
                             model_family=args.family, post=args.post, context=ctx,
                             base=rec["base"], post_clean=rec["post"], layers=rec["layers"]))
        write_jsonl_gz(out_dir / f"{args.family}__{args.post}__{ctx}{sfx}.jsonl.gz", rows)
        print(f"[done] patching {args.family}/{args.post}/{ctx}: {len(rows)} prompts, {time.time() - t1:.0f}s")


if __name__ == "__main__":
    main()
