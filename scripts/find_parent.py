"""Find which revision (branch) of a base repository a post-trained checkpoint was derived from.

Used for OLMo 2 1B (2026-11-25): the Instruct checkpoint is unrelated to the main branch of allenai/OLMo-2-0425-1B
(row-wise cosine ~0, no dimension permutation). Candidates: 'main' plus the LAST checkpoint of every training stage
or ingredient (branch names like 'stage2-ingredient3-step23852-tokens51B'), optionally more via --extra.
For each candidate only the token-embedding and one middle MLP matrix are compared with the post checkpoint
(row-wise cosine median and relative difference). A true parent gives cosine close to 1.

Usage:  python scripts/find_parent.py --family olmo2_1b --post sft [--extra stage1-step1000000-tokens4194B]
Output: results/diagnostics/find_parent_<family>_<post>.json
Each candidate downloads one full base checkpoint (about 3 to 6 GB for 1B); downloads go to HF_HUB_CACHE.
"""
from __future__ import annotations

import argparse
import json
import re

from check_lineage import compare, load, local_dir, tensor_index
from common import load_config, model_name, results_dir


def last_per_stage(branches):
    best = {}
    for b in branches:
        m = re.match(r"(.+?)-step(\d+)", b)
        if not m:
            continue
        stage, step = m.group(1), int(m.group(2))
        if stage not in best or step > best[stage][0]:
            best[stage] = (step, b)
    return [b for _, b in sorted(best.values(), key=lambda x: x[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--family", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--extra", default="", help="comma-separated additional branches to test")
    ap.add_argument("--max_candidates", type=int, default=8)
    ap.add_argument("--only", default="", help="comma-separated branches: test exactly these (plus nothing else)")
    ap.add_argument("--list_last", action="store_true", help="only print the last branch of every stage and exit")
    a = ap.parse_args()
    cfg = load_config(a.config)
    from p0.models import split_ref
    base = split_ref(model_name(cfg, a.family, "base"))[0]
    post = model_name(cfg, a.family, a.post)
    from huggingface_hub import list_repo_refs
    branches = sorted(b.name for b in list_repo_refs(base).branches)
    if a.list_last:
        print("[parent] last branch per stage:", last_per_stage(branches))
        return
    if a.only:
        cands = [x for x in a.only.split(",") if x]
    else:
        cands = ["main"] + last_per_stage(branches) + [x for x in a.extra.split(",") if x]
        cands = list(dict.fromkeys(cands))[: a.max_candidates]
    pidx = tensor_index(local_dir(post))
    keys = ["model.embed_tokens.weight", "model.layers.{mid}.mlp.down_proj.weight"]
    n_layers = max(int(k.split(".")[2]) for k in pidx if k.startswith("model.layers.")) + 1
    keys = [k.format(mid=n_layers // 2) for k in keys]
    pt = {k: load(pidx, k) for k in keys}
    print(f"[parent] post {post}: {len(pidx)} tensors; testing {len(cands)} base revisions: {cands}", flush=True)
    res = {}
    for rev in cands:
        try:
            bidx = tensor_index(local_dir(base, revision=rev))
            r = {k: compare(load(bidx, k), pt[k]) for k in keys}
        except Exception as e:  # noqa: BLE001
            r = {"error": str(e)[:300]}
        res[rev] = r
        txt = "  ".join(f"{k.split('.')[-2] if 'layers' in k else 'embed'}: cos {v['cos_med']:.4f} rel {v['rel']:.3f}"
                        for k, v in r.items() if isinstance(v, dict) and "cos_med" in v) or str(r)[:200]
        print(f"[parent] {rev:45s} {txt}", flush=True)
    od = results_dir(cfg) / "diagnostics"
    od.mkdir(parents=True, exist_ok=True)
    f = od / f"find_parent_{a.family}_{a.post}{'_only' if a.only else ''}.json"
    f.write_text(json.dumps({"base": base, "post": post, "candidates": res}, indent=1))
    print(f"[parent] wrote {f}")


if __name__ == "__main__":
    main()
