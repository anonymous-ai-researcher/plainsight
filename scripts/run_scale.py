"""A9: the one-dimensional steering direction in three more families (preregistration/PREREG_A9.md): OLMo 2 13B, OLMo 2 32B,
Gemma 2 9B, final checkpoints, completion format, the A6 pipeline restricted to k = 1, followed by the A7 test.

One job per family, three stages in one run (the models are loaded once):
  discover  pilot knowledge tasks (budget.discovery_splits, tier 2, budget.instances_per_task per task): at every
            layer the base-minus-post residual differences at the decision position of the prompts with a gap give
            the top right singular vector u and the mean mu (p0.budget.difference_basis, as A6); v_l = (u.mu)u
  heldout   A6 held-out tasks: at every layer, steering by v_l and by n_random random directions of the same norm
  confirm   A7 confirmation tasks: at the layer chosen on the held-out tasks (largest recovery with a valid-mass change
            within the tolerance, as A7's steer layers were chosen), steering by v and n_random random directions
Each cell stores [valid first-token mass, N1]. Writes results_dir/scale/{family}__{stage}.jsonl.gz, the basis
({family}__basis.pt) and {family}__scale_meta.json.
Devices: --post_devices and --base_devices, comma-separated; a model given several devices is split across them.
Usage: python scripts/run_scale.py --config configs/scale.yaml --family olmo2_13b --post_devices cuda:0 --base_devices cuda:1
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from common import (family_tokenizer, instances, load_config, load_family_model, prepare, require_lineage,
                    results_dir, tokenizer_gate, used_ids, write_jsonl_gz)
from p0 import budget as B
from p0.models import decoder_layers
from run_h2bc import Runner, unit
from run_patching import select


def lg(x):
    return math.log(max(x, 1e-300))


def devs(s):
    d = s.split(",")
    return d[0] if len(d) == 1 else d


def first(d):
    return d if isinstance(d, str) else d[0]


def choose_layer(rows, layers, tol):
    """The layer with the largest recovery among those whose mean valid-mass change is within the tolerance; ties and
    the no-feasible case resolved by recovery alone (flagged)."""
    clean = np.array([lg(r["post_clean"][1]) for r in rows])
    gap = np.array([lg(r["base"][1]) for r in rows]) - clean
    vm0 = np.array([r["post_clean"][0] for r in rows])
    rec, dvm = {}, {}
    for l in layers:
        x = np.array([lg(r["cells"][f"steer|{l}"][1]) for r in rows])
        rec[l] = float((x - clean).sum() / gap.sum())
        dvm[l] = float(np.mean([r["cells"][f"steer|{l}"][0] for r in rows]) - vm0.mean())
    ok = [l for l in layers if dvm[l] >= -tol]
    pick = max(ok, key=lambda l: rec[l]) if ok else max(layers, key=lambda l: rec[l])
    return pick, bool(ok), rec, dvm


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--post_devices", default="cuda:0")
    ap.add_argument("--base_devices", default=None)
    ap.add_argument("--limit", type=int, default=None, help="quick tests: first N prompts per stage (*_test files)")
    ap.add_argument("--limit_layers", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    bc, S = cfg["budget"], cfg["scale"]
    fam = a.family
    post_key = cfg["families"][fam]["main_post"]
    out_dir = results_dir(cfg) / "scale"
    out_dir.mkdir(exist_ok=True)
    sfx = "_test" if a.limit else ""
    n_rand, tol, min_gap = int(S["n_random"]), float(S["tolerance"]), float(S["min_gap"])
    t0 = time.time()
    require_lineage(cfg, fam, ["base", post_key])
    I = instances(cfg)
    sets = {"discover": select([i for i in I if i.split in bc["discovery_splits"] and i.tier in bc["tiers"]],
                               bc["instances_per_task"]),
            "heldout": select([i for i in I if i.split in bc["heldout_splits"] and i.tier in bc["tiers"]],
                              bc["instances_per_task"]),
            "confirm": [i for i in I if i.split == "confirm"]}
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    tok = family_tokenizer(cfg, fam)
    P = {k: prepare(cfg, fam, tok, "base", v) for k, v in sets.items()}
    used = set().union(*(used_ids(p, []) for p in P.values()))
    for key in ("base", post_key):
        tokenizer_gate(cfg, fam, key, tok, used, out_dir / f"{fam}__scale_tokcheck_{key}.json")
    pd_, bd = devs(a.post_devices), devs(a.base_devices or a.post_devices)
    base = load_family_model(cfg, fam, "base", bd)
    post = load_family_model(cfg, fam, post_key, pd_)
    L = len(decoder_layers(post))
    layers = list(range(L if a.limit_layers is None else min(L, a.limit_layers)))
    print(f"[load] {time.time() - t0:.0f}s, {L} layers", flush=True)
    pad, mt, mb = tok.pad_token_id, bc["max_tokens"], bc["max_batch"]
    gen = torch.Generator().manual_seed(cfg["seed"] + 909)

    def runners(key):
        pr, ft = [p["ds_prompt"] for p in P[key]], [p["ft_ids"] for p in P[key]]
        return Runner(post, pr, ft, pad, first(pd_), mt, mb), Runner(base, pr, ft, pad, first(bd), mt, mb)

    eye = {}

    def I_at(l, d):
        """Identity on the device of layer l (no per-batch transfer of a d x d matrix)."""
        dev = next(decoder_layers(post)[l].parameters()).device
        if dev not in eye:
            eye[dev] = torch.eye(d, device=dev)
        return eye[dev]

    def steer_edit(Rp_resid, l, vec):
        I_d = I_at(l, vec.shape[0])
        return lambda bidx: [("resid", l, I_d, torch.stack([Rp_resid[i][l] + vec for i in bidx]))]

    meta = dict(family=fam, post=post_key, n_layers=L, devices=dict(post=a.post_devices, base=a.base_devices),
                n_prompts={k: len(v) for k, v in sets.items()})
    # ---- discover
    Rp, Rb = runners("discover")
    hp, sp, _ = Rp.capture()
    hb, sb, _ = Rb.capture()
    keep = [i for i in range(len(hp)) if lg(sb[i][1]) - lg(sp[i][1]) > min_gap]
    basis = {}
    for l in layers:
        U, mu = B.difference_basis(torch.stack([hb[i][l] - hp[i][l] for i in keep]), 1)
        u = U[:, 0]
        basis[l] = dict(u=u, mu=mu, v=(u @ mu) * u)
    torch.save(basis, out_dir / f"{fam}__basis{sfx}.pt")
    meta["discover_kept"] = len(keep)
    print(f"[discover] {len(keep)}/{len(hp)} prompts with a gap, {time.time() - t0:.0f}s", flush=True)
    del hp, hb
    # ---- heldout screen
    Rp, Rb = runners("heldout")
    hp, sp, _ = Rp.capture()
    _, sb, _ = Rb.capture()
    d = basis[layers[0]]["v"].shape[0]
    R = [unit(torch.randn(d, generator=gen)) for _ in range(n_rand)]
    cells = [dict() for _ in sp]
    for l in layers:
        v = basis[l]["v"]
        for i, st in Rp.run(steer_edit(hp, l, v)).items():
            cells[i][f"steer|{l}"] = st
        for k, w in enumerate(R):
            for i, st in Rp.run(steer_edit(hp, l, w * v.norm())).items():
                cells[i][f"rand{k}|{l}"] = st
        print(f"[heldout] layer {l}, {time.time() - t0:.0f}s", flush=True)
    rows = [dict(uid=x.uid, task=x.task, template_id=x.template_id, base=sb[i], post_clean=sp[i], cells=cells[i])
            for i, x in enumerate(sets["heldout"])]
    write_jsonl_gz(out_dir / f"{fam}__heldout{sfx}.jsonl.gz", rows)
    gap_rows = [r for r in rows if lg(r["base"][1]) - lg(r["post_clean"][1]) >= min_gap] or rows
    layer, feasible, rec, dvm = choose_layer(gap_rows, layers, tol)
    meta.update(chosen_layer=layer, chosen_feasible=feasible, heldout_recovery=rec, heldout_dvm=dvm)
    print(f"[choose] layer {layer} (recovery {rec[layer]:.3f}, dvm {dvm[layer]:+.3f}, feasible {feasible})", flush=True)
    del hp
    # ---- confirm
    Rp, Rb = runners("confirm")
    hp, sp, _ = Rp.capture()
    _, sb, _ = Rb.capture()
    v = basis[layer]["v"]
    cells = [dict() for _ in sp]
    for i, st in Rp.run(steer_edit(hp, layer, v)).items():
        cells[i]["steer"] = st
    for k in range(n_rand):
        w = unit(torch.randn(d, generator=gen)) * v.norm()
        for i, st in Rp.run(steer_edit(hp, layer, w)).items():
            cells[i][f"steer_rand{k}"] = st
    rows = [dict(uid=x.uid, task=x.task, template_id=x.template_id, base=sb[i], post_clean=sp[i], cells=cells[i])
            for i, x in enumerate(sets["confirm"])]
    write_jsonl_gz(out_dir / f"{fam}__confirm{sfx}.jsonl.gz", rows)
    meta.update(steer_norm=float(v.norm()), seconds=time.time() - t0)
    (out_dir / f"{fam}__scale_meta{sfx}.json").write_text(json.dumps(meta, indent=1))
    print(f"[done] scale {fam}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
