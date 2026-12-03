"""Bounded-budget patching (phase 2, amendment A6), one family and checkpoint at a time.

Stage "discover" (phase-0 tier-2 tasks): base and post decision-position states; per layer, the top singular
directions of the base-minus-post residual differences and their mean; every component (attention head, MLP) patched
alone; the components ranked; the top-m sets evaluated for m in the budget grid; the minimal set chosen; the entropy
neurons of the last layer identified. Writes results/budget/{fam}__{post}__{ctx}__discovery.pt and ...__components.jsonl.gz

Stage "heldout" (held-out tier-2 tasks): with everything fixed on the discovery tasks, every intervention of the
pre-registered grid with its controls; writes results/budget/{fam}__{post}__{ctx}__heldout.jsonl.gz

Usage: python scripts/run_budget.py --family olmo2_7b --post final --stage discover --device cuda:0 --base_device cuda:1
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from common import (family_tokenizer, instances, load_config, load_family_model, prepare, require_lineage,
                    results_dir, tokenizer_gate, used_ids, write_jsonl_gz)
from p0 import budget as B
from p0.models import decoder_layers
from p0.patching import _stats, p2p_selftest, safe_to
from p0.scoring import _batches, _pad_left
from run_patching import partners, select


def _log(x):
    return float(np.log(max(x, 1e-300)))


def cache_base(base, prompts, ft_lists, pad_id, base_device, mt, mb):
    """Base decision-position states for every prompt, kept on the CPU (float32)."""
    C = [None] * len(prompts)
    for bidx in _batches([len(p) for p in prompts], mt, mb):
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad_id, base_device)
        c = B.capture(base, ids, mask, pos)
        st = _stats(c["logits"], [ft_lists[i] for i in bidx], base_device)
        for r, i in enumerate(bidx):
            C[i] = dict(resid=c["resid"][:, r].cpu(), z=c["z"][:, r].cpu(), mlp=c["mlp"][:, r].cpu(),
                        down_in=c["down_in"][r].cpu(), final_rms=c["final_rms"][r].cpu(), stats=st[r])
    return C


def head_contrib(base, Cb, idx, layer, heads):
    """Base contributions of the given heads at one layer for the prompts idx: [b, len(heads), d] on CPU."""
    z = torch.stack([Cb[i]["z"][layer] for i in idx])
    return B.head_contributions(base, z, layer, heads).cpu()


def component_edits(base, Cb, idx, comps, donor_idx=None):
    """Edits that copy the base contributions of comps (from the prompts idx, or from donor_idx) into the post model."""
    src = donor_idx if donor_idx is not None else idx
    by_layer_heads = {}
    edits = []
    for c in comps:
        if c[0] == "head":
            by_layer_heads.setdefault(c[1], []).append(c[2])
        else:
            edits.append(("mlp", c[1], torch.stack([Cb[i]["mlp"][c[1]] for i in src])))
    for l, hs in by_layer_heads.items():
        edits.append(("heads", l, hs, head_contrib(base, Cb, src, l, hs)))
    return edits


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()          # P0_RESERVE_MIB: claim the GPU before the weights are read
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--stage", required=True, choices=("discover", "heldout", "comp_control"))
    ap.add_argument("--context", default="base")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base_device", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--instances_per_task", type=int, default=None, help="quick tests (writes *_test files)")
    ap.add_argument("--limit_layers", type=int, default=None, help="debug: only the first N layers in the grids")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bc = cfg["budget"]
    PR = cfg["preregistered"]
    out_dir = results_dir(cfg) / "budget"
    out_dir.mkdir(exist_ok=True)
    require_lineage(cfg, args.family, ["base", args.post])
    tok = family_tokenizer(cfg, args.family)
    splits = bc["discovery_splits"] if args.stage == "discover" else bc["heldout_splits"]   # comp_control: held-out
    pool = [i for i in instances(cfg) if i.split in splits and i.tier in bc["tiers"]]
    insts = select(pool, args.instances_per_task or bc["instances_per_task"])
    sfx = "_test" if args.instances_per_task else ""
    stem = f"{args.family}__{args.post}__{args.context}"
    P = prepare(cfg, args.family, tok, args.context, insts)
    prompts = [p["ds_prompt"] for p in P]
    fts = [p["ft_ids"] for p in P]
    used = used_ids(P, [])
    for key in ("base", args.post):
        tokenizer_gate(cfg, args.family, key, tok, used, out_dir / f"{stem}__tokcheck_{key}.json")
    t0 = time.time()
    base_device = args.base_device or args.device
    base = load_family_model(cfg, args.family, "base", base_device)
    post = load_family_model(cfg, args.family, args.post, args.device)
    if base_device != args.device:
        (out_dir / f"{stem}__p2p_selftest.json").write_text(json.dumps(p2p_selftest(base_device, args.device)))
    print(f"[load] {time.time() - t0:.0f}s", flush=True)
    mt, mb = bc["max_tokens"], bc["max_batch"]
    batches = list(_batches([len(p) for p in prompts], mt, mb))
    L = len(decoder_layers(post))
    layers = list(range(L if args.limit_layers is None else min(L, args.limit_layers)))
    pad = tok.pad_token_id

    t1 = time.time()
    Cb = cache_base(base, prompts, fts, pad, base_device, mt, mb)
    print(f"[base cache] {len(prompts)} prompts, {time.time() - t1:.0f}s", flush=True)

    # post clean states
    Cp = [None] * len(prompts)
    for bidx in batches:
        ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, args.device)
        c = B.capture(post, ids, mask, pos, want_heads=False)
        st = _stats(c["logits"], [fts[i] for i in bidx], args.device)
        for r, i in enumerate(bidx):
            Cp[i] = dict(resid=c["resid"][:, r].cpu(), stats=st[r])
    gap = np.array([_log(Cb[i]["stats"][1]) - _log(Cp[i]["stats"][1]) for i in range(len(prompts))])
    keep = [i for i in range(len(prompts)) if gap[i] > PR["min_gap_for_recovery"]]

    def run(edits_for_batch):
        """edits_for_batch(bidx) -> list of edits; returns {prompt index: (vm, n1)}."""
        res = {}
        for bidx in batches:
            ids, mask, pos = _pad_left([prompts[i] for i in bidx], pad, args.device)
            st = _stats(B.run_edited(post, ids, mask, pos, edits_for_batch(bidx)), [fts[i] for i in bidx], args.device)
            for r, i in enumerate(bidx):
                res[i] = st[r]
        return res

    def score(res, idx):
        """Recovery (ratio of mean log-N1 changes) and valid-mass change over the prompts idx."""
        d = np.mean([_log(res[i][1]) - _log(Cp[i]["stats"][1]) for i in idx])
        dvm = np.mean([res[i][0] - Cp[i]["stats"][0] for i in idx])
        return float(d / gap[idx].mean()), float(dvm)

    comps = B.all_components(post)
    comps = [c for c in comps if c[1] in layers]

    if args.stage == "discover":
        kmax = max(bc["ks"])
        basis = {}
        for l in layers:
            delta = torch.stack([Cb[i]["resid"][l] - Cp[i]["resid"][l] for i in keep])
            U, mu = B.difference_basis(delta, kmax)
            basis[l] = dict(U=U, mu=mu)
        t2 = time.time()
        single = {}
        for n, c in enumerate(comps):
            single[c] = run(lambda bidx, c=c: component_edits(base, Cb, bidx, [c]))
            if n % 100 == 0:
                print(f"[components] {n}/{len(comps)} {time.time() - t2:.0f}s", flush=True)
        scored = []
        for c in comps:
            rec, dvm = score(single[c], keep)
            scored.append((c, rec, dvm))
        tol = PR["valid_mass_tolerance"]
        ranked = sorted(scored, key=lambda x: (x[2] >= -tol, x[1]), reverse=True)
        order = [c for c, _, _ in ranked]
        sets = {}
        for m in bc["ms"]:
            res = run(lambda bidx, m=m: component_edits(base, Cb, bidx, order[:m]))
            sets[m] = score(res, keep)
        minimal = next((m for m in bc["ms"] if sets[m][0] >= 0.5 and sets[m][1] >= -tol), max(bc["ms"]))
        ent = B.entropy_neurons(post, bc["n_entropy"], bc["entropy_var_quantile"])
        torch.save(dict(basis=basis, order=order, single=[(c, r, d) for c, r, d in ranked], sets=sets,
                        minimal_m=minimal, entropy=ent, n_keep=len(keep), layers=layers,
                        config=dict(bc)), out_dir / f"{stem}__discovery{sfx}.pt")
        rows = [dict(uid=insts[i].uid, task=insts[i].task, base=Cb[i]["stats"], post_clean=Cp[i]["stats"],
                     single={f"{c[0]}|{c[1]}|{c[2] if len(c) > 2 else ''}": single[c][i] for c in comps})
                for i in range(len(prompts))]
        write_jsonl_gz(out_dir / f"{stem}__components{sfx}.jsonl.gz", rows)
        print(f"[done] discover {stem}: {len(keep)} prompts with a gap, minimal m = {minimal}, "
              f"sets {json.dumps({m: [round(v, 3) for v in s] for m, s in sets.items()})}, {time.time() - t0:.0f}s",
              flush=True)
        return

    # ---------------------------------------------------------------- held-out stage
    D = torch.load(out_dir / f"{stem}__discovery{sfx}.pt", weights_only=False)

    if args.stage == "comp_control":
        # Correction A6.1 (development log 8.26): the registered random-component control drew, for each selected
        # component, a random component of the same layer and type. A layer has a single MLP, so for MLP components
        # (most of the selected ones) the "random" set was the selected set itself. Here every random set draws, for
        # each selected component, a component of the same type from any layer, uniformly, without replacement and
        # excluding the selected set.
        _, cross = partners(insts)
        order = D["order"]
        heads_all = [c for c in comps if c[0] == "head"]
        mlps_all = [c for c in comps if c[0] == "mlp"]
        rng = np.random.default_rng(cfg["seed"] + 61)
        R = {i: {} for i in range(len(prompts))}
        for m in bc["ms"]:
            S = order[:m]
            chosen = set(S)
            for r in range(bc["n_random"]):
                pools = {"head": [c for c in heads_all if c not in chosen], "mlp": [c for c in mlps_all if c not in chosen]}
                need = {t: sum(1 for c in S if c[0] == t) for t in pools}
                Sr = []
                for t, n in need.items():
                    if n:
                        pick = rng.choice(len(pools[t]), size=min(n, len(pools[t])), replace=False)
                        Sr += [pools[t][j] for j in pick]
                res = run(lambda bidx: component_edits(base, Cb, bidx, Sr))
                for i, v in res.items():
                    R[i][f"comp_randany{r}|{m}"] = v
            print(f"[comp_control] m={m} {time.time() - t0:.0f}s", flush=True)
        rows = [dict(uid=insts[i].uid, cells=R[i]) for i in range(len(prompts))]
        write_jsonl_gz(out_dir / f"{stem}__heldout_compctl{sfx}.jsonl.gz", rows)
        print(f"[done] comp_control {stem}: {time.time() - t0:.0f}s", flush=True)
        return
    _, cross = partners(insts)
    gen = torch.Generator().manual_seed(cfg["seed"])
    d_model = Cb[0]["resid"].shape[-1]
    R = {i: {} for i in range(len(prompts))}

    def put(key, res):
        for i, v in res.items():
            R[i][key] = v

    t2 = time.time()
    I_d = torch.eye(d_model)
    for l in layers:
        U, mu = D["basis"][l]["U"], D["basis"][l]["mu"]
        for k in bc["ks"]:
            Pk = B.projector(U[:, :k])
            put(f"rank_copy|{l}|{k}", run(lambda bidx: [("resid", l, Pk, torch.stack([Cb[i]["resid"][l] for i in bidx]))]))
            put(f"rank_cross|{l}|{k}", run(lambda bidx: [("resid", l, Pk, torch.stack([Cb[cross[i]]["resid"][l] for i in bidx]))]))
            put(f"rank_steer|{l}|{k}", run(lambda bidx: [("resid", l, Pk, torch.stack([Cp[i]["resid"][l] + mu for i in bidx]))]))
            v_norm = float((mu @ Pk).norm())
            for r in range(bc["n_random"]):
                Pr = B.projector(B.random_basis(d_model, k, gen))
                put(f"rank_random{r}|{l}|{k}",
                    run(lambda bidx: [("resid", l, Pr, torch.stack([Cb[i]["resid"][l] for i in bidx]))]))
                # control for steering: a random direction with the norm of the projected mean difference
                u = torch.randn(d_model, generator=gen); v = v_norm * u / u.norm()
                put(f"rank_steer_random{r}|{l}|{k}",
                    run(lambda bidx: [("resid", l, I_d, torch.stack([Cp[i]["resid"][l] + v for i in bidx]))]))
        print(f"[rank] layer {l} {time.time() - t2:.0f}s", flush=True)

    order = D["order"]
    by_layer_type = {}
    for c in comps:
        by_layer_type.setdefault((c[0], c[1]), []).append(c)
    rng = np.random.default_rng(cfg["seed"])
    for m in bc["ms"]:
        S = order[:m]
        put(f"comp_copy|{m}", run(lambda bidx: component_edits(base, Cb, bidx, S)))
        put(f"comp_cross|{m}", run(lambda bidx: component_edits(base, Cb, bidx, S, [cross[i] for i in bidx])))
        for r in range(bc["n_random"]):
            Sr = [by_layer_type[(c[0], c[1])][rng.integers(len(by_layer_type[(c[0], c[1])]))] for c in S]
            put(f"comp_random{r}|{m}", run(lambda bidx: component_edits(base, Cb, bidx, Sr)))
    print(f"[components] {time.time() - t2:.0f}s", flush=True)

    # readout scale (I1), minimal set (I2), and their combination
    idx_ent = torch.tensor(D["entropy"]["idx"], dtype=torch.long)

    def i1(bidx):
        return [("norm_scale", torch.stack([Cb[i]["final_rms"] for i in bidx])),
                ("neurons", idx_ent, torch.stack([Cb[i]["down_in"][idx_ent] for i in bidx]))]
    S2 = order[:D["minimal_m"]]
    put("i1_norm", run(lambda bidx: i1(bidx)[:1]))
    put("i1_neurons", run(lambda bidx: i1(bidx)[1:]))
    put("i1", run(i1))
    put("i2", run(lambda bidx: component_edits(base, Cb, bidx, S2)))
    put("i1_i2", run(lambda bidx: i1(bidx) + component_edits(base, Cb, bidx, S2)))
    for r in range(bc["n_random"]):           # random neurons of the same number, for the I1 neuron control
        ridx = torch.tensor(rng.choice(Cb[0]["down_in"].shape[0], len(idx_ent), replace=False), dtype=torch.long)
        put(f"i1_neurons_random{r}", run(lambda bidx: [("neurons", ridx, torch.stack([Cb[i]["down_in"][ridx] for i in bidx]))]))

    # readout swap (diagnostic)
    for bidx in batches:
        hb = torch.stack([Cb[i]["resid"][-1] for i in bidx])
        hp = torch.stack([Cp[i]["resid"][-1] for i in bidx])
        pb, bp = B.readout_swap(base, post, hb, hp)
        s1 = _stats(safe_to(pb, args.device), [fts[i] for i in bidx], args.device)
        s2 = _stats(safe_to(bp, args.device), [fts[i] for i in bidx], args.device)
        for r, i in enumerate(bidx):
            R[i]["swap_post_resid_base_readout"] = s1[r]
            R[i]["swap_base_resid_post_readout"] = s2[r]

    rows = [dict(uid=insts[i].uid, task=insts[i].task, template_id=insts[i].template_id, cross=cross[i],
                 base=Cb[i]["stats"], post_clean=Cp[i]["stats"], cells=R[i]) for i in range(len(prompts))]
    write_jsonl_gz(out_dir / f"{stem}__heldout{sfx}.jsonl.gz", rows)
    meta = dict(minimal_m=D["minimal_m"], minimal_set=[list(c) for c in S2], entropy=D["entropy"],
                discovery_sets={str(m): v for m, v in D["sets"].items()}, n_keep=len(keep), seconds=time.time() - t0)
    (out_dir / f"{stem}__heldout_meta{sfx}.json").write_text(json.dumps(meta, indent=1))
    print(f"[done] heldout {stem}: {len(prompts)} prompts ({len(keep)} with a gap), {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
