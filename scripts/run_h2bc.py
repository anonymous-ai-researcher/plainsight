"""H2b (assistant-mode direction) and H2c (prefix invariance), one family at a time; preregistration/PREREG_H2.md.

Stage h2b. Discovery (the six phase-0 tier-2 tasks, as in A6), decision position, every layer l:
  d_l      = mean h_post(chat) - mean h_post(completion)     (the assistant-mode direction of the post-trained model)
  d_l^cue  = mean h_post(chat_cue) - mean h_post(completion) (robustness)
  d_l^base = mean h_base(chat) - mean h_base(completion)     (reported)
  m_l      = mean over discovery prompts of h_post(completion) . d^_l (the completion-format coordinate)
  The layer is chosen on the discovery tasks: the largest effect of intervention (i) (increase of log N1) whose
  valid-mass change is within the tolerance.
Held-out tier-2 tasks (20 instances per task, as in A6), every layer, each with 10 random directions:
  (i)    chat format, post model: set the coordinate along d^_l to m_l       (predicted: log N1 rises)
  (i_cue) the same with d^cue in chat_cue format                             (robustness)
  (ii)   completion format, post model: add d_l                              (predicted: log N1 falls)
  (iii)  completion format, base model: add d_l^base                         (predicted: log N1 falls)
  (iv)   completion format, post model: the A6 steering vector (u.mu)u of the registered discovery file, and
         +/- |u.mu| d^_l in its place
  and the cosines of d^_l with u_l (A6 top direction), mu_l, d^cue_l, d^base_l.
Stage h2c. The 15 Samanta tasks x 21 prefix conditions, completion and chat formats, base and post models: the
first-token distribution over the valid first tokens of every prompt, and per layer a linear probe of prefix identity
(p0.probe, 5 task folds, 1000 within-task permutations, run on the GPU); in completion format the post model is also
run with the A6 steering vector at the family's best A6 layer.
Writes results_dir/h2/{family}__h2b.jsonl.gz + __h2b_meta.json, and {family}__h2c.json.
Usage: python scripts/run_h2bc.py --config configs/phase1_pinned.yaml --family olmo2_7b --stage h2b --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import (family_tokenizer, instances, load_config, load_family_model, prepare, require_lineage,
                    results_dir, tokenizer_gate, used_ids, write_jsonl_gz)
from p0 import budget as B
from p0.models import decoder_layers, readout
from p0.patching import safe_to
from p0.patching import _stats
from p0.probe import probe_cv
from p0.scoring import _batches, _pad_left
from run_patching import select


def _log(x):
    return float(np.log(max(x, 1e-300)))


class Runner:
    def __init__(self, model, prompts, fts, pad, device, mt, mb):
        self.model, self.prompts, self.fts, self.pad, self.device = model, prompts, fts, pad, device
        self.batches = list(_batches([len(p) for p in prompts], mt, mb))

    def capture(self, probs=False):
        R, S, Pv = [None] * len(self.prompts), [None] * len(self.prompts), [None] * len(self.prompts)
        for bidx in self.batches:
            ids, mask, pos = _pad_left([self.prompts[i] for i in bidx], self.pad, self.device)
            c = B.capture(self.model, ids, mask, pos, want_heads=False)
            st = _stats(c["logits"], [self.fts[i] for i in bidx], self.device)
            lp = torch.log_softmax(c["logits"].float(), -1)
            for r, i in enumerate(bidx):
                R[i], S[i] = c["resid"][:, r].cpu(), st[r]
                if probs:
                    Pv[i] = lp[r, torch.tensor(self.fts[i], device=lp.device)].exp().cpu().tolist()
        return R, S, Pv

    def run(self, edits_for_batch, probs=False):
        out = {}
        for bidx in self.batches:
            ids, mask, pos = _pad_left([self.prompts[i] for i in bidx], self.pad, self.device)
            logits = B.run_edited(self.model, ids, mask, pos, edits_for_batch(bidx))
            st = _stats(logits, [self.fts[i] for i in bidx], self.device)
            lp = torch.log_softmax(logits.float(), -1) if probs else None
            for r, i in enumerate(bidx):
                out[i] = st[r] if not probs else (st[r], lp[r, torch.tensor(self.fts[i], device=lp.device)].exp().cpu().tolist())
        return out


def probe_mask(prepared, y, groups):
    """Prefix conditions (template indices) whose final prompt token is identical in every task; returns the mask of
    prompts in those conditions and the sorted list of conditions kept."""
    last = {}
    for p, yi, g in zip(prepared, y, groups):
        last.setdefault(int(yi), set()).add(p["ds_prompt"][-1])
    single = {k: next(iter(v)) for k, v in last.items() if len(v) == 1}
    if not single:
        return np.zeros(len(y), bool), []
    vals, cnt = np.unique(list(single.values()), return_counts=True)
    tok = vals[int(np.argmax(cnt))]
    kept = sorted(k for k, v in single.items() if v == tok)
    return np.isin(y, kept), kept


def unit(v):
    return v / v.norm().clamp_min(1e-12)


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()          # P0_RESERVE_MIB: claim the GPU before the weights are read
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--stage", required=True, choices=("h2b", "h2c"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base_device", default=None)
    ap.add_argument("--instances_per_task", type=int, default=None, help="quick tests (writes *_test files)")
    ap.add_argument("--limit_layers", type=int, default=None)
    ap.add_argument("--n_perm", type=int, default=None, help="H2c probe permutations (default h2.n_perm_probe)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    bc, PR, H = cfg["budget"], cfg["preregistered"], cfg.get("h2", {})
    fam, post_key = a.family, cfg["families"][a.family]["main_post"]
    out_dir = results_dir(cfg) / "h2"
    out_dir.mkdir(exist_ok=True)
    sfx = "_test" if a.instances_per_task else ""
    require_lineage(cfg, fam, ["base", post_key])
    tok = family_tokenizer(cfg, fam)
    pad = tok.pad_token_id
    mt, mb = bc["max_tokens"], bc["max_batch"]
    n_rand = int(H.get("n_random", bc["n_random"]))
    tol = PR["valid_mass_tolerance"]
    gen = torch.Generator().manual_seed(cfg["seed"] + 202)
    base_device = a.base_device or a.device
    t0 = time.time()

    if a.stage == "h2b":
        ipt = a.instances_per_task or bc["instances_per_task"]
        disc = select([i for i in instances(cfg) if i.split in bc["discovery_splits"] and i.tier in bc["tiers"]], ipt)
        held = select([i for i in instances(cfg) if i.split in bc["heldout_splits"] and i.tier in bc["tiers"]], ipt)
        ctxs = ("base", "chat", "chat_cue")
        PD = {c: prepare(cfg, fam, tok, c, disc) for c in ctxs}
        PH = {c: prepare(cfg, fam, tok, c, held) for c in ctxs}
        used = set().union(*(used_ids(p, []) for p in list(PD.values()) + list(PH.values())))
        for key in ("base", post_key):
            tokenizer_gate(cfg, fam, key, tok, used, out_dir / f"{fam}__h2b_tokcheck_{key}.json")
        base = load_family_model(cfg, fam, "base", base_device)
        post = load_family_model(cfg, fam, post_key, a.device)
        print(f"[load] {time.time() - t0:.0f}s", flush=True)
        L = len(decoder_layers(post))
        layers = list(range(L if a.limit_layers is None else min(L, a.limit_layers)))
        RD = {(m, c): Runner(base if m == "base" else post, [p["ds_prompt"] for p in PD[c]], [p["ft_ids"] for p in PD[c]],
                             pad, base_device if m == "base" else a.device, mt, mb)
              for m in ("base", "post") for c in ctxs}
        RH = {(m, c): Runner(base if m == "base" else post, [p["ds_prompt"] for p in PH[c]], [p["ft_ids"] for p in PH[c]],
                             pad, base_device if m == "base" else a.device, mt, mb)
              for m in ("base", "post") for c in ctxs}
        hD = {k: RD[k].capture() for k in [("post", "base"), ("post", "chat"), ("post", "chat_cue"), ("base", "base"), ("base", "chat")]}
        mean = lambda k, l: torch.stack([r[l] for r in hD[k][0]]).mean(0)  # noqa: E731
        d = {l: mean(("post", "chat"), l) - mean(("post", "base"), l) for l in layers}
        dc = {l: mean(("post", "chat_cue"), l) - mean(("post", "base"), l) for l in layers}
        db = {l: mean(("base", "chat"), l) - mean(("base", "base"), l) for l in layers}
        coord = lambda k, l, u: float(torch.stack([r[l] for r in hD[k][0]]).mv(u).mean())  # noqa: E731

        def set_coord(l, u, m):
            """(i): edits that set the coordinate along unit u at layer l to m."""
            P = torch.outer(u, u)
            return lambda bidx: [("resid", l, P, (m * u).expand(len(bidx), -1).clone())]

        # discovery: layer choice for (i)
        eff = {}
        clean = hD[("post", "chat")][1]
        for l in layers:
            u = unit(d[l])
            res = RD[("post", "chat")].run(set_coord(l, u, coord(("post", "base"), l, u)))
            e = float(np.mean([_log(res[i][1]) - _log(clean[i][1]) for i in res]))
            v = float(np.mean([res[i][0] - clean[i][0] for i in res]))
            eff[l] = (e, v)
        ok = [l for l in layers if eff[l][1] >= -tol]
        chosen = max(ok or layers, key=lambda l: eff[l][0])
        print(f"[discover] layer {chosen}: effect {eff[chosen][0]:+.3f} nats, dVM {eff[chosen][1]:+.3f}; "
              f"{time.time() - t0:.0f}s", flush=True)

        # held-out
        hH = {k: RH[k].capture() for k in [("post", "base"), ("post", "chat"), ("post", "chat_cue"), ("base", "base")]}
        A6f = results_dir(cfg) / "budget" / f"{fam}__{post_key}__base__discovery.pt"
        A6 = torch.load(A6f, weights_only=False)["basis"] if A6f.exists() else None
        Rcells = {i: {} for i in range(len(held))}

        def put(key, res):
            for i, v in res.items():
                Rcells[i][key] = v
        cos = {}
        d_model = d[layers[0]].shape[0]
        for l in layers:
            u, uc, ub = unit(d[l]), unit(dc[l]), unit(db[l])
            m, mc = coord(("post", "base"), l, u), coord(("post", "base"), l, uc)
            put(f"i|{l}", RH[("post", "chat")].run(set_coord(l, u, m)))
            put(f"icue|{l}", RH[("post", "chat_cue")].run(set_coord(l, uc, mc)))
            hp = hH[("post", "base")][0]; hb = hH[("base", "base")][0]
            I_d = torch.eye(d_model)
            put(f"ii|{l}", RH[("post", "base")].run(lambda bidx: [("resid", l, I_d, torch.stack([hp[i][l] + d[l] for i in bidx]))]))
            put(f"iii|{l}", RH[("base", "base")].run(lambda bidx: [("resid", l, I_d, torch.stack([hb[i][l] + db[l] for i in bidx]))]))
            for r in range(n_rand):
                w = unit(torch.randn(d_model, generator=gen))
                put(f"i_rand{r}|{l}", RH[("post", "chat")].run(set_coord(l, w, coord(("post", "base"), l, w))))
                put(f"icue_rand{r}|{l}", RH[("post", "chat_cue")].run(set_coord(l, w, coord(("post", "base"), l, w))))
                vi, vb = d[l].norm() * w, db[l].norm() * w
                put(f"ii_rand{r}|{l}", RH[("post", "base")].run(lambda bidx: [("resid", l, I_d, torch.stack([hp[i][l] + vi for i in bidx]))]))
                put(f"iii_rand{r}|{l}", RH[("base", "base")].run(lambda bidx: [("resid", l, I_d, torch.stack([hb[i][l] + vb for i in bidx]))]))
            c = {"d_dcue": float(u @ uc), "d_dbase": float(u @ ub), "norm_d": float(d[l].norm()),
                 "norm_dbase": float(db[l].norm()), "m": m}
            if A6 is not None:
                ua, mu = A6[l]["U"][:, 0].float(), A6[l]["mu"].float()
                a6 = (ua @ mu) * ua
                n6 = float(a6.norm())
                c.update(d_u=float(u @ ua), d_mu=float(u @ unit(mu)), norm_a6=n6)
                put(f"a6|{l}", RH[("post", "base")].run(lambda bidx: [("resid", l, I_d, torch.stack([hp[i][l] + a6 for i in bidx]))]))
                for sgn, nm in ((1, "dplus"), (-1, "dminus")):
                    v = sgn * n6 * u
                    put(f"{nm}|{l}", RH[("post", "base")].run(lambda bidx, v=v: [("resid", l, I_d, torch.stack([hp[i][l] + v for i in bidx]))]))
            cos[l] = c
            print(f"[h2b] layer {l} {time.time() - t0:.0f}s", flush=True)
        rows = [dict(uid=held[i].uid, task=held[i].task, template_id=held[i].template_id,
                     post_chat=hH[("post", "chat")][1][i], post_cue=hH[("post", "chat_cue")][1][i],
                     post_comp=hH[("post", "base")][1][i], base_comp=hH[("base", "base")][1][i], cells=Rcells[i])
                for i in range(len(held))]
        write_jsonl_gz(out_dir / f"{fam}__h2b{sfx}.jsonl.gz", rows)
        meta = dict(family=fam, post=post_key, chosen_layer=chosen, discovery_effect={str(l): eff[l] for l in layers},
                    cosines={str(l): cos[l] for l in layers}, d_model=d_model, n_layers=L, n_disc=len(disc),
                    n_held=len(held), a6_file=str(A6f) if A6 is not None else None, seconds=time.time() - t0)
        (out_dir / f"{fam}__h2b_meta{sfx}.json").write_text(json.dumps(meta, indent=1))
        print(f"[done] h2b {fam}: chosen layer {chosen}, {len(held)} held-out prompts, {time.time() - t0:.0f}s", flush=True)
        return

    # ------------------------------------------------------------------------------------------------ h2c
    insts = [i for i in instances(cfg) if i.family == "samanta"]
    if a.instances_per_task:
        keep_tasks = sorted({i.task for i in insts})[:a.instances_per_task]
        insts = [i for i in insts if i.task in keep_tasks]
    y = np.array([int(i.template_id[1:]) for i in insts])
    groups = [i.task for i in insts]
    ctxs = ("base", "chat")
    P = {c: prepare(cfg, fam, tok, c, insts) for c in ctxs}
    used = set().union(*(used_ids(p, []) for p in P.values()))
    for key in ("base", post_key):
        tokenizer_gate(cfg, fam, key, tok, used, out_dir / f"{fam}__h2c_tokcheck_{key}.json")
    base = load_family_model(cfg, fam, "base", base_device)
    post = load_family_model(cfg, fam, post_key, a.device)
    print(f"[load] {time.time() - t0:.0f}s", flush=True)
    L = len(decoder_layers(post))
    layers = list(range(L if a.limit_layers is None else min(L, a.limit_layers)))
    n_perm = a.n_perm or int(H.get("n_perm_probe", 1000))
    out = {"family": fam, "post": post_key, "uids": [i.uid for i in insts], "tasks": groups, "prefix": y.tolist(),
           "ft_ids": {c: [p["ft_ids"] for p in P[c]] for c in ctxs}, "probs": {}, "stats": {}, "probe": {},
           "probe_lens": {}}
    U = sorted({t for c in ctxs for p in P[c] for t in p["ft_ids"]})     # every valid first token, all tasks
    for mname, model, dev in (("base", base, base_device), ("post", post, a.device)):
        for c in ctxs:
            R = Runner(model, [p["ds_prompt"] for p in P[c]], [p["ft_ids"] for p in P[c]], pad, dev, mt, mb)
            res, st, pv = R.capture(probs=True)
            out["probs"][f"{mname}|{c}"] = pv
            out["stats"][f"{mname}|{c}"] = st
            # Probe only the prefix conditions whose final prompt token is the same in every task (PREREG_H2,
            # amendment H2c.1): the final token is part of the prefix, so with different final tokens the prefix can
            # be read off the current token itself (quick test: accuracy 1.0 at layer 0 in every model and format).
            keep_m, labels = probe_mask(P[c], y, groups)
            yk = np.unique(y[keep_m], return_inverse=True)[1]
            gk = [g for g, k in zip(groups, keep_m) if k]
            idx = torch.tensor(np.where(keep_m)[0])
            pr = {"_conditions": labels}
            pl = {"_conditions": labels, "_n_tokens": len(U)}
            Ut = torch.tensor(U)
            for l in layers:
                X = torch.stack([res[i][l] for i in idx.tolist()])
                pr[str(l)] = probe_cv(X.to(a.device), yk, gk, n_perm=n_perm, seed=cfg["seed"] + l)
                # amendment H2c.1: the same probe on the logit-lens log-probabilities of every valid first token of
                # the Samanta tasks (the part of the residual that can move the answer), at every layer
                with torch.no_grad():
                    z = readout(model, safe_to(X, dev)[:, None, :])[:, -1, :][:, Ut.to(dev)].float()
                    z = torch.log_softmax(z, -1)
                pl[str(l)] = probe_cv(z.to(a.device), yk, gk, n_perm=n_perm, seed=cfg["seed"] + 1000 + l)
            out["probe"][f"{mname}|{c}"] = pr
            out["probe_lens"][f"{mname}|{c}"] = pl
            best = max((k for k in pr if not k.startswith("_")), key=lambda k: pr[k]["acc"])
            print(f"[h2c] {mname}/{c}: best probe layer {best} acc {pr[best]['acc']:.3f} (chance {pr[best]['chance']:.3f}, "
                  f"p {pr[best]['p']:.3g}); {time.time() - t0:.0f}s", flush=True)
    # A6 steering at the family's best A6 layer (completion format)
    A6f = results_dir(cfg) / "budget" / f"{fam}__{post_key}__base__discovery.pt"
    Sf = results_dir(cfg) / "analysis_budget" / "summary_budget.json"
    if A6f.exists() and Sf.exists():
        scr = json.loads(Sf.read_text())["screens"].get(f"{fam}__{post_key}__base")
        if scr:
            R1 = [r for r in scr["rank"] if r["k"] == 1 and r["steer_dvm"] >= -tol]
            lbest = max(R1, key=lambda r: r["steer_recovery"])["layer"]
            Ab = torch.load(A6f, weights_only=False)["basis"][lbest]
            ua, mu = Ab["U"][:, 0].float(), Ab["mu"].float()
            a6 = (ua @ mu) * ua
            R = Runner(post, [p["ds_prompt"] for p in P["base"]], [p["ft_ids"] for p in P["base"]], pad, a.device, mt, mb)
            hp, _, _ = R.capture()
            I_d = torch.eye(a6.shape[0])
            res = R.run(lambda bidx: [("resid", lbest, I_d, torch.stack([hp[i][lbest] + a6 for i in bidx]))], probs=True)
            out["a6_layer"] = lbest
            out["probs"]["post_a6|base"] = [res[i][1] for i in range(len(insts))]
            out["stats"]["post_a6|base"] = [res[i][0] for i in range(len(insts))]
    out["seconds"] = time.time() - t0
    (out_dir / f"{fam}__h2c{sfx}.json").write_text(json.dumps(out))
    print(f"[done] h2c {fam}: {len(insts)} prompts, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
