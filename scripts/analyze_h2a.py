"""Analysis of H2a (conjugate prompts; config section h2a, preregistration/PREREG_H2.md).

For each family f (base and main post-trained checkpoint), language L, tier t, and context c, over the English
instances that have a conjugate in L (same task and template):
  G_en(i) = log N1(base, en, i) - log N1(post, en, i),  G_L(i) likewise on the conjugate instance,
  dG(i)   = G_L(i) - G_en(i).
Reported: mean G_en, G_L, dG with hierarchical bootstrap intervals (tasks, then instances), the mean valid mass of both
models in both languages, and a one-sided sign-flip test of mean dG < 0 (n_perm flips; one random stream per cell,
seeded by (seed, crc32(cell))). In the primary context the p-values are Holm-corrected over the languages x tiers of
each family; H2a holds for (f, L, t) if the corrected p < alpha and the post-trained model's mean valid mass in L is at
least min_vm_ratio times its English valid mass (otherwise "not evaluable").
Writes results_dir/analysis_h2/summary_h2a.json.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib

import numpy as np

from analyze import hboot, holm
from analyze_budget import signflip_p
from common import load_config, read_jsonl_gz, results_dir


def lnN(r):
    return math.log(r["N1"])


def load(path):
    return {r["uid"]: r for r in read_jsonl_gz(path)} if path.exists() else None


def cell(be, pe, bL, pL, L, tier, n_perm, n_boot, rng):
    rows = []
    for uid, b in be.items():
        if b["tier"] != tier:
            continue
        k = f"{L}:{uid}"
        if uid not in pe or k not in bL or k not in pL:
            continue
        ge = lnN(b) - lnN(pe[uid])
        gL = lnN(bL[k]) - lnN(pL[k])
        rows.append(dict(task=b["task"], ge=ge, gL=gL, d=gL - ge, vm_be=b["valid_mass"], vm_pe=pe[uid]["valid_mass"],
                         vm_bL=bL[k]["valid_mass"], vm_pL=pL[k]["valid_mass"]))
    if not rows:
        return None
    out = {"n": len(rows), "n_tasks": len({r["task"] for r in rows})}
    for key in ("ge", "gL", "d"):
        out[key] = hboot(rows, {"x": lambda r, key=key: r[key]}, lambda m: m["x"], n_boot, rng)
    for key in ("vm_be", "vm_pe", "vm_bL", "vm_pL"):
        out[key] = float(np.mean([r[key] for r in rows]))
    out["vm_ratio_post"] = out["vm_pL"] / out["vm_pe"] if out["vm_pe"] > 0 else float("nan")
    out["p"] = signflip_p([-r["d"] for r in rows], n_perm, rng)          # H: mean dG < 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_perm", type=int, default=None)
    ap.add_argument("--n_boot", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    h = cfg["h2a"]
    n_perm = a.n_perm or h["n_perm"]
    n_boot = a.n_boot or cfg["analysis"]["n_boot"]
    rdir = results_dir(cfg)
    S = {"n_perm": n_perm, "n_boot": n_boot, "cells": {}, "verdict": {}}
    for fam in h["families"]:
        post = cfg["families"][fam]["main_post"]
        for ctx in cfg["contexts"]:
            be = load(rdir / "scores" / f"{fam}__base__{ctx}.jsonl.gz")
            pe = load(rdir / "scores" / f"{fam}__{post}__{ctx}.jsonl.gz")
            if be is None or pe is None:
                print(f"[missing] English scores of {fam}/{ctx}", flush=True)
                continue
            for L in h["langs"]:
                bL = load(rdir / "scores_h2" / f"{fam}__base__{ctx}__{L}.jsonl.gz")
                pL = load(rdir / "scores_h2" / f"{fam}__{post}__{ctx}__{L}.jsonl.gz")
                if bL is None or pL is None:
                    print(f"[missing] {fam}/{ctx}/{L}", flush=True)
                    continue
                for t in h["tiers"]:
                    key = f"{fam}|{ctx}|{L}|t{t}"
                    rng = np.random.default_rng([cfg["seed"], zlib.crc32(key.encode())])
                    c = cell(be, pe, bL, pL, L, t, n_perm, n_boot, rng)
                    if c is not None:
                        S["cells"][key] = c
                        print(f"{key}: n={c['n']} G_en {c['ge']['est']:.3f} G_L {c['gL']['est']:.3f} "
                              f"dG {c['d']['est']:.3f} [{c['d']['lo']:.3f}, {c['d']['hi']:.3f}] p {c['p']:.2g} "
                              f"VM post {c['vm_pe']:.2f}->{c['vm_pL']:.2f}", flush=True)
        for ctx in (h["primary_context"], h["robustness_context"]):
            keys = [k for k in S["cells"] if k.startswith(f"{fam}|{ctx}|")]
            if not keys:
                continue
            adj = holm([S["cells"][k]["p"] for k in keys])
            for k, p in zip(keys, adj):
                c = S["cells"][k]
                c["p_holm"] = p
                ok_vm = c["vm_ratio_post"] >= h["min_vm_ratio"]
                c["evaluable"] = bool(ok_vm)
                c["h2a"] = bool(ok_vm and p < h["alpha"]) if ok_vm else None
                if ctx == h["primary_context"]:
                    S["verdict"][k] = c["h2a"]
    od = rdir / "analysis_h2"
    od.mkdir(exist_ok=True)
    (od / "summary_h2a.json").write_text(json.dumps(S, indent=1))
    print(f"[done] {len(S['cells'])} cells; H2a verdicts (primary context): "
          f"{sum(v is True for v in S['verdict'].values())} hold, {sum(v is False for v in S['verdict'].values())} "
          f"do not, {sum(v is None for v in S['verdict'].values())} not evaluable", flush=True)


if __name__ == "__main__":
    main()
