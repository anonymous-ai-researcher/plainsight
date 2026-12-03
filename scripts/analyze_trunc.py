"""Analysis of A13 (preregistration/PREREG_A13_A15.md). Writes results_dir/analysis_trunc/summary_trunc.json.

Per family and context, as A8 (scripts/analyze_pareto.py): each method's operating point is the grid point with the
largest mean log N1 on the select set among those whose mean valid mass is at least the post-trained model's minus
the tolerance; it is judged on the test set (A7 confirmation tasks). Prompts where a truncation sampler keeps no valid
first token count as log N1 = 0 (amendment A8.1, registered here in advance).
Tests on the test set (per-prompt paired differences of log N1, task means, one-sided t test over tasks, p0.cluster):
  topp_vs_temp, topk_vs_temp     prediction (i): each truncation sampler beats temperature (Holm over the primary
                                 families, completion format)
  minp_vs_topk                   prediction (ii): min-p beats top-k (Holm over the primary families)
  minp_vs_topp                   no directional prediction: two-sided p (2 min(p, 1 - p)), Holm over the primary families
  steer_vs_topp, steer_vs_topk, steer_vs_temp, steer_vs_minp   reported, two-sided
Mechanism (reported, test set, operating points of the truncation samplers): the mean share of the alternatives kept
(alternatives: valid first tokens with at least a13.alt_share of the base model's valid first-token mass, prompts with
at least two) and the share of prompts whose most likely invalid token is kept.
Usage: python scripts/analyze_trunc.py --config configs/robust.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import re
import zlib

import numpy as np

from analyze import holm
from analyze_pareto import paired
from common import load_config, read_jsonl_gz, results_dir

METHODS = ("steer", "temp", "minp", "topp", "topk")


def lg(x):
    return math.log(max(x, 1e-300)) if x == x else 0.0


def method_of(name: str) -> str:
    return re.match(r"(steer|temp|minp|topp|topk)", name).group(1)


def arrays(rows):
    return {nm: (np.array([lg(r["cells"][nm][1]) for r in rows]), np.array([r["cells"][nm][0] for r in rows]))
            for nm in sorted(rows[0]["cells"])}


def select(C, vm_post, tol):
    best = {}
    for nm, (l, v) in C.items():
        m = method_of(nm)
        ml, mv = float(np.mean(l)), float(np.mean(v))
        if mv >= vm_post - tol - 1e-12 and (m not in best or ml > best[m][1]):
            best[m] = (nm, ml, mv)
    return {k: v[0] for k, v in best.items()}


def alternatives(row, share):
    lb = np.asarray(row["base_lp_ft"], float)
    q = np.exp(lb - lb.max())
    q /= q.sum()
    return [i for i in range(len(q)) if q[i] >= share]


def mechanism(rows, nm, share):
    kept, inv = [], []
    for r in rows:
        c = r["cells"][nm]
        if len(c) < 4:
            return None
        A = alternatives(r, share)
        if len(A) >= 2:
            kept.append(np.mean([(c[2] >> i) & 1 for i in A]))
        inv.append(c[3])
    return {"alt_kept": float(np.mean(kept)) if kept else None, "n_alt_prompts": len(kept),
            "invalid_kept": float(np.mean(inv))}


def two_sided(r):
    r = dict(r)
    r["p_two"] = float(min(1.0, 2 * min(r["t_task"], 1 - r["t_task"])))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    C13, A7 = cfg["a13"], cfg["a7"]
    tol, alpha, min_gap = C13["tolerance"], C13["alpha_test"], A7["min_gap"]
    rd = results_dir(cfg)
    out = {"tolerance": tol, "alpha": alpha, "alt_share": C13["alt_share"], "families": {},
           "seeding": "default_rng([seed, crc32(family|context|a13)])"}
    for fam in A7["layers"]:
        f = rd / "trunc" / f"{fam}__trunc.jsonl.gz"
        if not f.exists():
            print(f"[skip] {fam}: no results", flush=True)
            continue
        rows = list(read_jsonl_gz(f))
        out["families"][fam] = {}
        for ctx in sorted({r["context"] for r in rows}):
            rng = np.random.default_rng([cfg["seed"], zlib.crc32(f"{fam}|{ctx}|a13".encode())])
            R = {s: [r for r in rows if r["context"] == ctx and r["set"] == s] for s in ("select", "test", "single")}
            Cs = {s: arrays(R[s]) for s in R if R[s]}
            post = {s: (np.array([lg(r["post_clean"][1]) for r in R[s]]), np.array([r["post_clean"][0] for r in R[s]]))
                    for s in R if R[s]}
            base = {s: (np.array([lg(r["base"][1]) for r in R[s]]), np.array([r["base"][0] for r in R[s]]))
                    for s in R if R[s]}
            vm_sel, vm_test = float(np.mean(post["select"][1])), float(np.mean(post["test"][1]))
            ops = select(Cs["select"], vm_sel, tol)
            tasks = [r["task"] for r in R["test"]]
            gap = base["test"][0] - post["test"][0]
            gsel = gap >= min_gap
            E = {"vm_post": {"select": vm_sel, "test": vm_test},
                 "logn1_post": {s: float(np.mean(post[s][0])) for s in post},
                 "logn1_base": {s: float(np.mean(base[s][0])) for s in base},
                 "vm_base": {s: float(np.mean(base[s][1])) for s in base},
                 "n_prompts": {s: len(R[s]) for s in R}, "n_tasks_test": len(set(tasks)),
                 "frontier": {s: {nm: [float(np.mean(l)), float(np.mean(v))] for nm, (l, v) in Cs[s].items()}
                              for s in Cs},
                 "operating_points": {}, "tests": {}}
            for m, nm in ops.items():
                l, v = Cs["test"][nm]
                d = l - post["test"][0]
                pt = {"cell": nm, "select_logn1": float(np.mean(Cs["select"][nm][0])),
                      "select_vm": float(np.mean(Cs["select"][nm][1])), "gain": float(np.mean(d)),
                      "dvm": float(np.mean(v) - vm_test),
                      "recovery": float(np.sum(d[gsel]) / gap[gsel].sum()) if gsel.any() else None,
                      "gain_ci": paired(d, tasks, a.n_boot, rng)["ci_task"]}
                if "single" in Cs:
                    pt["single_gain"] = float(np.mean(Cs["single"][nm][0] - post["single"][0]))
                    pt["single_dvm"] = float(np.mean(Cs["single"][nm][1] - post["single"][1]))
                if m in ("minp", "topp", "topk"):
                    pt["mechanism"] = mechanism(R["test"], nm, C13["alt_share"])
                E["operating_points"][m] = pt
            L = {m: Cs["test"][nm][0] for m, nm in ops.items()}
            for x, y, two in (("topp", "temp", False), ("topk", "temp", False), ("minp", "topk", False),
                              ("minp", "topp", True), ("steer", "topp", True), ("steer", "topk", True),
                              ("steer", "temp", True), ("steer", "minp", True)):
                if x in L and y in L:
                    r = paired(L[x] - L[y], tasks, a.n_boot, rng)
                    E["tests"][f"{x}_vs_{y}"] = two_sided(r) if two else r
            out["families"][fam][ctx] = E
    prim = [f for f in C13["primary"] if f in out["families"] and "base" in out["families"][f]]
    for key, field in (("topp_vs_temp", "t_task"), ("topk_vs_temp", "t_task"), ("minp_vs_topk", "t_task"),
                       ("minp_vs_topp", "p_two"), ("steer_vs_topp", "p_two"), ("steer_vs_topk", "p_two")):
        ps = [out["families"][f]["base"]["tests"].get(key, {}).get(field) for f in prim]
        if prim and all(p is not None for p in ps):
            for f, p in zip(prim, holm(ps)):
                out["families"][f]["base"]["tests"][key]["p_holm"] = float(p)
    pred = {}
    for key in ("topp_vs_temp", "topk_vs_temp", "minp_vs_topk"):
        ok = [out["families"][f]["base"]["tests"].get(key, {}).get("p_holm", 1) < alpha for f in prim]
        pred[key] = {"held_in": int(sum(ok)), "of": len(prim)}
    out["predictions"] = pred
    od = rd / "analysis_trunc"
    od.mkdir(exist_ok=True)
    (od / "summary_trunc.json").write_text(json.dumps(out, indent=1))
    for fam, D in out["families"].items():
        for ctx, E in D.items():
            o = E["operating_points"]
            print(f"A13 {fam}|{ctx}: " + "; ".join(f"{m} {o[m]['cell']} gain {o[m]['gain']:+.3f} dvm {100 * o[m]['dvm']:+.1f}"
                                                   for m in METHODS if m in o), flush=True)
    print("predictions:", json.dumps(pred), flush=True)


if __name__ == "__main__":
    main()
