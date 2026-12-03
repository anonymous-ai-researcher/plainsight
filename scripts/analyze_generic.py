"""Analysis of A14 (preregistration/PREREG_A13_A15.md). Writes results_dir/analysis_generic/summary_generic.json.

Per family (completion format): operating points of the registered direction (steer) and of the generic direction
(gen) chosen on the select set with the A8 rule; random directions averaged per prompt ('rand_a{a}').
Tests on the test set (paired differences of log N1, task means, one-sided t test over tasks, p0.cluster):
  steer_vs_gen     prediction (i): the registered direction beats the generic one at their operating points (Holm over
                   the primary families)
  gen_vs_random    reported: the generic direction against random directions at the generic direction's strength
  steer_vs_random  reported, as A8
Also: recovery of the gap (prompts with a gap of at least a7.min_gap), change of valid mass, cos(v, v_g) with the
99th percentile of |cos| for random directions, |v_g| / |v|.
Usage: python scripts/analyze_generic.py --config configs/robust.yaml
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


def lg(x):
    return math.log(max(x, 1e-300)) if x == x else 0.0


def arrays(rows):
    out, rg = {}, {}
    for nm in sorted(rows[0]["cells"]):
        m = re.match(r"rand(\d+)_a(.+)$", nm)
        if m:
            rg.setdefault(m.group(2), []).append(nm)
            continue
        out[nm] = (np.array([lg(r["cells"][nm][1]) for r in rows]), np.array([r["cells"][nm][0] for r in rows]))
    for a, ks in rg.items():
        out[f"rand_a{a}"] = (np.array([np.mean([lg(r["cells"][k][1]) for k in ks]) for r in rows]),
                             np.array([np.mean([r["cells"][k][0] for k in ks]) for r in rows]))
    return out


def select(C, vm_post, tol):
    best = {}
    for nm, (l, v) in C.items():
        m = nm.split("_a")[0]
        if m == "rand":
            continue
        ml, mv = float(np.mean(l)), float(np.mean(v))
        if mv >= vm_post - tol - 1e-12 and (m not in best or ml > best[m][1]):
            best[m] = (nm, ml, mv)
    return {k: v[0] for k, v in best.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    C14, A7 = cfg["a14"], cfg["a7"]
    tol, alpha, min_gap = C14["tolerance"], C14["alpha_test"], A7["min_gap"]
    rd = results_dir(cfg)
    out = {"tolerance": tol, "alpha": alpha, "families": {}}
    for fam in A7["layers"]:
        f = rd / "generic" / f"{fam}__generic.jsonl.gz"
        if not f.exists():
            print(f"[skip] {fam}: no results", flush=True)
            continue
        meta = json.loads((rd / "generic" / f"{fam}__generic_meta.json").read_text())
        rows = list(read_jsonl_gz(f))
        rng = np.random.default_rng([cfg["seed"], zlib.crc32(f"{fam}|a14".encode())])
        R = {s: [r for r in rows if r["set"] == s] for s in ("select", "test", "single")}
        Cs = {s: arrays(R[s]) for s in R if R[s]}
        post = {s: (np.array([lg(r["post_clean"][1]) for r in R[s]]), np.array([r["post_clean"][0] for r in R[s]]))
                for s in R if R[s]}
        base = {s: (np.array([lg(r["base"][1]) for r in R[s]]), np.array([r["base"][0] for r in R[s]])) for s in R if R[s]}
        vm_sel, vm_test = float(np.mean(post["select"][1])), float(np.mean(post["test"][1]))
        ops = select(Cs["select"], vm_sel, tol)
        tasks = [r["task"] for r in R["test"]]
        gap = base["test"][0] - post["test"][0]
        gsel = gap >= min_gap
        E = {"meta": {k: meta[k] for k in ("layer", "norm_v", "norm_v_g_raw", "cos_v_vg", "cos_null_q99",
                                           "cos_null_mean", "mu_g_along_v", "mu_g_norm", "n_passages",
                                           "n_generic_prompts")},
             "vm_post": {"select": vm_sel, "test": vm_test},
             "logn1_post": {s: float(np.mean(post[s][0])) for s in post},
             "logn1_base": {s: float(np.mean(base[s][0])) for s in base},
             "frontier": {s: {nm: [float(np.mean(l)), float(np.mean(v))] for nm, (l, v) in Cs[s].items()} for s in Cs},
             "operating_points": {}, "tests": {}, "n_tasks_test": len(set(tasks))}
        for m, nm in ops.items():
            l, v = Cs["test"][nm]
            d = l - post["test"][0]
            E["operating_points"][m] = {
                "cell": nm, "gain": float(np.mean(d)), "dvm": float(np.mean(v) - vm_test),
                "recovery": float(np.sum(d[gsel]) / gap[gsel].sum()) if gsel.any() else None,
                "gain_ci": paired(d, tasks, a.n_boot, rng)["ci_task"],
                "single_gain": float(np.mean(Cs["single"][nm][0] - post["single"][0])) if "single" in Cs else None}
            rk = "rand_a" + nm.split("_a")[1]
            if rk in Cs["test"]:
                lr = Cs["test"][rk][0]
                E["operating_points"][m]["random_recovery"] = (float(np.sum((lr - post["test"][0])[gsel]) / gap[gsel].sum())
                                                               if gsel.any() else None)
                E["tests"][f"{m}_vs_random"] = paired(l - lr, tasks, a.n_boot, rng)
        if "steer" in ops and "gen" in ops:
            E["tests"]["steer_vs_gen"] = paired(Cs["test"][ops["steer"]][0] - Cs["test"][ops["gen"]][0], tasks,
                                                a.n_boot, rng)
        out["families"][fam] = E
    prim = [f for f in C14["primary"] if f in out["families"]]
    for key in ("steer_vs_gen", "gen_vs_random", "steer_vs_random"):
        ps = [out["families"][f]["tests"].get(key, {}).get("t_task") for f in prim]
        if prim and all(p is not None for p in ps):
            for f, p in zip(prim, holm(ps)):
                out["families"][f]["tests"][key]["p_holm"] = float(p)
    ok = [out["families"][f]["tests"].get("steer_vs_gen", {}).get("p_holm", 1) < alpha for f in prim]
    out["predictions"] = {"steer_vs_gen": {"held_in": int(sum(ok)), "of": len(prim)}}
    od = rd / "analysis_generic"
    od.mkdir(exist_ok=True)
    (od / "summary_generic.json").write_text(json.dumps(out, indent=1))
    for fam, E in out["families"].items():
        o = E["operating_points"]
        print(f"A14 {fam}: cos {E['meta']['cos_v_vg']:+.3f} (null q99 {E['meta']['cos_null_q99']:.3f}); "
              + "; ".join(f"{m} {o[m]['cell']} rec {o[m]['recovery'] if o[m]['recovery'] is None else round(o[m]['recovery'], 3)} "
                          f"dvm {100 * o[m]['dvm']:+.1f}" for m in ("steer", "gen") if m in o), flush=True)
    print("predictions:", json.dumps(out["predictions"]), flush=True)


if __name__ == "__main__":
    main()
