"""Analysis of A8 (preregistration/PREREG_A8.md). Writes results_dir/analysis_pareto/summary_pareto.json.

Per family and context, with log N1 over the valid first tokens as diversity and the valid first-token mass (VM) as
validity, means over prompts:
  frontier   every grid point of every method on the select and test sets (random directions: mean over the
             directions, per prompt)
  selection  on the select set, each method's operating point is the grid point with the largest mean log N1 among
             those whose mean VM is at least the post-trained model's mean VM minus the tolerance (the unmodified
             model, alpha = 0 or T = 1, is always feasible)
  test       on the test set, per prompt, the paired difference of log N1 between the steering operating point and
             (primary) the temperature operating point, (secondary) the min-p operating point, (control) random
             directions at the same alpha; task means; one-sided t test (p0.cluster); Holm over the primary families
  criterion  completion format, primary family: Holm-corrected p < alpha_test against temperature, and the steering
             point's mean VM on the test set at least VM(post) minus the tolerance
Also reported per chosen point: gain in log N1 over the post-trained model, fraction of the base-minus-post gap
recovered (prompts with a gap of at least a7.min_gap), change of VM, and the same on the single-answer set.
Usage: python scripts/analyze_pareto.py --config configs/pareto.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import re
import zlib

import numpy as np

from analyze import holm
from common import load_config, read_jsonl_gz, results_dir
from p0.cluster import paired as _paired


def paired(d, tasks, n_boot, rng):
    d = np.asarray(d, float)
    ok = np.isfinite(d)
    r = _paired(d[ok], [t for t, k in zip(tasks, ok) if k], n_boot, rng)
    r["n_dropped"] = int((~ok).sum())
    from p0.cluster import task_means
    r["n_tasks_positive"] = int((np.asarray(task_means(d[ok], [t for t, k in zip(tasks, ok) if k])) > 0).sum())
    return r


NAN_LOGN1 = 0.0   # amendment A8.1: a prompt where min-p removes every valid first token counts as log N1 = 0


def lg(x):
    return math.log(max(x, 1e-300)) if x == x else NAN_LOGN1


def method_of(name: str) -> str:
    return re.match(r"(steer|temp|minp|combo|rand)", name).group(1)


def cell_arrays(rows, names_of_rand):
    """dict cell -> (logN1 [n], vm [n]); random directions averaged per prompt into 'rand_a{a}'."""
    out = {}
    names = sorted(rows[0]["cells"])
    for nm in names:
        if nm.startswith("rand"):
            continue
        out[nm] = (np.array([lg(r["cells"][nm][1]) for r in rows]), np.array([r["cells"][nm][0] for r in rows]))
    for a, ks in names_of_rand.items():
        out[f"rand_a{a}"] = (np.array([np.mean([lg(r["cells"][k][1]) for k in ks]) for r in rows]),
                             np.array([np.mean([r["cells"][k][0] for k in ks]) for r in rows]))
    return out


def rand_groups(rows):
    g = {}
    for nm in rows[0]["cells"]:
        m = re.match(r"rand(\d+)_a(.+)$", nm)
        if m:
            g.setdefault(m.group(2), []).append(nm)
    return g


def select(cells, vm_post, tol):
    """Operating point per method: max mean logN1 subject to mean VM >= vm_post - tol."""
    best = {}
    for nm, (l, v) in cells.items():
        meth = "rand" if nm.startswith("rand") else method_of(nm)
        if meth == "rand":
            continue
        ml, mv = float(np.nanmean(l)), float(np.mean(v))
        if mv >= vm_post - tol - 1e-12 and (meth not in best or ml > best[meth][1]):
            best[meth] = (nm, ml, mv)
    return {k: v[0] for k, v in best.items()}


def alpha_of(nm):
    m = re.match(r"(?:steer|combo)_a([^_]+)", nm)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--nan_logn1", default="zero", choices=("zero", "drop"),
                    help="A8.1: prompts where min-p keeps no valid first token: log N1 = 0 (registered analysis "
                         "left them undefined) or drop them from every comparison")
    a = ap.parse_args()
    global NAN_LOGN1
    NAN_LOGN1 = 0.0 if a.nan_logn1 == "zero" else float("nan")
    cfg = load_config(a.config)
    PC, A7 = cfg["pareto"], cfg["a7"]
    tol, alpha, min_gap = PC["tolerance"], PC["alpha_test"], A7["min_gap"]
    rd = results_dir(cfg)
    out = {"tolerance": tol, "alpha": alpha, "families": {}, "seeding": "default_rng([seed, crc32(family|context)])",
           "nan_logn1": a.nan_logn1}
    for fam in A7["layers"]:
        f = rd / "pareto" / f"{fam}__pareto.jsonl.gz"
        if not f.exists():
            print(f"[skip] {fam}: no results", flush=True)
            continue
        rows = list(read_jsonl_gz(f))
        out["families"][fam] = {}
        for ctx in sorted({r["context"] for r in rows}):
            rng = np.random.default_rng([cfg["seed"], zlib.crc32(f"{fam}|{ctx}".encode())])
            R = {s: [r for r in rows if r["context"] == ctx and r["set"] == s] for s in ("select", "test", "single")}
            rg = rand_groups(R["select"])
            C = {s: cell_arrays(R[s], rg) for s in R if R[s]}
            post = {s: (np.array([lg(r["post_clean"][1]) for r in R[s]]), np.array([r["post_clean"][0] for r in R[s]]))
                    for s in R if R[s]}
            base = {s: (np.array([lg(r["base"][1]) for r in R[s]]), np.array([r["base"][0] for r in R[s]]))
                    for s in R if R[s]}
            vm_post_sel = float(np.mean(post["select"][1]))
            vm_post_test = float(np.mean(post["test"][1]))
            ops = select(C["select"], vm_post_sel, tol)
            tasks = [r["task"] for r in R["test"]]
            gap = base["test"][0] - post["test"][0]
            gsel = gap >= min_gap
            E = {"vm_post": {"select": vm_post_sel, "test": vm_post_test},
                 "logn1_post": {s: float(np.mean(post[s][0])) for s in post},
                 "logn1_base": {s: float(np.mean(base[s][0])) for s in base},
                 "vm_base": {s: float(np.mean(base[s][1])) for s in base},
                 "n_prompts": {s: len(R[s]) for s in R}, "n_tasks_test": len(set(tasks)),
                 "frontier": {s: {nm: [float(np.nanmean(l)), float(np.mean(v))] for nm, (l, v) in C[s].items()}
                              for s in C},
                 "operating_points": {}, "tests": {}}
            for meth, nm in ops.items():
                l, v = C["test"][nm]
                d = l - post["test"][0]
                pt = {"cell": nm, "select_logn1": float(np.nanmean(C["select"][nm][0])),
                      "select_vm": float(np.mean(C["select"][nm][1])),
                      "gain": float(np.nanmean(d)), "dvm": float(np.mean(v) - vm_post_test),
                      "recovery": float(np.nansum(d[gsel]) / gap[gsel].sum()) if gsel.any() else None,
                      "gain_ci": paired(d, tasks, a.n_boot, rng)["ci_task"]}
                if "single" in C:
                    ls, vs = C["single"][nm]
                    pt["single_gain"] = float(np.nanmean(ls - post["single"][0]))
                    pt["single_dvm"] = float(np.mean(vs - post["single"][1]))
                E["operating_points"][meth] = pt
            s_nm = ops.get("steer")
            ls = C["test"][s_nm][0]
            for other in ("temp", "minp"):
                if other in ops:
                    E["tests"][f"steer_vs_{other}"] = paired(ls - C["test"][ops[other]][0], tasks, a.n_boot, rng)
            al = alpha_of(s_nm)
            if al is not None and f"rand_a{al}" in C["test"]:
                E["tests"]["steer_vs_random"] = paired(ls - C["test"][f"rand_a{al}"][0], tasks, a.n_boot, rng)
            out["families"][fam][ctx] = E
    prim = [f for f in PC["primary"] if f in out["families"] and "base" in out["families"][f]]
    for key in ("steer_vs_temp", "steer_vs_minp"):
        ps = [out["families"][f]["base"]["tests"][key]["t_task"] for f in prim if key in out["families"][f]["base"]["tests"]]
        if len(ps) == len(prim) and prim:
            for f, p in zip(prim, holm(ps)):
                out["families"][f]["base"]["tests"][key]["p_holm"] = float(p)
    for f in prim:
        E = out["families"][f]["base"]
        t = E["tests"].get("steer_vs_temp", {})
        sp = E["operating_points"]["steer"]
        E["a8"] = bool(t.get("p_holm", 1) < alpha and sp["dvm"] >= -tol)
    od = rd / "analysis_pareto"
    od.mkdir(exist_ok=True)
    (od / f"summary_pareto{'' if a.nan_logn1 == 'zero' else '_drop'}.json").write_text(json.dumps(out, indent=1))
    for fam, D in out["families"].items():
        for ctx, E in D.items():
            o = E["operating_points"]
            t = E["tests"]
            print(f"A8 {fam}|{ctx}: steer {o['steer']['cell']} gain {o['steer']['gain']:+.3f} dvm {o['steer']['dvm']:+.3f}; "
                  f"temp {o['temp']['cell']} gain {o['temp']['gain']:+.3f} dvm {o['temp']['dvm']:+.3f}; "
                  f"minp {o['minp']['cell']} gain {o['minp']['gain']:+.3f}; "
                  f"vs temp t p {t.get('steer_vs_temp', {}).get('t_task', float('nan')):.2g} "
                  f"Holm {t.get('steer_vs_temp', {}).get('p_holm', float('nan')):.2g}; A8 {E.get('a8')}", flush=True)


if __name__ == "__main__":
    main()
