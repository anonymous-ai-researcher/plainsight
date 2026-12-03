"""Analysis of A7 (preregistration/PREREG_A7.md). Writes results_dir/analysis_a7/summary_a7.json.

Prompts with a gap of at least min_gap nats (as A6). Per family and cell:
  recovery   mean change of log N1 (first tokens of valid answers) over the mean gap, with a percentile interval from
             resampling tasks (ratio of means recomputed in each resample)
  dvm        mean change of valid mass
  test       per prompt, the paired difference of log N1 against each control (steer: mean of the random
             directions; a4: mean of the random directions, and another task's donor); task means; one-sided
             one-sample t-test (p0.cluster.t_task); for a4 the larger p of the two controls. Holm over the primary
             families of the cell (steer: OLMo 2 7B, Tulu 3 8B, Qwen2.5 7B; a4: OLMo 2 7B, Qwen2.5 7B).
  criterion  recovery >= 0.5, dvm >= -tolerance, Holm-corrected p < alpha (the A6 criterion with the task as unit)
Also reported: the exact task sign-flip p, the task interval of the paired difference, and each task's recovery.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib

import numpy as np

from analyze import holm
from common import load_config, read_jsonl_gz, results_dir
from p0.cluster import paired, task_means


def lg(x):
    return math.log(max(x, 1e-300))


def rec_ci(d, g, tasks, n_boot, rng):
    T = sorted(set(tasks))
    t = np.asarray(tasks)
    sd = np.array([d[t == k].sum() for k in T]); sg = np.array([g[t == k].sum() for k in T])
    idx = rng.integers(0, len(T), size=(n_boot, len(T)))
    b = sd[idx].sum(1) / sg[idx].sum(1)
    return {"est": float(d.sum() / g.sum()), "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975))}


def cell(rows, name, controls, n_rand, n_boot, rng):
    tasks = [r["task"] for r in rows]
    clean = np.array([lg(r["post_clean"][1]) for r in rows])
    g = np.array([lg(r["base"][1]) for r in rows]) - clean
    x = np.array([lg(r["cells"][name][1]) for r in rows])
    out = {"recovery": rec_ci(x - clean, g, tasks, n_boot, rng),
           "dvm": float(np.mean([r["cells"][name][0] - r["post_clean"][0] for r in rows]))}
    tests = {}
    for c in controls:
        y = (np.array([np.mean([lg(r["cells"][f"{c}{k}"][1]) for k in range(n_rand)]) for r in rows]) if c.endswith("rand")
             else np.array([lg(r["cells"][c][1]) for r in rows]))
        tests[c] = paired(x - y, tasks, n_boot, rng)
        tests[c]["control_recovery"] = float((y - clean).mean() / g.mean())
        tests[c]["n_tasks_positive"] = int(np.sum(task_means(x - y, tasks) > 0))
    out["controls"] = tests
    out["t_task"] = max(t["t_task"] for t in tests.values())
    out["flip_task"] = max(t["flip_task"] for t in tests.values())
    T = sorted(set(tasks)); ta = np.asarray(tasks)
    out["per_task_recovery"] = {k: float((x - clean)[ta == k].mean() / g[ta == k].mean()) for k in T}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_boot", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    A7, PR = cfg["a7"], cfg["preregistered"]
    nb = a.n_boot or cfg["analysis"]["n_boot"]
    tol, alpha, min_gap = PR["valid_mass_tolerance"], A7["alpha"], A7["min_gap"]
    S = {"n_boot": nb, "families": {}}
    for fam in A7["layers"]:
        f = results_dir(cfg) / "a7" / f"{fam}__a7.jsonl.gz"
        if not f.exists():
            print(f"[missing] {f.name}", flush=True)
            continue
        rows = [r for r in read_jsonl_gz(f) if lg(r["base"][1]) - lg(r["post_clean"][1]) >= min_gap]
        rng = np.random.default_rng([cfg["seed"], zlib.crc32(fam.encode())])
        meta = json.loads((results_dir(cfg) / "a7" / f"{fam}__a7_meta.json").read_text())
        S["families"][fam] = {"n_prompts": len(rows), "n_tasks": len({r["task"] for r in rows}),
                              "steer_layer": meta["steer_layer"], "a4_layer": meta["a4_layer"],
                              "steer": cell(rows, "steer", ["steer_rand"], A7["n_random"], nb, rng),
                              "a4": cell(rows, "a4", ["a4_rand", "a4_cross"], A7["n_random"], nb, rng)}
    for kind in ("steer", "a4"):
        prim = [f for f in A7["primary"][kind] if f in S["families"]]
        for f, p in zip(prim, holm([S["families"][f][kind]["t_task"] for f in prim])):
            c = S["families"][f][kind]
            c["p_holm"] = p
            c["a7"] = bool(c["recovery"]["est"] >= 0.5 and c["dvm"] >= -tol and p < alpha)
        for f in S["families"]:
            c = S["families"][f][kind]
            c.setdefault("primary", f in prim)
            print(f"{f} {kind}: n={S['families'][f]['n_prompts']} ({S['families'][f]['n_tasks']} tasks) recovery "
                  f"{c['recovery']['est']:.3f} [{c['recovery']['lo']:.3f}, {c['recovery']['hi']:.3f}] dVM {c['dvm']:+.3f} "
                  f"t {c['t_task']:.2g} flip {c['flip_task']:.2g} Holm {c.get('p_holm', float('nan')):.2g} "
                  f"A7 {c.get('a7')}", flush=True)
    od = results_dir(cfg) / "analysis_a7"
    od.mkdir(exist_ok=True)
    (od / "summary_a7.json").write_text(json.dumps(S, indent=1))
    print("[done] A7 analysis", flush=True)


if __name__ == "__main__":
    main()
