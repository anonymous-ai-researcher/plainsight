"""Analysis of A11 (preregistration/PREREG_A11.md). Writes results_dir/analysis_gen/summary_gen.json.

Per prompt and method: validity = n_valid / n; diversity = log of the plug-in N1 of the entity distribution of the
valid samples (0 when fewer than one valid sample, i.e. no diversity), and the number of distinct valid entities.
Per family and method: task means with task-resampling intervals. Paired task-level tests (one-sided t, p0.cluster):
steer vs temp (registered; Holm over gen.primary), steer vs minp, steer vs post, and each method vs post in validity.
Agreement with A8: per family, the rank order of the four post-trained methods by mean diversity, compared with their
order by first-token gain in the A8 summary (Spearman over methods, reported).
Usage: python scripts/analyze_gen.py --config configs/gen.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import zlib

import numpy as np
from scipy.stats import spearmanr

from analyze import holm
from common import load_config, read_jsonl_gz, results_dir
from p0.cluster import ci_task, paired, task_means

METHODS = ["base", "post", "steer", "temp", "minp", "temp_all", "minp_all"]


def logn1(counts: dict) -> float:
    c = np.array(list(counts.values()), float)
    if c.sum() <= 0:
        return 0.0
    q = c / c.sum()
    return float(-(q * np.log(q)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--context", default="base", choices=["base", "chat"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    G = cfg["gen"]
    rd = results_dir(cfg)
    S8 = json.loads((rd.parent / G["pareto_results_dir"] / "analysis_pareto" / "summary_pareto.json").read_text())
    ctx = a.context
    tag = "" if ctx == "base" else f"__{ctx}"
    out = {"context": ctx, "families": {}}
    for fam in cfg["a7"]["layers"]:
        f = rd / "gen" / f"{fam}{tag}__gen.jsonl.gz"
        if not f.exists():
            print(f"[skip] {fam}", flush=True)
            continue
        rng = np.random.default_rng([cfg["seed"], zlib.crc32(fam.encode())])
        R = list(read_jsonl_gz(f))
        tasks = [r["task"] for r in R]
        D = {m: np.array([logn1(r["methods"][m]["counts"]) for r in R]) for m in METHODS}
        V = {m: np.array([r["methods"][m]["n_valid"] / r["methods"][m]["n"] for r in R]) for m in METHODS}
        K = {m: np.array([len(r["methods"][m]["counts"]) for r in R]) for m in METHODS}
        E = {"n_prompts": len(R), "methods": {}, "tests": {}}
        for m in METHODS:
            E["methods"][m] = {"logn1": ci_task(task_means(D[m], tasks), a.n_boot, rng),
                               "validity": ci_task(task_means(V[m], tasks), a.n_boot, rng),
                               "distinct": float(K[m].mean())}
        Dt = {m: np.array([logn1(r["methods"][m]["counts_text"]) for r in R]) for m in METHODS}
        E["lenient"] = {m: {"logn1": float(Dt[m].mean()),
                            "validity": float(np.mean([r["methods"][m]["n_valid_text"] / r["methods"][m]["n"]
                                                       for r in R]))} for m in METHODS}
        E["tests"]["lenient_steer_vs_temp"] = paired(Dt["steer"] - Dt["temp"], tasks, a.n_boot, rng)
        for x, y in (("steer", "temp"), ("steer", "minp"), ("steer", "post"), ("minp", "temp"),
                     ("steer", "temp_all"), ("steer", "minp_all")):
            E["tests"][f"{x}_vs_{y}"] = paired(D[x] - D[y], tasks, a.n_boot, rng)
        for m in ("steer", "temp", "minp", "temp_all", "minp_all"):
            E["tests"][f"validity_{m}_vs_post"] = paired(V[m] - V["post"], tasks, a.n_boot, rng)
        a8 = S8["families"][fam][ctx]["operating_points"]
        first = {"post": 0.0, **{m: a8[m]["gain"] for m in ("steer", "temp", "minp")}}
        sampled = {m: float(D[m].mean() - D["post"].mean()) for m in ("post", "steer", "temp", "minp")}
        E["agreement_spearman"] = float(spearmanr([first[m] for m in first], [sampled[m] for m in first]).correlation)
        E["first_token_gain"], E["sampled_gain"] = first, sampled
        out["families"][fam] = E
    prim = [f for f in G["primary"] if f in out["families"]]
    for f, p in zip(prim, holm([out["families"][f]["tests"]["steer_vs_temp"]["t_task"] for f in prim])):
        t = out["families"][f]["tests"]["steer_vs_temp"]
        t["p_holm"] = float(p)
        out["families"][f]["a11" if ctx == "base" else "a11c_reported"] = bool(p < G["alpha"])
    od = rd / "analysis_gen"
    od.mkdir(exist_ok=True)
    (od / f"summary_gen{tag}.json").write_text(json.dumps(out, indent=1))
    for fam, E in out["families"].items():
        M = E["methods"]
        print(f"A11 {fam}: " + "; ".join(f"{m} logN1 {M[m]['logn1']['est']:.2f} valid {M[m]['validity']['est']:.2f}"
                                         for m in METHODS)
              + f"; steer-temp {E['tests']['steer_vs_temp']['ci_task']['est']:+.2f} "
                f"(p {E['tests']['steer_vs_temp'].get('p_holm', E['tests']['steer_vs_temp']['t_task']):.2g}), "
                f"steer-minp {E['tests']['steer_vs_minp']['ci_task']['est']:+.2f}; rho {E['agreement_spearman']:.2f}",
              flush=True)


if __name__ == "__main__":
    main()
