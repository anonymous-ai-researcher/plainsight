"""Analysis of A12 (exploratory; preregistration/EXPLORATORY_A12.md). Writes results_dir/analysis_margin/summary_margin.json.

Definitions as in A10 (analyze_rank.prompt_metrics): the alternatives A of a prompt are its valid first tokens with at
least rank.alt_share of the base model's valid first-token mass (prompts with fewer than rank.min_alts are excluded);
margin = mean over A of log p(most likely valid token) - log p(a); coverage = fraction of A above every invalid token;
separable = every alternative above the most likely invalid token; tau = Kendall tau over A with the base model.
Added here: inv_margin = log p(most likely valid token) - log p(most likely invalid token); tau_post = Kendall tau
over A between a condition and the unedited post-trained model.
Part steer: per family, context and set, each cell of run_margin.py (post, steer_a*, rand*_a* averaged over the random
directions) against the A10 base rows; paired task-level change of the margin from the unedited post-trained model.
Part stage: per family, every checkpoint of its lines (rows of run_rank.py) and the main post-trained checkpoint (A10
rows) against the base model, in pipeline order.
Usage: python scripts/analyze_margin.py --config configs/margin.yaml
"""
from __future__ import annotations

import argparse
import json
import zlib

import numpy as np
from scipy.stats import kendalltau

from analyze_rank import prompt_metrics
from common import load_config, read_jsonl_gz, results_dir
from p0.cluster import ci_task, paired, task_means

METS = ("margin", "coverage", "separable", "inv_margin", "tau", "top_p")


def cond_metrics(b, c, share, min_alts, ref=None):
    """Metrics of condition row c against base row b (and tau against row ref over the same alternatives)."""
    m = prompt_metrics(b, c, share, min_alts)
    if m is None:
        return None
    lb, lc = np.array(b["valid_lp"]), np.array(c["valid_lp"])
    pb = np.exp(lb)
    A = np.where(pb / pb.sum() >= share)[0]
    out = {"margin": m["post"]["margin"], "coverage": m["post"]["coverage"],
           "separable": float(m["post"]["separation"] > 0), "inv_margin": float(lc.max() - c["inv"][1]),
           "tau": m["tau"], "top_p": float(np.exp(lc.max()))}
    if ref is not None:
        t = kendalltau(np.array(ref["valid_lp"])[A], lc[A]).correlation
        out["tau_post"] = float(t) if t == t else None
    return out


def summarize(M, tasks, n_boot, rng, keys=METS + ("tau_post",)):
    E = {"n_prompts": len(M), "n_tasks": len(set(tasks))}
    for k in keys:
        v = [(m[k], t) for m, t in zip(M, tasks) if m.get(k) is not None]
        if v:
            E[k] = ci_task(task_means([x for x, _ in v], [t for _, t in v]), n_boot, rng)
    return E


def mean_rows(ms):
    """Average the metrics of several random directions for one prompt."""
    ms = [m for m in ms if m is not None]
    if not ms:
        return None
    out = {}
    for k in ms[0]:
        v = [m[k] for m in ms if m.get(k) is not None]
        out[k] = float(np.mean(v)) if v else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    MC, RC, rd = cfg["margin"], cfg["rank"], results_dir(cfg)
    r10 = rd.parent / MC["rank_results_dir"] / "rank"
    sh, ma = RC["alt_share"], RC["min_alts"]
    out = {"alt_share": sh, "min_alts": ma, "steer": {}, "stage": {}}
    key = lambda r: (r["uid"], r["context"], r["set"])

    for fam in MC["steer_families"]:
        f = rd / "margin" / f"{fam}__steer.jsonl.gz"
        if not (f.exists() and (r10 / f"{fam}__base.jsonl.gz").exists()):
            print(f"[skip] steer {fam}", flush=True)
            continue
        Bq = {key(r): r for r in read_jsonl_gz(r10 / f"{fam}__base.jsonl.gz")}
        Pq = {key(r): r for r in read_jsonl_gz(r10 / f"{fam}__post.jsonl.gz")}
        S = {key(r): r for r in read_jsonl_gz(f)}
        D = out["steer"][fam] = {}
        # the unedited cell must reproduce the A10 post-trained rows (same GPUs)
        dmax = max(float(np.max(np.abs(np.array(S[k]["cells"]["post"]["valid_lp"]) - np.array(Pq[k]["valid_lp"]))))
                   for k in S if k in Pq)
        D["_max_abs_diff_post_vs_a10"] = dmax
        for ctx in MC["contexts"]:
            for sname in ("confirm", "tier1"):
                ks = [k for k in S if k[1] == ctx and k[2] == sname and k in Bq]
                if not ks:
                    continue
                rng = np.random.default_rng([cfg["seed"], zlib.crc32(f"steer|{fam}|{ctx}|{sname}".encode())])
                names = sorted({n for n in S[ks[0]]["cells"] if not n.startswith("rand")})
                rnames = sorted({n.split("_", 1)[1] for n in S[ks[0]]["cells"] if n.startswith("rand")})
                nrand = len({n.split("_", 1)[0] for n in S[ks[0]]["cells"] if n.startswith("rand")})
                per, tasks = {n: [] for n in names + [f"rand_{r}" for r in rnames]}, []
                for k in ks:
                    c = S[k]["cells"]
                    m0 = cond_metrics(Bq[k], c["post"], sh, ma, ref=c["post"])
                    if m0 is None:
                        continue
                    tasks.append(S[k]["task"])
                    for n in names:
                        per[n].append(cond_metrics(Bq[k], c[n], sh, ma, ref=c["post"]))
                    for r in rnames:
                        per[f"rand_{r}"].append(mean_rows([cond_metrics(Bq[k], c[f"rand{j}_{r}"], sh, ma, ref=c["post"])
                                                           for j in range(nrand)]))
                E = {"base": summarize([cond_metrics(Bq[k], Bq[k], sh, ma) for k in ks
                                        if cond_metrics(Bq[k], S[k]["cells"]["post"], sh, ma) is not None], tasks,
                                       a.n_boot, rng, METS)}
                for n, M in per.items():
                    E[n] = summarize(M, tasks, a.n_boot, rng)
                    if n != "post":   # paired reduction of the margin from the unedited post-trained model
                        d = [p["margin"] - m["margin"] for p, m in zip(per["post"], M)]
                        E[n]["margin_reduction"] = paired(d, tasks, a.n_boot, rng)
                        d = [m["inv_margin"] - p["inv_margin"] for p, m in zip(per["post"], M)]
                        E[n]["inv_margin_change"] = paired(d, tasks, a.n_boot, rng)
                D[f"{ctx}|{sname}"] = E
        op = f"steer_a{float(MC['operating_alpha'][fam]):g}"
        E = D.get("base|confirm", {})
        if op in E:
            print(f"A12 steer {fam} ({op}): margin base {E['base']['margin']['est']:.2f} post "
                  f"{E['post']['margin']['est']:.2f} steered {E[op]['margin']['est']:.2f} (reduction "
                  f"{E[op]['margin_reduction']['ci_task']['est']:+.2f}, p {E[op]['margin_reduction']['t_task']:.2g}; "
                  f"random {E['rand_' + op.split('_', 1)[1]]['margin_reduction']['ci_task']['est']:+.2f}); tau with "
                  f"post {E[op]['tau_post']['est']:.2f}; separable post {E['post']['separable']['est']:.2f} steered "
                  f"{E[op]['separable']['est']:.2f}; |post - A10| {dmax:.2g}", flush=True)

    for fam in MC["stage_families"]:
        fb = r10 / f"{fam}__base.jsonl.gz"
        if not fb.exists():
            print(f"[skip] stage {fam}", flush=True)
            continue
        fc = cfg["families"][fam]
        Bq = {key(r): r for r in read_jsonl_gz(fb)}
        D = out["stage"][fam] = {"lines": fc.get("lines", {"main": list(fc["post"])}), "main_post": fc["main_post"]}
        keys = []
        for line in D["lines"].values():
            keys += [k for k in line if k not in keys]
        for ck in keys:
            f = (r10 / f"{fam}__post.jsonl.gz") if ck == fc["main_post"] else (rd / "rank" / f"{fam}__{ck}.jsonl.gz")
            if not f.exists():
                continue
            C = {key(r): r for r in read_jsonl_gz(f)}
            for ctx in RC["contexts"]:
                for sname in ("confirm", "tier1"):
                    ks = [k for k in C if k[1] == ctx and k[2] == sname and k in Bq]
                    M, Mb, tasks = [], [], []
                    for k in ks:
                        m = cond_metrics(Bq[k], C[k], sh, ma)
                        if m is not None:
                            M.append(m); Mb.append(cond_metrics(Bq[k], Bq[k], sh, ma)); tasks.append(C[k]["task"])
                    if not M:
                        continue
                    rng = np.random.default_rng([cfg["seed"], zlib.crc32(f"stage|{fam}|{ck}|{ctx}|{sname}".encode())])
                    E = summarize(M, tasks, a.n_boot, rng, METS)
                    E["margin_increase"] = paired([m["margin"] - b["margin"] for m, b in zip(M, Mb)], tasks,
                                                  a.n_boot, rng)
                    D.setdefault(f"{ctx}|{sname}", {})[ck] = E
                    if "base" not in D[f"{ctx}|{sname}"]:
                        D[f"{ctx}|{sname}"]["base"] = summarize(Mb, tasks, a.n_boot, rng, METS)
        for name, line in D["lines"].items():
            E = D.get("base|confirm", {})
            s = " -> ".join(f"{k} {E[k]['margin']['est']:.2f}" for k in ["base"] + list(line) if k in E)
            print(f"A12 stage {fam}/{name} margin (completion, confirmation tasks): {s}", flush=True)

    od = rd / "analysis_margin"
    od.mkdir(exist_ok=True)
    (od / "summary_margin.json").write_text(json.dumps(out, indent=1))
    print("[done] analysis", flush=True)


if __name__ == "__main__":
    main()
