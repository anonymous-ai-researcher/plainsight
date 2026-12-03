"""Analysis of H2b and H2c (preregistration/PREREG_H2.md; config section h2). Writes results_dir/analysis_h2/summary_h2bc.json.

H2b, per family, at the layer chosen on the discovery tasks. Per held-out prompt, the effect of an intervention is the
change of log N1 (first-token distribution over the valid answers) from the matching clean run; its predicted sign is
+ for (i) and (i_cue) (removing the assistant mode raises diversity) and - for (ii) and (iii) (adding it lowers
diversity). Test: one-sided sign-flip test of sign * (effect - mean effect of the random directions) > 0 (n_perm
flips), Holm over (i), (ii), (iii); H2b holds for an intervention if the corrected p < alpha and its mean valid-mass
change is at least -tolerance. (i_cue) is reported the same way. (i) is also given as a fraction of the context
effect (log N1 of the post-trained model in completion minus in chat format) where the bootstrap interval of that
effect excludes zero. A6 relation: cosines of the direction with the A6 direction at every layer, against the 99%
range of random unit vectors (2.576 / sqrt(d)), and the recovery of the gap by the A6 vector and by +/- the direction
scaled to its norm.
H2c, per family and format: mean pairwise Jensen-Shannon divergence (bits) between the answer distributions of the
21 prefix conditions of a task (first tokens of valid answers, renormalized), averaged over tasks; the post-minus-base
difference with a bootstrap interval over tasks. Probe accuracy per layer with its permutation p, Holm over layers. Amendment H2c.1 (before any H2c run): the same
probe on the logit-lens log-probabilities of the valid first tokens at every layer, reported next to the registered
probe (which is near ceiling because the first layer already copies the preceding prefix tokens into the decision
position); it asks whether the prefix information reaches the part of the residual that can move the answer.
"Present but overridden" holds if the post-trained JS divergence is below the base model's (interval below 0), some
layer's probe beats the null (corrected p < alpha), and the post-trained best accuracy is at least probe_ratio times
the base model's best.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib
from itertools import combinations

import numpy as np

from analyze import holm
from analyze_budget import signflip_p
from common import load_config, read_jsonl_gz, results_dir

SIGN = {"i": 1, "icue": 1, "ii": -1, "iii": -1}
CLEAN = {"i": "post_chat", "icue": "post_cue", "ii": "post_comp", "iii": "base_comp"}


def lg(x):
    return math.log(max(x, 1e-300))


def boot_mean(x, n_boot, rng):
    x = np.asarray(x, float)
    b = rng.choice(x, size=(n_boot, len(x))).mean(1)
    return {"est": float(x.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}


def h2b_family(rows, meta, n_rand, n_perm, n_boot, alpha, tol, rng):
    L = meta["chosen_layer"]
    out = {"layer": L, "n": len(rows), "interventions": {}, "curves": {}}
    for X, sg in SIGN.items():
        clean = CLEAN[X]
        e = np.array([lg(r["cells"][f"{X}|{L}"][1]) - lg(r[clean][1]) for r in rows])
        er = np.array([np.mean([lg(r["cells"][f"{X}_rand{k}|{L}"][1]) for k in range(n_rand)]) - lg(r[clean][1]) for r in rows])
        dvm = float(np.mean([r["cells"][f"{X}|{L}"][0] - r[clean][0] for r in rows]))
        out["interventions"][X] = {"effect": boot_mean(e, n_boot, rng), "random": float(er.mean()), "dvm": dvm,
                                   "p": signflip_p(sg * (e - er), n_perm, rng)}
        nl = meta["n_layers"]
        out["curves"][X] = [[l, float(np.mean([lg(r["cells"][f"{X}|{l}"][1]) - lg(r[clean][1]) for r in rows])),
                             float(np.mean([r["cells"][f"{X}|{l}"][0] - r[clean][0] for r in rows])),
                             float(np.mean([np.mean([lg(r["cells"][f"{X}_rand{k}|{l}"][1]) for k in range(n_rand)])
                                            - lg(r[clean][1]) for r in rows]))]
                            for l in range(nl) if f"{X}|{l}" in rows[0]["cells"]]
    main = ["i", "ii", "iii"]
    adj = holm([out["interventions"][X]["p"] for X in main])
    for X, p in zip(main, adj):
        I = out["interventions"][X]
        I["p_holm"] = p
        I["h2b"] = bool(p < alpha and I["dvm"] >= -tol)
    I = out["interventions"]["icue"]
    I["h2b"] = bool(I["p"] < alpha and I["dvm"] >= -tol)
    ctx = np.array([lg(r["post_comp"][1]) - lg(r["post_chat"][1]) for r in rows])
    ce = boot_mean(ctx, n_boot, rng)
    out["context_effect"] = ce
    if ce["lo"] > 0 or ce["hi"] < 0:
        out["i_fraction_of_context"] = out["interventions"]["i"]["effect"]["est"] / ce["est"]
    gap = np.array([lg(r["base_comp"][1]) - lg(r["post_comp"][1]) for r in rows])
    out["gap"] = float(gap.mean())
    cos = meta["cosines"]
    out["cos"] = {k: [[int(l), cos[l].get(k)] for l in sorted(cos, key=int)] for k in ("d_u", "d_mu", "d_dcue", "d_dbase")}
    out["cos_null99"] = 2.576 / math.sqrt(meta["d_model"])
    if "a6|0" in rows[0]["cells"]:
        rec = {}
        for nm in ("a6", "dplus", "dminus"):
            rec[nm] = [[l, float(np.mean([lg(r["cells"][f"{nm}|{l}"][1]) - lg(r["post_comp"][1]) for r in rows]) / gap.mean()),
                        float(np.mean([r["cells"][f"{nm}|{l}"][0] - r["post_comp"][0] for r in rows]))]
                       for l in range(meta["n_layers"]) if f"{nm}|{l}" in rows[0]["cells"]]
        out["a6_recovery"] = rec
    return out


def js_bits(p, q):
    m = 0.5 * (p + q)
    def kl(a, b):
        s = a > 0
        return float(np.sum(a[s] * np.log2(a[s] / b[s])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def task_js(H, key, ctx):
    """{task: mean pairwise JS} for the probability lists of H['probs'][key] (formats share the prefix layout)."""
    probs, fts, tasks = H["probs"][key], H["ft_ids"][ctx], H["tasks"]
    by = {}
    for i, t in enumerate(tasks):
        by.setdefault(t, []).append(dict(zip(fts[i], probs[i])))
    out = {}
    for t, ds in by.items():
        sup = sorted(set().union(*ds))
        V = [np.array([d.get(s, 0.0) for s in sup]) for d in ds]
        V = [v / v.sum() if v.sum() > 0 else np.full(len(v), 1 / len(v)) for v in V]
        out[t] = float(np.mean([js_bits(a, b) for a, b in combinations(V, 2)]))
    return out


def h2c_family(H, n_boot, alpha, ratio, rng):
    out = {}
    for ctx in ("base", "chat"):
        jb, jp = task_js(H, f"base|{ctx}", ctx), task_js(H, f"post|{ctx}", ctx)
        tasks = sorted(jb)
        diff = np.array([jp[t] - jb[t] for t in tasks])
        r = {"js_base": float(np.mean([jb[t] for t in tasks])), "js_post": float(np.mean([jp[t] for t in tasks])),
             "js_diff": boot_mean(diff, n_boot, rng)}
        for m in ("base", "post"):
            pr = {k: v for k, v in H["probe"][f"{m}|{ctx}"].items() if not k.startswith("_")}
            layers = sorted(pr, key=int)
            adj = holm([layer_p(pr[l]) for l in layers])
            best = max(layers, key=lambda l: pr[l]["acc"])
            r[f"probe_{m}"] = {"conditions": H["probe"][f"{m}|{ctx}"].get("_conditions"), "best_layer": int(best), "best_acc": pr[best]["acc"], "chance": pr[best]["chance"],
                               "null_q99": pr[best]["null_q99"], "n_sig_layers": int(sum(p < alpha for p in adj)),
                               "acc_by_layer": [[int(l), pr[l]["acc"]] for l in layers]}
            if f"{m}|{ctx}" in H.get("probe_lens", {}):
                pz = {k: v for k, v in H["probe_lens"][f"{m}|{ctx}"].items() if not k.startswith("_")}
                lz = sorted(pz, key=int)
                adjz = holm([layer_p(pz[l]) for l in lz])
                r[f"lens_probe_{m}"] = {"acc_by_layer": [[int(l), pz[l]["acc"]] for l in lz],
                                        "final_acc": pz[lz[-1]]["acc"], "best_acc": max(pz[l]["acc"] for l in lz),
                                        "n_sig_layers": int(sum(p < alpha for p in adjz)), "chance": pz[lz[-1]]["chance"]}
        pb, pp = r["probe_base"], r["probe_post"]
        r["present_but_overridden"] = bool(r["js_diff"]["hi"] < 0 and pp["n_sig_layers"] > 0
                                           and pp["best_acc"] >= ratio * pb["best_acc"])
        out[ctx] = r
    if "post_a6|base" in H["probs"]:
        ja = task_js(H, "post_a6|base", "base")
        jp = task_js(H, "post|base", "base")
        tasks = sorted(ja)
        out["a6"] = {"layer": H.get("a6_layer"), "js_post_a6": float(np.mean([ja[t] for t in tasks])),
                     "js_change": boot_mean(np.array([ja[t] - jp[t] for t in tasks]), n_boot, rng)}
    return out


def layer_p(x: dict) -> float:
    """Amendment H2c.2: with 1000 permutations the smallest permutation p is 1/1001, and Holm over 16 to 32 layers
    cannot go below 0.01, so the registered probe test cannot pass by construction. Where the permutation null's
    standard deviation is stored (runs after the amendment), the layer's p is the normal tail of the observed accuracy
    against the permutation null; otherwise the registered permutation p."""
    if "null_sd" in x and x["null_sd"] > 0:
        from scipy.stats import norm
        return float(norm.sf((x["acc"] - x["null_mean"]) / x["null_sd"]))
    return x["p"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_perm", type=int, default=None)
    ap.add_argument("--n_boot", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    H2, bc, PR = cfg["h2"], cfg["budget"], cfg["preregistered"]
    n_perm = a.n_perm or int(H2.get("n_perm", 1_000_000))
    n_boot = a.n_boot or cfg["analysis"]["n_boot"]
    rdir = results_dir(cfg)
    S = {"n_perm": n_perm, "n_boot": n_boot, "h2b": {}, "h2c": {}}
    for fam in H2.get("families", bc["families"]):
        rng = np.random.default_rng([cfg["seed"], zlib.crc32(fam.encode())])
        f = rdir / "h2" / f"{fam}__h2b.jsonl.gz"
        if f.exists():
            meta = json.loads((rdir / "h2" / f"{fam}__h2b_meta.json").read_text())
            S["h2b"][fam] = r = h2b_family(list(read_jsonl_gz(f)), meta, int(H2.get("n_random", bc["n_random"])), n_perm,
                                           n_boot, float(H2.get("alpha", 0.01)), PR["valid_mass_tolerance"], rng)
            print(f"{fam} h2b layer {r['layer']}: " + ", ".join(
                f"{X} {I['effect']['est']:+.3f} (rand {I['random']:+.3f}, dVM {I['dvm']:+.3f}, p {I['p']:.2g})"
                for X, I in r["interventions"].items()), flush=True)
        f = rdir / "h2" / f"{fam}__h2c.json"
        if f.exists():
            S["h2c"][fam] = r = h2c_family(json.loads(f.read_text()), n_boot, float(H2.get("alpha", 0.01)),
                                           float(H2.get("probe_ratio", 0.8)), rng)
            for ctx in ("base", "chat"):
                c = r[ctx]
                print(f"{fam} h2c {ctx}: JS base {c['js_base']:.3f} post {c['js_post']:.3f}; probe best base "
                      f"{c['probe_base']['best_acc']:.2f} post {c['probe_post']['best_acc']:.2f}; "
                      f"present-but-overridden {c['present_but_overridden']}", flush=True)
    od = rdir / "analysis_h2"
    od.mkdir(exist_ok=True)
    (od / "summary_h2bc.json").write_text(json.dumps(S, indent=1))
    print(f"[done] h2b {len(S['h2b'])} families, h2c {len(S['h2c'])} families", flush=True)


if __name__ == "__main__":
    main()
