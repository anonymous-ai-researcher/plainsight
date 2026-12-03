"""Analysis of the bounded-budget patching (phase 2, amendment A6). Reads results/budget/*__heldout.jsonl.gz and the
discovery files, writes results/analysis_budget/summary_budget.json.

Per family and checkpoint (held-out tier-2 prompts with a gap above preregistered.min_gap_for_recovery):
  rank cells (layer, k): recovery and valid-mass change of the base copy in the discovery subspace (b), of the
      base-free steering (a), of the random-subspace copies (mean over draws), of the other-task copy, and of the
      random-direction steering; sign-flip tests (one-sided, budget.n_perm flips) of copy against the random mean
      and against the other-task copy, steering against the random-steering mean; Holm over all cells of one screen.
  component cells (m): the same for the top-m components ranked on the discovery tasks.
  criterion (A6): recovery >= 0.5, valid-mass change >= -tolerance, Holm p < c3_alpha against both controls.
  minimal budgets: smallest k (any layer) and smallest m that meet the criterion; sensitivity at 0.3 and 0.7 and at
      tolerances of 1 and 5 points.
  weight-share split: Shapley values of I1 (readout scale: final-norm scale and entropy neurons from the base model)
      and I2 (the minimal component set chosen on the discovery tasks) in units of the gap, residual = 1 - both,
      with hierarchical bootstrap intervals; I1 parts and the random-neuron control.
  readout swap (diagnostic).
Usage: python scripts/analyze_budget.py --config configs/phase1_pinned.yaml
"""
from __future__ import annotations

import argparse
import json
import zlib
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import hboot, holm
from common import load_config, read_jsonl_gz, results_dir


def lg(x):
    return math.log(max(x, 1e-300))


def signflip_p(d, n_perm, rng, chunk=50_000):
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    obs, hits, done = d.mean(), 0, 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        hits += int(np.sum((rng.choice([-1.0, 1.0], size=(k, len(d))) * d).mean(axis=1) >= obs))
        done += k
    return (1 + hits) / (n_perm + 1)


def cell_stats(rows, key):
    """Recovery (ratio of mean log-N1 change to mean gap) and mean valid-mass change; key may be a list of keys
    (random draws), averaged per prompt in log N1 and in valid mass."""
    keys = key if isinstance(key, list) else [key]
    d = np.array([np.mean([lg(r["cells"][k][1]) for k in keys]) - lg(r["post_clean"][1]) for r in rows])
    v = np.array([np.mean([r["cells"][k][0] for k in keys]) - r["post_clean"][0] for r in rows])
    g = np.array([lg(r["base"][1]) - lg(r["post_clean"][1]) for r in rows])
    return float(d.mean() / g.mean()), float(v.mean())


def per_prompt(rows, key):
    keys = key if isinstance(key, list) else [key]
    return np.array([np.mean([lg(r["cells"][k][1]) for k in keys]) for r in rows])


def analyze_screen(rows, n_random, n_perm, alpha, tol, rng, n_boot):
    cells = set(rows[0]["cells"])
    rank_lk = sorted({(int(m.group(1)), int(m.group(2))) for c in cells for m in [re.match(r"rank_copy\|(\d+)\|(\d+)$", c)] if m})
    ms = sorted({int(m.group(1)) for c in cells for m in [re.match(r"comp_copy\|(\d+)$", c)] if m})
    out = {"n_prompts": len(rows), "rank": [], "comp": []}
    p_rank, p_steer, p_comp = [], [], []
    for l, k in rank_lk:
        rnd = [f"rank_random{r}|{l}|{k}" for r in range(n_random)]
        srnd = [f"rank_steer_random{r}|{l}|{k}" for r in range(n_random)]
        copy, cross, steer = f"rank_copy|{l}|{k}", f"rank_cross|{l}|{k}", f"rank_steer|{l}|{k}"
        x = per_prompt(rows, copy)
        p_r = signflip_p(x - per_prompt(rows, rnd), n_perm, rng)
        p_c = signflip_p(x - per_prompt(rows, cross), n_perm, rng)
        p_s = signflip_p(per_prompt(rows, steer) - per_prompt(rows, srnd), n_perm, rng)
        rec = dict(layer=l, k=k)
        for name, key in (("copy", copy), ("random", rnd), ("cross", cross), ("steer", steer), ("steer_random", srnd)):
            rec[f"{name}_recovery"], rec[f"{name}_dvm"] = cell_stats(rows, key)
        rec.update(p_vs_random=p_r, p_vs_cross=p_c, p_a6=max(p_r, p_c), p_steer=p_s)
        out["rank"].append(rec)
        p_rank.append(max(p_r, p_c)); p_steer.append(p_s)
    any_ctl = any(c.startswith("comp_randany") for c in cells)
    out["component_control"] = "any_layer_same_type (A6.1)" if any_ctl else "same_layer_same_type (registered)"
    for m in ms:
        rnd = [f"comp_random{r}|{m}" for r in range(n_random)]
        if any_ctl:
            rnd = [f"comp_randany{r}|{m}" for r in range(n_random)]
        x = per_prompt(rows, f"comp_copy|{m}")
        p_r = signflip_p(x - per_prompt(rows, rnd), n_perm, rng)
        p_c = signflip_p(x - per_prompt(rows, f"comp_cross|{m}"), n_perm, rng)
        rec = dict(m=m)
        if any_ctl:     # the registered control is kept in the output for the record
            rec["random_registered_recovery"], rec["random_registered_dvm"] = cell_stats(
                rows, [f"comp_random{r}|{m}" for r in range(n_random)])
        for name, key in (("copy", f"comp_copy|{m}"), ("random", rnd), ("cross", f"comp_cross|{m}")):
            rec[f"{name}_recovery"], rec[f"{name}_dvm"] = cell_stats(rows, key)
        rec.update(p_vs_random=p_r, p_vs_cross=p_c, p_a6=max(p_r, p_c))
        out["comp"].append(rec)
        p_comp.append(max(p_r, p_c))
    for lst, ps, key in ((out["rank"], p_rank, "p_holm"), (out["rank"], p_steer, "p_holm_steer"),
                         (out["comp"], p_comp, "p_holm")):
        for rec, a in zip(lst, holm(ps) if ps else []):
            rec[key] = float(a)

    def meets(rec, thr, t, which="copy", pkey="p_holm"):
        return rec[f"{which}_recovery"] >= thr and rec[f"{which}_dvm"] >= -t and rec[pkey] < alpha

    sens = {}
    for thr in (0.3, 0.5, 0.7):
        for t in (0.01, tol, 0.05):
            ks = [r["k"] for r in out["rank"] if meets(r, thr, t)]
            ks_s = [r["k"] for r in out["rank"] if meets(r, thr, t, "steer", "p_holm_steer")]
            mm = [r["m"] for r in out["comp"] if meets(r, thr, t)]
            sens[f"rec{thr}_tol{t}"] = dict(min_k=min(ks) if ks else None, min_k_steer=min(ks_s) if ks_s else None,
                                           min_m=min(mm) if mm else None)
    out["minimal"] = sens[f"rec0.5_tol{tol}"]
    out["sensitivity"] = sens
    out["rank_passing"] = [(r["layer"], r["k"]) for r in out["rank"] if meets(r, 0.5, tol)]
    out["steer_passing"] = [(r["layer"], r["k"]) for r in out["rank"] if meets(r, 0.5, tol, "steer", "p_holm_steer")]
    out["comp_passing"] = [r["m"] for r in out["comp"] if meets(r, 0.5, tol)]

    # weight-share split (Shapley over I1 and I2), in units of the gap
    vf = {"g": lambda r: lg(r["base"][1]) - lg(r["post_clean"][1])}
    for k in ("i1", "i2", "i1_i2", "i1_norm", "i1_neurons"):
        vf[k] = (lambda r, k=k: lg(r["cells"][k][1]) - lg(r["post_clean"][1]))
    vf["i1_neurons_random"] = lambda r: np.mean([lg(r["cells"][f"i1_neurons_random{j}"][1]) for j in range(n_random)]) - lg(r["post_clean"][1])

    def sh(m, which):
        v1, v2, v12 = m["i1"] / m["g"], m["i2"] / m["g"], m["i1_i2"] / m["g"]
        s1 = 0.5 * (v1 + v12 - v2)
        s2 = 0.5 * (v2 + v12 - v1)
        return {"i1": s1, "i2": s2, "residual": 1.0 - s1 - s2}[which]

    out["shapley"] = {w: hboot(rows, vf, (lambda m, w=w: sh(m, w)), n_boot, rng) for w in ("i1", "i2", "residual")}
    out["i1_parts"] = {k: hboot(rows, vf, (lambda m, k=k: m[k] / m["g"]), n_boot, rng)
                       for k in ("i1_norm", "i1_neurons", "i1_neurons_random", "i1", "i2", "i1_i2")}
    out["i_dvm"] = {k: cell_stats(rows, k)[1] for k in ("i1", "i2", "i1_i2", "i1_norm", "i1_neurons")}
    # readout swap
    d1 = np.array([lg(r["cells"]["swap_post_resid_base_readout"][1]) - lg(r["post_clean"][1]) for r in rows])
    d2 = np.array([lg(r["cells"]["swap_base_resid_post_readout"][1]) - lg(r["base"][1]) for r in rows])
    g = np.array([lg(r["base"][1]) - lg(r["post_clean"][1]) for r in rows])
    out["readout_swap"] = dict(
        post_resid_base_readout_recovery=float(d1.mean() / g.mean()),
        post_resid_base_readout_vm=float(np.mean([r["cells"]["swap_post_resid_base_readout"][0] for r in rows])),
        base_resid_post_readout_loss=float(-d2.mean() / g.mean()),
        base_resid_post_readout_vm=float(np.mean([r["cells"]["swap_base_resid_post_readout"][0] for r in rows])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_perm", type=int, default=None)
    ap.add_argument("--n_boot", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    bc, PR = cfg["budget"], cfg["preregistered"]
    n_perm = a.n_perm or bc.get("n_perm", 1_000_000)
    n_boot = a.n_boot or cfg["analysis"]["n_boot"]
    rdir = results_dir(cfg)
    S = {"n_perm": n_perm, "n_boot": n_boot, "seeding": "per screen: (seed, crc32(screen))", "screens": {}}
    for f in sorted((rdir / "budget").glob("*__heldout.jsonl.gz")):
        stem = f.name[: -len("__heldout.jsonl.gz")]
        fam, post, ctx = stem.split("__")
        rows = list(read_jsonl_gz(f))
        ctl = rdir / "budget" / f"{stem}__heldout_compctl.jsonl.gz"
        if ctl.exists():                       # correction A6.1: merge the corrected component control
            extra = {r["uid"]: r["cells"] for r in read_jsonl_gz(ctl)}
            for r in rows:
                r["cells"].update(extra[r["uid"]])
        rows = [r for r in rows if lg(r["base"][1]) - lg(r["post_clean"][1]) > PR["min_gap_for_recovery"]]
        if not rows:
            continue
        # one random stream per screen, so that a screen's Monte Carlo p-values and intervals do not depend on
        # which other screens are present (development log 8.30)
        rng = np.random.default_rng([cfg["seed"], zlib.crc32(stem.encode())])
        res = analyze_screen(rows, bc["n_random"], n_perm, PR["c3_alpha"], PR["valid_mass_tolerance"], rng, n_boot)
        meta = rdir / "budget" / f"{stem}__heldout_meta.json"
        res["meta"] = json.loads(meta.read_text()) if meta.exists() else None
        res.update(family=fam, post=post, context=ctx)
        S["screens"][stem] = res
        print(f"{stem}: n={len(rows)} minimal {res['minimal']} shapley "
              f"{ {k: round(v['est'], 3) for k, v in res['shapley'].items()} }", flush=True)
    od = rdir / "analysis_budget"
    od.mkdir(exist_ok=True)
    (od / "summary_budget.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
