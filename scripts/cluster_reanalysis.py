"""Task-level re-analysis of A4, A6 (and the swapped split), and H2a (p0.cluster; development log 8.39).

The same paired differences as the registered tests, with the task as the unit:
  A4   held-out patching screens: last-position patch minus random direction, and minus another task's donor
       (log N1 per prompt); the larger of the two one-sided p-values per layer, Holm over layers
  A6   bounded screens: subspace copy minus random subspaces and minus the other-task copy; steering minus random
       directions; component copy minus the A6.1 random sets and minus the other-task copy; Holm within each kind
       of intervention over its cells, as registered
  H2a  -(G_L - G_en) per instance; Holm over the languages x tiers of a family in a context
Recovery and valid-mass change are the registered quantities; the amended criterion replaces only the p-value
(t_task, Holm, < alpha). The exact task sign-flip p and the task bootstrap interval are reported next to it.
Writes results_dir/analysis_cluster/summary_cluster.json.
Usage: python scripts/cluster_reanalysis.py --config configs/phase1_pinned.yaml [--parts a4,a6,h2a]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import zlib

import numpy as np

from analyze import holm
from analyze_budget import cell_stats, per_prompt
from common import load_config, read_jsonl_gz, results_dir
from p0.cluster import paired


def lg(x):
    return math.log(max(x, 1e-300))


def worst(a, b):
    """Combine two controls: the larger t_task and flip_task p, the smaller CI (both must pass)."""
    return {"t_task": max(a["t_task"], b["t_task"]), "flip_task": max(a["flip_task"], b["flip_task"]),
            "ci_task": a["ci_task"] if a["ci_task"]["lo"] <= b["ci_task"]["lo"] else b["ci_task"],
            "n_tasks": a["n_tasks"]}


def a4(cfg, n_boot, alpha, tol, min_gap):
    out = {}
    pdir = results_dir(cfg) / "patching"
    for f in sorted(pdir.glob("*.jsonl.gz")) if pdir.exists() else []:
        if f.name.endswith("_test.jsonl.gz"):
            continue
        rows = [r for r in read_jsonl_gz(f) if lg(r["base"][1]) - lg(r["post_clean"][1]) > min_gap]
        if not rows or "cross_task" not in rows[0]["layers"]:
            continue
        rng = np.random.default_rng([cfg["seed"], zlib.crc32(f.name.encode())])
        tasks = [r["task"] for r in rows]
        gap = np.mean([lg(r["base"][1]) - lg(r["post_clean"][1]) for r in rows])
        L = len(rows[0]["layers"]["last"])
        layers = []
        for l in range(L):
            last = np.array([lg(r["layers"]["last"][l][1]) for r in rows])
            s = worst(paired(last - [lg(r["layers"]["random"][l][1]) for r in rows], tasks, n_boot, rng),
                      paired(last - [lg(r["layers"]["cross_task"][l][1]) for r in rows], tasks, n_boot, rng))
            rec = float((last - [lg(r["post_clean"][1]) for r in rows]).mean() / gap)
            dvm = float(np.mean([r["layers"]["last"][l][0] - r["post_clean"][0] for r in rows]))
            layers.append(dict(layer=l, recovery=rec, dvm=dvm, **s))
        for rec, p in zip(layers, holm([x["t_task"] for x in layers])):
            rec["p_holm_task"] = p
        ok = [x["layer"] for x in layers if x["recovery"] >= 0.5 and x["dvm"] >= -tol and x["p_holm_task"] < alpha]
        out[f.name[:-len(".jsonl.gz")]] = dict(n_prompts=len(rows), n_tasks=len(set(tasks)), layers=layers,
                                                passing_layers=ok)
        print(f"A4 {f.name}: {len(set(tasks))} tasks; passing layers (task-level) {ok}", flush=True)
    return out


def a6(cfg, n_boot, alpha, tol):
    out = {}
    bdir = results_dir(cfg) / "budget"
    nr = cfg["budget"]["n_random"]
    for f in sorted(bdir.glob("*__heldout.jsonl.gz")) if bdir.exists() else []:
        stem = f.name[:-len("__heldout.jsonl.gz")]
        rows = list(read_jsonl_gz(f))
        ctl = bdir / f"{stem}__heldout_compctl.jsonl.gz"
        if ctl.exists():
            extra = {r["uid"]: r["cells"] for r in read_jsonl_gz(ctl)}
            for r in rows:
                r["cells"].update(extra.get(r["uid"], {}))
        rng = np.random.default_rng([cfg["seed"], zlib.crc32(stem.encode())])
        tasks = [r["task"] for r in rows]
        cells = set(rows[0]["cells"])
        lk = sorted({(int(m.group(1)), int(m.group(2))) for c in cells for m in [re.match(r"rank_copy\|(\d+)\|(\d+)$", c)] if m})
        ms = sorted({int(m.group(1)) for c in cells for m in [re.match(r"comp_copy\|(\d+)$", c)] if m})
        any_ctl = any(c.startswith("comp_randany") for c in cells)
        R = {"n_prompts": len(rows), "n_tasks": len(set(tasks)), "rank": [], "comp": []}
        for l, k in lk:
            x = per_prompt(rows, f"rank_copy|{l}|{k}")
            sc = worst(paired(x - per_prompt(rows, [f"rank_random{r}|{l}|{k}" for r in range(nr)]), tasks, n_boot, rng),
                       paired(x - per_prompt(rows, f"rank_cross|{l}|{k}"), tasks, n_boot, rng))
            ss = paired(per_prompt(rows, f"rank_steer|{l}|{k}") - per_prompt(rows, [f"rank_steer_random{r}|{l}|{k}" for r in range(nr)]),
                        tasks, n_boot, rng)
            rc, vc = cell_stats(rows, f"rank_copy|{l}|{k}")
            rs, vs = cell_stats(rows, f"rank_steer|{l}|{k}")
            R["rank"].append(dict(layer=l, k=k, copy_recovery=rc, copy_dvm=vc, steer_recovery=rs, steer_dvm=vs,
                                  copy=sc, steer=ss))
        for m in ms:
            rnd = [f"comp_randany{r}|{m}" if any_ctl else f"comp_random{r}|{m}" for r in range(nr)]
            x = per_prompt(rows, f"comp_copy|{m}")
            s = worst(paired(x - per_prompt(rows, rnd), tasks, n_boot, rng),
                      paired(x - per_prompt(rows, f"comp_cross|{m}"), tasks, n_boot, rng))
            rc, vc = cell_stats(rows, f"comp_copy|{m}")
            R["comp"].append(dict(m=m, copy_recovery=rc, copy_dvm=vc, copy=s))
        for lst, key in ((R["rank"], "copy"), (R["rank"], "steer"), (R["comp"], "copy")):
            for rec, p in zip(lst, holm([x[key]["t_task"] for x in lst])):
                rec[key]["p_holm_task"] = p

        def ok(x, key):
            return x[f"{key}_recovery"] >= 0.5 and x[f"{key}_dvm"] >= -tol and x[key]["p_holm_task"] < alpha
        R["rank_passing"] = [(x["layer"], x["k"]) for x in R["rank"] if ok(x, "copy")]
        R["steer_passing"] = [(x["layer"], x["k"]) for x in R["rank"] if ok(x, "steer")]
        R["comp_passing"] = [x["m"] for x in R["comp"] if ok(x, "copy")]
        out[stem] = R
        print(f"A6 {stem}: {R['n_tasks']} tasks; steering passing (k=1) "
              f"{[l for l, k in R['steer_passing'] if k == 1]}; copy {R['rank_passing'][:6]}; comp {R['comp_passing']}",
              flush=True)
    return out


def h2a(cfg, n_boot, alpha):
    if "h2a" not in cfg:
        return {}
    h, rdir, out = cfg["h2a"], results_dir(cfg), {}
    for fam in h["families"]:
        post = cfg["families"][fam]["main_post"]
        for ctx in cfg["contexts"]:
            f = lambda d, m, s="": rdir / d / f"{fam}__{m}__{ctx}{s}.jsonl.gz"  # noqa: E731
            if not (f("scores", "base").exists() and f("scores", post).exists()):
                continue
            be = {r["uid"]: r for r in read_jsonl_gz(f("scores", "base"))}
            pe = {r["uid"]: r for r in read_jsonl_gz(f("scores", post))}
            keys = []
            for L in h["langs"]:
                if not (f("scores_h2", "base", f"__{L}").exists() and f("scores_h2", post, f"__{L}").exists()):
                    continue
                bL = {r["uid"]: r for r in read_jsonl_gz(f("scores_h2", "base", f"__{L}"))}
                pL = {r["uid"]: r for r in read_jsonl_gz(f("scores_h2", post, f"__{L}"))}
                for t in h["tiers"]:
                    rng = np.random.default_rng([cfg["seed"], zlib.crc32(f"{fam}|{ctx}|{L}|{t}".encode())])
                    d, tasks, vpe, vpl = [], [], [], []
                    for u, b in be.items():
                        k = f"{L}:{u}"
                        if b["tier"] != t or u not in pe or k not in bL or k not in pL:
                            continue
                        ge = lg(b["N1"]) - lg(pe[u]["N1"])
                        gL = lg(bL[k]["N1"]) - lg(pL[k]["N1"])
                        d.append(-(gL - ge)); tasks.append(b["task"])
                        vpe.append(pe[u]["valid_mass"]); vpl.append(pL[k]["valid_mass"])
                    s = paired(d, tasks, n_boot, rng)
                    key = f"{fam}|{ctx}|{L}|t{t}"
                    s.update(dG=-float(np.mean(d)), vm_ratio_post=float(np.mean(vpl) / np.mean(vpe)))
                    out[key] = s
                    keys.append(key)
            for k, p in zip(keys, holm([out[k]["t_task"] for k in keys])):
                c = out[k]
                c["p_holm_task"] = p
                c["evaluable"] = c["vm_ratio_post"] >= h["min_vm_ratio"]
                c["h2a"] = bool(c["evaluable"] and p < alpha) if c["evaluable"] else None
                print(f"H2a {k}: {c['n_tasks']} tasks, dG {c['dG']:+.3f} (task CI of -dG [{c['ci_task']['lo']:+.3f}, "
                      f"{c['ci_task']['hi']:+.3f}]), t p {c['t_task']:.2g}, flip p {c['flip_task']:.2g}, "
                      f"Holm {p:.2g}, H2a {c['h2a']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--parts", default="a4,a6,h2a")
    ap.add_argument("--n_boot", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    PR = cfg["preregistered"]
    nb = a.n_boot or cfg["analysis"]["n_boot"]
    parts = a.parts.split(",")
    S = {"unit": "task", "n_boot": nb}
    if "a4" in parts:
        S["a4"] = a4(cfg, nb, PR["c3_alpha"], PR["valid_mass_tolerance"], PR["min_gap_for_recovery"])
    if "a6" in parts:
        S["a6"] = a6(cfg, nb, PR["c3_alpha"], PR["valid_mass_tolerance"])
    if "h2a" in parts:
        S["h2a"] = h2a(cfg, nb, cfg.get("h2a", {}).get("alpha", 0.01))
    od = results_dir(cfg) / "analysis_cluster"
    od.mkdir(exist_ok=True)
    (od / "summary_cluster.json").write_text(json.dumps(S, indent=1))
    print("[done] task-level re-analysis", flush=True)


if __name__ == "__main__":
    main()
