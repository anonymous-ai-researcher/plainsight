"""A4 sign-flip tests with a finer resolution (default 10^6 sign flips instead of 10^4), for the completion-format
patching screens of the main study. With 10^4 flips the smallest attainable p is 1/10001, so a Holm correction across
layers and then across the five screens cannot go below about 0.014 (development log 8.23). This script recomputes
the same tests (true donor against the random direction and against the other-task donor, one-sided, on prompts with
a gap above patching.min_gap_for_recovery) with more flips, applies Holm across layers within each screen (the
registered correction) and then across screens (not registered), and writes
<results_dir>/analysis/a4_fine_p.json. Recovery and valid-mass criteria are taken unchanged from summary.json.
Usage: python scripts/a4_fine_p.py --config configs/phase1_pinned.yaml [--n_perm 1000000] [--context base]
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from common import load_config, read_jsonl_gz, results_dir


def signflip_p_chunked(d, n_perm, rng, chunk=50_000):
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    obs = d.mean()
    hits, done = 0, 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        signs = rng.choice([-1.0, 1.0], size=(k, len(d)))
        hits += int(np.sum((signs * d).mean(axis=1) >= obs))
        done += k
    return (1 + hits) / (n_perm + 1)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out, run = np.empty_like(p), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_perm", type=int, default=1_000_000)
    ap.add_argument("--context", default="base")
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rdir = results_dir(cfg)
    PR = cfg["preregistered"]
    min_gap = float(PR.get("min_gap_for_recovery", 0.1))
    alpha = float(PR.get("c3_alpha", 0.01)); tol = float(PR.get("valid_mass_tolerance", 0.02))
    summary = json.loads((rdir / "analysis" / "summary.json").read_text())
    rng = np.random.default_rng(a.seed)
    out = {"n_perm": a.n_perm, "seed": a.seed, "context": a.context, "screens": {}}
    for f in sorted((rdir / "patching").glob(f"*__{a.context}.jsonl.gz")):
        if f.name.endswith("_test.jsonl.gz"):
            continue
        fam, post, ctx = f.name[: -len(".jsonl.gz")].split("__")
        rows = [r for r in read_jsonl_gz(f) if math.log(r["base"][1]) - math.log(r["post_clean"][1]) > min_gap]
        if not rows or "cross_task" not in rows[0]["layers"]:
            continue
        S = next(p for p in summary["patching"] if p["family"] == fam and p["post"] == post and p["context"] == ctx)
        n_layers = len(rows[0]["layers"]["last"])
        p_rd, p_ct = [], []
        for l in range(n_layers):
            last = np.array([math.log(r["layers"]["last"][l][1]) for r in rows])
            p_rd.append(signflip_p_chunked(last - [math.log(r["layers"]["random"][l][1]) for r in rows], a.n_perm, rng))
            p_ct.append(signflip_p_chunked(last - [math.log(r["layers"]["cross_task"][l][1]) for r in rows], a.n_perm, rng))
        p_a4 = np.maximum(p_rd, p_ct)
        adj = holm(p_a4)
        layers = []
        for l, pl in enumerate(S["layers"]):
            ok = bool(adj[l] < alpha and pl["last_recovery"] >= 0.5 and pl["last_d_valid_mass"] >= -tol)
            layers.append(dict(layer=l, p_vs_random=p_rd[l], p_vs_cross_task=p_ct[l], p_a4=float(p_a4[l]),
                               p_holm_layers=float(adj[l]), passes=ok))
        passing = [x["layer"] for x in layers if x["passes"]]
        crit = [x for x in layers if S["layers"][x["layer"]]["last_recovery"] >= 0.5
                and S["layers"][x["layer"]]["last_d_valid_mass"] >= -tol]
        out["screens"][f"{fam}/{post}/{ctx}"] = dict(n_prompts=len(rows), passing_layers=passing,
                                                     p_screen=min((x["p_holm_layers"] for x in crit), default=1.0),
                                                     layers=layers)
        print(f"{fam}/{post}/{ctx}: passing {passing}", flush=True)
    keys = list(out["screens"])
    adj = holm([out["screens"][k]["p_screen"] for k in keys])
    for k, v in zip(keys, adj):
        out["screens"][k]["p_holm_screens"] = float(v)
        print(f"{k}: p_screen {out['screens'][k]['p_screen']:.2e}, Holm across screens {v:.2e}")
    (rdir / "analysis" / "a4_fine_p.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
