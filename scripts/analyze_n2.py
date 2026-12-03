"""Robustness of the gap and of its format share to the diversity measure: the 2x2 decomposition of analyze.py
recomputed with the order-2 Hill number N2 (already stored in every score row) in place of N1.

CPU only; reads results/scores, writes results/analysis/summary_n2.json. The N1 columns are recomputed in the same
run and must equal the point estimates of results/analysis/summary.json (checked when that file exists).

  python scripts/analyze_n2.py [--config configs/phase1_pinned.yaml] [--n_boot 10000]
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from common import all_model_keys, load_config, results_dir
from analyze import hboot, load_scores
from p0.metrics import shapley_2x2

FINALS = ("final", "instruct_final")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n_boot", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    n_boot = a.n_boot or cfg["analysis"]["n_boot"]
    rdir = results_dir(cfg)
    S = load_scores(rdir)
    out = {"n_boot": n_boot, "rows": []}
    for fam in cfg["families"]:
        keys = [k for k in all_model_keys(cfg, fam) if (fam, k, "chat") in S and (fam, k, "base") in S]
        post = next((k for k in FINALS if k in keys), None)
        if "base" not in keys or post is None:
            continue
        uids = set.intersection(*[set(S[(fam, k, c)]) for k in ("base", post) for c in ("base", "chat")])
        uids = sorted(u for u in uids if S[(fam, "base", "base")][u]["tier"] != 0)
        for order, field in ((1, "N1"), (2, "N2")):
            rng = np.random.default_rng([cfg["seed"], order])
            L = lambda r: math.log(r[field])
            rows = []
            for u in uids:
                bb, ba = S[(fam, "base", "base")][u], S[(fam, "base", "chat")][u]
                ab, aa = S[(fam, post, "base")][u], S[(fam, post, "chat")][u]
                d = shapley_2x2(L(bb), L(ba), L(ab), L(aa))
                d.update(task=bb["task"], tier=bb["tier"], uid=u)
                rows.append(d)
            for tier in (1, 2):
                tr = [r for r in rows if r["tier"] == tier]
                if not tr:
                    continue
                vf = {"G": lambda r: r["G"], "C": lambda r: r["context"]}
                G = hboot(tr, vf, lambda m: m["G"], n_boot, rng)
                out["rows"].append(dict(family=fam, post=post, tier=tier, order=order, n=len(tr), G=G,
                                        format_share=hboot(tr, vf, lambda m: m["C"] / m["G"], n_boot, rng),
                                        share_defined=bool(G["lo"] > 0 or G["hi"] < 0)))
                print(f"{fam} tier {tier} N{order}: G = {G['est']:.3f} [{G['lo']:.3f}, {G['hi']:.3f}]", flush=True)
    ref = rdir / "analysis" / "summary.json"
    if ref.exists():
        R = {(d["family"], d["post"], d["tier"]): d["G"]["est"] for d in json.loads(ref.read_text())["decomposition"]
             if d["split"] == "all"}
        worst = max((abs(r["G"]["est"] - R[(r["family"], r["post"], r["tier"])]) for r in out["rows"]
                     if r["order"] == 1 and (r["family"], r["post"], r["tier"]) in R), default=float("nan"))
        out["max_abs_diff_N1_vs_summary"] = worst
        print("max |G(N1) - summary.json| =", worst)
    (rdir / "analysis").mkdir(exist_ok=True)
    (rdir / "analysis" / "summary_n2.json").write_text(json.dumps(out, indent=1))
    print("wrote", rdir / "analysis" / "summary_n2.json")


if __name__ == "__main__":
    main()
