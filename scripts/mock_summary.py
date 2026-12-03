"""SYNTHETIC summary with the exact schema of results/analysis/summary.json, used ONLY to design and audit figure
layouts before real results exist. Values are invented. Output goes to results_mock/ and every file is prefixed mock_.
Never cite or copy anything produced from this file into the paper.

Usage: python scripts/mock_summary.py && python scripts/make_figures.py --mock
"""
from __future__ import annotations

import json
import math

import numpy as np

from common import ROOT


def ci(est, half, n_tasks=6, n_rows=72, skew=0.0):
    return {"est": float(est), "lo": float(est - half * (1 - skew)), "hi": float(est + half * (1 + skew)),
            "n_tasks": n_tasks, "n_rows": n_rows}


def sig(x, mid, w):
    return 1 / (1 + np.exp(-(x - mid) / w))


def main():
    rng = np.random.default_rng(7)
    S = {"model_means": [], "decomposition": [], "stage_gaps": [], "h1a": [], "temperature": [], "lens": [],
         "patching": [], "pass": {}, "h1a_points": [], "_synthetic": True}
    fams = {
        "olmo3_7b": dict(L=32, posts=["instruct_sft", "instruct_dpo", "instruct_final", "rlzero_general"],
                         main="instruct_final"),
        "olmo2_1b": dict(L=16, posts=["sft", "dpo", "final"], main="final"),
    }
    # log N1 per (model, context) for tier 1 and tier 2
    LN = {
        1: {"base": (1.42, 1.30), "sft": (0.98, 0.70), "dpo": (0.80, 0.42), "final": (0.70, 0.28), "rlzero": (1.30, 1.12)},
        2: {"base": (2.21, 2.03), "sft": (1.62, 1.18), "dpo": (1.31, 0.74), "final": (1.12, 0.49), "rlzero": (2.08, 1.86)},
    }
    gam = {"sft": 1.55, "dpo": 2.10, "final": 2.55, "rlzero": 1.18}
    for fam, f in fams.items():
        keys = ["base"] + f["posts"]
        sk = {k: ("base" if k == "base" else "rlzero" if "rlzero" in k else "sft" if k.endswith("sft")
                  else "dpo" if k.endswith("dpo") else "final") for k in keys}
        shrink = 0.85 if fam == "olmo2_1b" else 1.0
        for k in keys:
            for ci_, c in enumerate(("base", "chat")):
                for tier in (1, 2):
                    v = LN[tier][sk[k]][ci_] * (shrink if k != "base" else 1.0)
                    S["model_means"].append(dict(family=fam, model=k, context=c, tier=tier,
                                                 logN1=ci(v, 0.09 + 0.03 * tier, n_tasks=10 if tier == 1 else 6),
                                                 valid_mass=ci(0.9 - 0.1 * (c == "base") * (k != "base"), 0.03)))
        for k in f["posts"]:
            for tier in (1, 2):
                Lbb, Lba = LN[tier]["base"]
                Lab, Laa = (x * (shrink) for x in LN[tier][sk[k]])
                G = Lbb - Laa
                C = 0.5 * ((Lbb - Lba) + (Lab - Laa))
                W = 0.5 * ((Lbb - Lab) + (Lba - Laa))
                I = Lbb - Lba - Lab + Laa
                S["decomposition"].append(dict(family=fam, post=k, tier=tier, G=ci(G, 0.16),
                                               context_share=ci(C / G, 0.07), weight_share=ci(W / G, 0.07),
                                               interaction_frac=ci(I / G, 0.05)))
                for ref in ("base", "chat"):
                    g = gam[sk[k]] * (0.92 if ref == "chat" else 1.0)
                    S["h1a"].append(dict(family=fam, post=k, base_context=ref, tier=tier, gamma=ci(g, 0.14),
                                         r2=ci(0.58 if tier == 2 else 0.44, 0.06), spearman=ci(0.71, 0.05)))
        order = keys if "rlzero_general" not in keys else [k for k in keys if "rlzero" not in k]
        for a, b in zip(order[:-1], order[1:]):
            for tier in (1, 2):
                S["stage_gaps"].append(dict(family=fam, frm=a, to=b, tier=tier, gap=ci(0.3, 0.1)))
        # temperature oracle curves
        Ts = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0]
        lt = np.log2(Ts)
        for k in f["posts"]:
            for tier in (1, 2):
                base_l = LN[tier]["base"][0] * 0.95
                post_l = LN[tier][sk[k]][1]
                ln = post_l + (base_l + 0.9 - post_l) * sig(lt, 1.6, 0.55) - 0.25 * sig(-lt, 1.2, 0.5)
                ln[4] = post_l
                vm = 0.93 - 0.55 * sig(lt, 1.55, 0.45)
                vm[4] = 0.93 - 0.55 * sig(0, 1.55, 0.45)
                band = 0.05 + 0.02 * np.abs(lt)
                vm1 = vm[4]
                ok = [j for j in range(len(Ts)) if vm[j] >= vm1 - 0.02]
                best = max(ok, key=lambda j: ln[j])
                rec = (ln[best] - post_l) / (base_l - post_l)
                S["temperature"].append(dict(
                    family=fam, post=k, tier=tier, recovery_fraction=ci(rec, 0.05), median_best_T=Ts[best],
                    curve=dict(T=Ts, log_n1=ln.tolist(), log_n1_lo=(ln - band).tolist(), log_n1_hi=(ln + band).tolist(),
                               valid_mass=vm.tolist(), valid_mass_lo=(vm - 0.02).tolist(), valid_mass_hi=(vm + 0.02).tolist(),
                               base_log_n1=float(base_l), base_valid_mass=0.9)))
        # lens profiles
        L = f["L"]
        x = np.arange(L) / (L - 1)
        for k in keys:
            for ci_, c in enumerate(("base", "chat")):
                for tier in (1, 2):
                    end = LN[tier][sk[k]][ci_]
                    start = LN[tier]["base"][0] + 1.1
                    mid = 0.62 if k != "base" else 0.55
                    prof = start + (end - start) * sig(x, mid, 0.09) + 0.03 * rng.standard_normal(L)
                    vmp = 0.02 + 0.88 * sig(x, 0.55, 0.08)
                    S["lens"].append(dict(family=fam, model=k, context=c, tier=tier, log_n1=prof.tolist(),
                                          valid_mass=vmp.tolist(), kl=(3.0 * (1 - sig(x, 0.7, 0.1))).tolist(),
                                          rms=(1 + 6 * x).tolist()))
        # patching screen
        for k in [f["main"]] + ([p for p in f["posts"] if "rlzero" in p]):
            layers = []
            pv = []
            peak = 0.68 if "rlzero" not in k else 0.25
            for l in range(L):
                xl = l / (L - 1)
                last = 0.04 + peak * sig(xl, 0.42, 0.07) - 0.30 * sig(xl, 0.86, 0.05) + 0.025 * rng.standard_normal()
                allp = min(0.97, last + 0.18 * sig(xl, 0.3, 0.1))
                sh = 0.03 + 0.03 * rng.standard_normal()
                rd = 0.0 + 0.02 * rng.standard_normal()
                p = 10 ** (-(6 * max(0, last - 0.12) / 0.6)) if last > 0.12 else 0.4
                pv.append(p)
                layers.append(dict(layer=l, last_recovery=last, last_d_valid_mass=-0.004 - 0.01 * xl,
                                   all_recovery=allp, all_d_valid_mass=-0.01, shuffle_recovery=sh,
                                   shuffle_d_valid_mass=0.0, random_recovery=rd, random_d_valid_mass=-0.002,
                                   p_vs_controls=p))
            m = len(pv)
            order = np.argsort(pv)
            adj = np.empty(m)
            run = 0
            for rank, i in enumerate(order):
                run = max(run, min(1, (m - rank) * pv[i]))
                adj[i] = run
            for pl, a in zip(layers, adj):
                pl["p_holm"] = float(a)
            ok = [pl["layer"] for pl in layers if pl["p_holm"] < 0.01 and pl["last_recovery"] > 0]
            S["patching"].append(dict(family=fam, post=k, context="chat", n_prompts=180, layers=layers,
                                      passing_layers=ok))
        # H1a scatter points (centered log-probs)
        for tier, n in ((1, 700), (2, 2600)):
            g = gam["final"]
            xs = rng.normal(0, 1.4 if tier == 2 else 0.9, n)
            ys = g * xs + rng.normal(0, 1.1, n) - 0.15 * xs ** 2
            ys -= ys.mean()
            S["h1a_points"] += [dict(family=fam, post=f["main"], tier=tier, x=float(a), y=float(b))
                                for a, b in zip(xs, ys)]
    out = ROOT / "results_mock"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mock_summary.json").write_text(json.dumps(S))
    print("wrote", out / "mock_summary.json")


if __name__ == "__main__":
    main()
