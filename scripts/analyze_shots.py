"""Analysis of A15 (preregistration/PREREG_A13_A15.md). Writes results_dir/analysis_shots/summary_shots.json.

For every family, tier (1: sampling, 2: knowledge), and completion variant c in a15.completion, the 2x2 decomposition
of analyze.py with c in place of the three-shot format and the plain chat format as the aligned format: gap G and the
format share with 95% hierarchical bootstrap intervals (tasks, then prompts), defined only when the interval of G
excludes zero (amendment A5). Also the mean valid mass of each of the four cells.
Predictions (variants with at least one demonstration; base_k0 is reported):
  (i)  |format share| <= a15.max_share wherever it is defined;
  (ii) the format share keeps the sign it has under the registered three-shot format wherever it is defined under
       both and the registered interval excludes zero.
Agreement check: the registered context 'base' rescored here against the main study (results_phase1/analysis/
summary.json, when present), as the largest difference of the point estimate of G.
Usage: python scripts/analyze_shots.py --config configs/robust.yaml [--main_summary <summary.json>]
"""
from __future__ import annotations

import argparse
import json
import math
import zlib

import numpy as np

from analyze import hboot
from common import load_config, read_jsonl_gz, results_dir
from p0.metrics import shapley_2x2


def load(rd, fam, key, ctx):
    f = rd / "shots" / f"{fam}__{key}__{ctx}.jsonl.gz"
    return {r["uid"]: r for r in read_jsonl_gz(f)} if f.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_boot", type=int, default=None)
    ap.add_argument("--main_summary", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    C = cfg["a15"]
    n_boot = a.n_boot or cfg["analysis"]["n_boot"]
    rd = results_dir(cfg)
    out = {"n_boot": n_boot, "families": {}}
    L = lambda r: math.log(r["N1"])  # noqa: E731
    for fam in C["families"]:
        post = cfg["families"][fam]["main_post"]
        S = {(k, c): load(rd, fam, k, c) for k in ("base", post) for c in C["contexts"]}
        if any(v is None for v in S.values()):
            print(f"[skip] {fam}: incomplete ({sum(v is None for v in S.values())} files missing)", flush=True)
            continue
        uids = sorted(set.intersection(*[set(v) for v in S.values()]))
        out["families"][fam] = {"post": post, "variants": {}}
        for c in C["completion"]:
            rng = np.random.default_rng([cfg["seed"], zlib.crc32(f"{fam}|{c}".encode())])
            rows = []
            for u in uids:
                bb, ba = S[("base", c)][u], S[("base", "chat")][u]
                pb, pa = S[(post, c)][u], S[(post, "chat")][u]
                d = shapley_2x2(L(bb), L(ba), L(pb), L(pa))
                d.update(task=bb["task"], tier=bb["tier"], vm_bb=bb["valid_mass"], vm_ba=ba["valid_mass"],
                         vm_pb=pb["valid_mass"], vm_pa=pa["valid_mass"])
                rows.append(d)
            V = {}
            for tier in (1, 2):
                tr = [r for r in rows if r["tier"] == tier]
                vf = {"G": lambda r: r["G"], "C": lambda r: r["context"]}
                G = hboot(tr, vf, lambda m: m["G"], n_boot, rng)
                defined = bool(G["lo"] > 0 or G["hi"] < 0)
                V[f"tier{tier}"] = dict(n=len(tr), G=G, share_defined=defined,
                                        format_share=hboot(tr, vf, lambda m: m["C"] / m["G"], n_boot, rng),
                                        vm={k: float(np.mean([r[k] for r in tr])) for k in ("vm_bb", "vm_ba", "vm_pb", "vm_pa")})
            out["families"][fam]["variants"][c] = V
    reg = C["registered"]
    viol_i, viol_ii, checked_i, checked_ii = [], [], 0, 0
    for fam, F in out["families"].items():
        for tier in ("tier1", "tier2"):
            R = F["variants"][reg][tier]
            for c, V in F["variants"].items():
                if c == "base_k0":
                    continue
                x = V[tier]
                if x["share_defined"]:
                    checked_i += 1
                    if abs(x["format_share"]["est"]) > C["max_share"]:
                        viol_i.append(f"{fam}/{tier}/{c}")
                    rs = R["format_share"]
                    if R["share_defined"] and (rs["lo"] > 0 or rs["hi"] < 0) and c != reg:
                        checked_ii += 1
                        if np.sign(x["format_share"]["est"]) != np.sign(rs["est"]):
                            viol_ii.append(f"{fam}/{tier}/{c}")
    out["predictions"] = {"i_max_share": {"violations": viol_i, "checked": checked_i},
                          "ii_sign": {"violations": viol_ii, "checked": checked_ii}}
    ms = a.main_summary or (rd.parent / "results_phase1" / "analysis" / "summary.json")
    try:
        M = {(d["family"], d["tier"]): d["G"]["est"] for d in json.loads(open(ms).read())["decomposition"]
             if d["split"] == "all" and d["post"] == cfg["families"][d["family"]]["main_post"]}
        diffs = {f"{fam}/tier{t}": abs(F["variants"][reg][f"tier{t}"]["G"]["est"] - M[(fam, t)])
                 for fam, F in out["families"].items() for t in (1, 2) if (fam, t) in M}
        out["agreement_with_main_study"] = {"max_abs_diff_G": max(diffs.values()) if diffs else None, "per_cell": diffs}
    except FileNotFoundError:
        out["agreement_with_main_study"] = None
    od = rd / "analysis_shots"
    od.mkdir(exist_ok=True)
    (od / "summary_shots.json").write_text(json.dumps(out, indent=1))
    for fam, F in out["families"].items():
        for tier in ("tier1", "tier2"):
            cells = []
            for c, V in F["variants"].items():
                x = V[tier]
                s = f"{100 * x['format_share']['est']:+.0f}%" if x["share_defined"] else "n.s."
                cells.append(f"{c} G {x['G']['est']:.2f} share {s} vm_bb {x['vm']['vm_bb']:.2f}")
            print(f"A15 {fam} {tier}: " + " | ".join(cells), flush=True)
    print("predictions:", json.dumps(out["predictions"]), flush=True)
    print("agreement:", json.dumps((out["agreement_with_main_study"] or {}).get("max_abs_diff_G")), flush=True)


if __name__ == "__main__":
    main()
