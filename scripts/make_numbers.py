"""Write LaTeX macros for the paper from the analysis summaries.

Usage:
  python scripts/make_numbers.py --out /path/to/paper/numbers.tex [--results /path/to/results]

Reads results/analysis/summary.json (pre-registered aligned format: chat) and, when present,
results/analysis_chat_cue/summary.json (amendment A1). Every number in the paper's results comes from a
macro written here; macros without results keep the blue placeholder so they cannot be mistaken for results.

Macro naming: <Quantity><Family><Checkpoint><Tier>[Cue]
  Family: OThree (Olmo 3 7B), OTwo (OLMo 2 1B); Checkpoint: Base, SFT, DPO, Final, RLZero; Tier: TOne, TTwo.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import load_config, results_dir

PLACEHOLDER = r"\NumPlaceholder{%s}"
FAM = {"olmo3_7b": "OThree", "olmo2_1b": "OTwo"}
CK = {"base": "Base", "sft": "SFT", "dpo": "DPO", "final": "Final", "instruct_sft": "SFT", "instruct_dpo": "DPO",
      "instruct_final": "Final", "rlzero_general": "RLZero"}
TIER = {1: "TOne", 2: "TTwo"}
LENS_MIN_GAP = 0.1  # same rule as the lens figure


def num(x, nd=2):
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def ci(d, nd=2, scale=1.0):
    return f"{num(scale * d['est'], nd)} [{num(scale * d['lo'], nd)}, {num(scale * d['hi'], nd)}]"


def pct_ci(d):
    return f"{num(100 * d['est'], 0)}\\% [{num(100 * d['lo'], 0)}, {num(100 * d['hi'], 0)}]"


def get(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def lens_depth(lens, fam, main_post, tier):
    """Depth from which the base-minus-post gap stays at or above half of its output value."""
    b = get(lens, family=fam, model="base", context="base", tier=tier)
    p = get(lens, family=fam, model=main_post, context="chat", tier=tier)
    if not b or not p:
        return None
    d = [x - y for x, y in zip(b["log_n1"], p["log_n1"])]
    if d[-1] < LENS_MIN_GAP:
        return "none"
    below = [i for i, v in enumerate(d) if v < 0.5 * d[-1]]
    k = below[-1] + 1 if below else 0
    return k / (len(d) - 1)


def first_qualifying_layer(p, rec_min=0.5, vm_tol=0.02):
    for L in p["layers"]:
        r, v = L["last_recovery"], L["last_d_valid_mass"]
        if r is not None and v is not None and r >= rec_min and v >= -vm_tol:
            return L
    return None


def summary_macros(s, cfg, suffix=""):
    m = {}
    fams = [f for f in FAM if any(d["family"] == f for d in s["model_means"])]
    for fam in fams:
        F = FAM[fam]
        main_post = cfg["families"][fam]["main_post"]
        posts = sorted({d["post"] for d in s["decomposition"] if d["family"] == fam})
        for tier in (1, 2):
            T = TIER[tier]
            # effective answers in each native format
            for model, ctx in [("base", "base")] + [(p, "chat") for p in posts]:
                mm = get(s["model_means"], family=fam, model=model, context=ctx, tier=tier)
                if mm:
                    m[f"Neff{F}{CK[model]}{T}{suffix}"] = num(math.exp(mm["logN1"]["est"]), 1)
                    m[f"VM{F}{CK[model]}{T}{suffix}"] = num(mm["valid_mass"]["est"], 2)
            mm = get(s["model_means"], family=fam, model="base", context="chat", tier=tier)
            if mm:
                m[f"Neff{F}BaseChat{T}{suffix}"] = num(math.exp(mm["logN1"]["est"]), 1)
                m[f"VM{F}BaseChat{T}{suffix}"] = num(mm["valid_mass"]["est"], 2)
            for post in posts:
                P = CK[post]
                d = get(s["decomposition"], family=fam, post=post, tier=tier)
                if not d:
                    continue
                G = d["G"]
                m[f"Gap{F}{P}{T}{suffix}"] = ci(G)
                m[f"GapRatio{F}{P}{T}{suffix}"] = num(math.exp(G["est"]), 1) + r"$\times$"
                sig = min(G["lo"], G["hi"]) > 0 or max(G["lo"], G["hi"]) < 0
                if sig:
                    m[f"Ctx{F}{P}{T}{suffix}"] = pct_ci(d["context_share"])
                    m[f"Wts{F}{P}{T}{suffix}"] = pct_ci(d["weight_share"])
                else:
                    m[f"Ctx{F}{P}{T}{suffix}"] = r"\textit{undefined}"
                    m[f"Wts{F}{P}{T}{suffix}"] = r"\textit{undefined}"
                t = get(s["temperature"], family=fam, post=post, tier=tier)
                if t and t.get("recovery_fraction"):
                    m[f"Temp{F}{P}{T}{suffix}"] = pct_ci(t["recovery_fraction"])
                h = get(s["h1a"], family=fam, post=post, base_context="base", tier=tier)
                if h:
                    m[f"Gamma{F}{P}{T}{suffix}"] = ci(h["gamma"])
                    m[f"Rsq{F}{P}{T}{suffix}"] = num(h["r2"]["est"], 2)
            for g in s["stage_gaps"]:
                if g["family"] == fam and g["tier"] == tier:
                    m[f"Step{F}{CK[g['to']]}{T}{suffix}"] = ci(g["gap"])
            dep = lens_depth(s["lens"], fam, main_post, tier)
            if dep is not None:
                m[f"LensDepth{F}{T}{suffix}"] = "none" if dep == "none" else num(dep, 2)
            c2 = s["pass"].get(f"c2_ci_width/{fam}/tier{tier}")
            if c2:
                m[f"CTwoWidth{F}{T}{suffix}"] = num(c2["width"], 2)
            rz = s["pass"].get(f"c1_rlzero_smaller/{fam}/tier{tier}")
            if rz:
                m[f"RLZeroDiff{F}{T}{suffix}"] = ci(rz["diff"])
        # patching (identical in both summaries; written once)
        if suffix == "":
            for p in s["patching"]:
                if p["family"] != fam:
                    continue
                P = CK[p["post"]]
                C = "Fs" if p["context"] == "base" else "Chat"
                m[f"PatchN{F}{P}{C}"] = str(p["n_prompts"])
                L = first_qualifying_layer(p)
                if L:
                    m[f"PatchLayer{F}{P}{C}"] = str(L["layer"])
                    m[f"PatchRec{F}{P}{C}"] = num(100 * L["last_recovery"], 0) + r"\%"
                    m[f"PatchVM{F}{P}{C}"] = num(100 * L["last_d_valid_mass"], 1)
                    m[f"PatchShuf{F}{P}{C}"] = num(100 * L["shuffle_recovery"], 0) + r"\%"
                    m[f"PatchRand{F}{P}{C}"] = num(100 * L["random_recovery"], 0) + r"\%"
                    m[f"PatchP{F}{P}{C}"] = num(L["p_holm"], 2)
                top = p["layers"][-1]
                m[f"PatchTopRec{F}{P}{C}"] = num(100 * top["last_recovery"], 0) + r"\%"
                m[f"PatchTopVM{F}{P}{C}"] = num(100 * top["last_d_valid_mass"], 1)
                m[f"PatchTopShuf{F}{P}{C}"] = num(100 * top["shuffle_recovery"], 0) + r"\%"
                ok = [L for L in p["layers"] if L["last_recovery"] is not None and L["last_recovery"] >= 0.5]
                if ok:
                    L = ok[0]
                    m[f"PatchFirstHalfLayer{F}{P}{C}"] = str(L["layer"])
                    m[f"PatchFirstHalfRec{F}{P}{C}"] = num(100 * L["last_recovery"], 0) + r"\%"
                    m[f"PatchFirstHalfVM{F}{P}{C}"] = num(100 * L["last_d_valid_mass"], 1)
                    m[f"PatchFirstHalfShuf{F}{P}{C}"] = num(100 * L["shuffle_recovery"], 0) + r"\%"
                    m[f"PatchFirstHalfRand{F}{P}{C}"] = num(100 * L["random_recovery"], 0) + r"\%"
                else:
                    m[f"PatchFirstHalfLayer{F}{P}{C}"] = "none"
                    for q in ("Rec", "VM", "Shuf", "Rand"):
                        m[f"PatchFirstHalf{q}{F}{P}{C}"] = "n/a"
                m[f"PatchTopRand{F}{P}{C}"] = num(100 * top["random_recovery"], 0) + r"\%"
                m[f"PatchTopLayer{F}{P}{C}"] = str(top["layer"])
            n_screens = sum(1 for p in s["patching"])
            n_pass = sum(1 for v in s["pass"]["c3_patching"].values() if v.get("pass"))
            m["CThreeScreens"] = str(n_screens)
            m["CThreePassing"] = str(n_pass)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--results", default=None, help="results directory (default: from config)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = Path(args.results) if args.results else results_dir(cfg)

    macros = {k: PLACEHOLDER % k for k in ["ShareScale", "ShareComponent", "ShareResidual", "PredictHitRate"]}
    s = json.loads((rd / "analysis" / "summary.json").read_text())
    macros.update(summary_macros(s, cfg))
    cue = rd / "analysis_chat_cue" / "summary.json"
    if cue.exists():
        macros.update(summary_macros(json.loads(cue.read_text()), cfg, suffix="Cue"))
    # headline macros kept from the outline
    if "GapRatioOThreeFinalTTwo" in macros:
        macros["GapInstructTotal"] = macros["GapRatioOThreeFinalTTwo"]
    if "CtxOThreeFinalTOne" in macros:
        macros["ShareContext"] = macros["CtxOThreeFinalTOne"]

    bad = [k for k in macros if not k.isalpha()]
    assert not bad, f"macro names must be letters only: {bad}"
    lines = [f"% AUTO-GENERATED by scripts/make_numbers.py from {rd}/analysis*/summary.json. Do not edit.",
             r"\providecommand{\NumPlaceholder}[1]{\textcolor{blue}{\textbf{??}}}"]
    for k in sorted(macros):
        lines.append(f"\\newcommand{{\\{k}}}{{{macros[k]}}}")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}: {len(macros)} macros")


if __name__ == "__main__":
    main()
