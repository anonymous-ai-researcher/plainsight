"""A13 to A15 tables (tab:rob-*) and macros (\\Rob...) from summary_trunc.json, summary_generic.json, summary_shots.json.
Usage: python scripts/make_robust_outputs.py --trunc <json> --generic <json> --shots <json> --a8 <summary_pareto.json>
       --paper <dir>"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p0 import figures as F  # noqa: E402

FIVE = ["olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b"]
PRIM = FIVE[:3]
EIGHT = ["olmo2_1b", "olmo2_7b", "olmo2_13b", "olmo2_32b", "olmo3_7b", "tulu3_8b", "qwen25_7b", "gemma2_9b"]
NAME = {"olmo2_1b": "OLMo~2 1B", "olmo2_7b": "OLMo~2 7B", "olmo2_13b": "OLMo~2 13B", "olmo2_32b": "OLMo~2 32B",
        "olmo3_7b": "Olmo~3 7B", "tulu3_8b": "T\\\"ulu~3 8B", "qwen25_7b": "Qwen2.5 7B", "gemma2_9b": "Gemma~2 9B"}
TAG = {"olmo2_1b": "OTwoOne", "olmo2_7b": "OTwoSeven", "olmo2_13b": "OTwoThirteen", "olmo2_32b": "OTwoThirtyTwo",
       "olmo3_7b": "OThree", "tulu3_8b": "Tulu", "qwen25_7b": "Qwen", "gemma2_9b": "Gemma"}
VARIANTS = ["base_k0", "base_k1", "base", "base_k5", "base_alt3"]
BLUE = ""            # review colour removed for the clean version


def neg(s):
    return s.replace("-", "$-$")


def sg(x, d=2):
    s = f"{x:+.{d}f}"
    return neg("0." + "0" * d if float(s) == 0 else s)


def pv(p):
    if p >= 0.995:
        return "1.00"
    if p >= 0.01:
        return f"{p:.2f}" if p >= 0.095 else f"{p:.3f}"
    if p < 1e-4:
        return "$<\\!10^{-4}$"
    m, e = f"{p:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def setting(cell):
    k, *r = cell.split("_")
    v = {x[0]: x[1:] for x in r}
    if k in ("steer", "gen") or k.startswith("rand"):
        return v["a"]
    if k == "temp":
        return v["T"]
    return f"{v[{'minp': 'm', 'topp': 'p', 'topk': 'k'}[k]]}/{v['T']}"


def temp_of(cell):
    return float(cell.split("_T")[-1])


def rng(xs, fmt):
    return f"{fmt(min(xs))} to {fmt(max(xs))}"


def main():
    ap = argparse.ArgumentParser()
    for k in ("trunc", "generic", "shots", "a8", "paper"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    T, G, S, A8 = (json.loads(Path(p).read_text()) for p in (a.trunc, a.generic, a.shots, a.a8))
    out = Path(a.paper) / "tables"
    M = []
    mac = lambda n, v: M.append(f"\\newcommand{{\\Rob{n}}}{{{v}}}")  # noqa: E731

    # ------------------------------------------------------------------------------------------------ A13
    OP = lambda f, c="base": T["families"][f][c]["operating_points"]  # noqa: E731
    TS = lambda f, c="base": T["families"][f][c]["tests"]  # noqa: E731
    for f in FIVE:
        for m, K in (("temp", "Temp"), ("minp", "Minp"), ("topp", "TopP"), ("topk", "TopK"), ("steer", "Steer")):
            o = OP(f)[m]
            mac(f"{K}Gain{TAG[f]}", sg(o["gain"]))
            mac(f"{K}Loss{TAG[f]}", f"{-100 * o['dvm']:.1f}")
    for m, K in (("minp", "Minp"), ("topp", "TopP"), ("topk", "TopK")):
        inv = [100 * OP(f)[m]["mechanism"]["invalid_kept"] for f in PRIM]
        alt = [100 * OP(f)[m]["mechanism"]["alt_kept"] for f in PRIM]
        mac(f"{K}InvRange", rng(inv, lambda x: f"{x:.0f}\\%"))
        mac(f"{K}AltRange", rng(alt, lambda x: f"{x:.0f}\\%"))
        ts = [temp_of(OP(f)[m]["cell"]) for f in PRIM]
        mac(f"{K}TRange", f"{min(ts):g}" if min(ts) == max(ts) else f"{min(ts):g} to {max(ts):g}")
    pt = max(TS(f)["minp_vs_topp"]["p_two"] for f in PRIM)
    assert all(TS(f)["minp_vs_topp"]["ci_task"]["est"] > 0 for f in PRIM)
    mac("MinpVsTopPPMax", f"{math.ceil(pt * 1000) / 1000:.3f}")
    pm = max(TS(f)[k]["p_holm"] for f in PRIM for k in ("topp_vs_temp", "topk_vs_temp"))
    assert pm < 1e-4          # the text writes "p < 10^{-4}"
    mac("TopVsTempPMax", "$10^{-4}$")
    assert T["predictions"]["topp_vs_temp"]["held_in"] == 3 and T["predictions"]["topk_vs_temp"]["held_in"] == 3
    assert T["predictions"]["minp_vs_topk"]["held_in"] == 0
    mac("MinpVsTopKPMin", pv(min(TS(f)["minp_vs_topk"]["p_holm"] for f in PRIM)))
    four = max(abs(OP(f)[m]["single_gain"]) for f in PRIM for m in ("steer", "temp", "minp", "topp"))
    mac("SingleMaxFour", f"{four:.3f}")
    mac("SingleMaxTopK", f"{max(OP(f)['topk']['single_gain'] for f in PRIM):.2f}")
    mac("SingleLossTopKMax", f"{max(-100 * OP(f)['topk']['single_dvm'] for f in PRIM):.1f}")
    same, dmax = True, 0.0
    for f in FIVE:
        for c in ("base", "chat"):
            for m in ("steer", "temp", "minp"):
                o8, o13 = A8["families"][f][c]["operating_points"][m], OP(f, c)[m]
                same &= o8["cell"] == o13["cell"]
                dmax = max(dmax, abs(o8["gain"] - o13["gain"]))
    assert same
    mac("AEightMaxDiff", f"{math.ceil(dmax * 1000) / 1000:.3f}")

    for c, lab, cap in (("base", "rob-trunc", "completion format (primary)"), ("chat", "rob-trunc-chat", "plain chat format")):
        L = ["% generated by scripts/make_robust_outputs.py; do not edit", "\\begin{table*}[t]", "\\centering\\small" + BLUE,
             "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}l rr lrr lrr lrr lrr@{}}", "\\toprule",
             " & \\multicolumn{2}{c}{steering} & \\multicolumn{3}{c}{temperature} & \\multicolumn{3}{c}{min-p} & "
             "\\multicolumn{3}{c}{top-p} & \\multicolumn{3}{c}{top-k} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}\\cmidrule(l){13-15}",
             "Family & gain & $\\Delta\\vmass$ & $T$ & gain & $\\Delta\\vmass$ & $m$/$T$ & gain & $\\Delta\\vmass$ & $p$/$T$ & gain & "
             "$\\Delta\\vmass$ & $k$/$T$ & gain & $\\Delta\\vmass$ \\\\", "\\midrule"]
        for f in FIVE:
            if f == "olmo3_7b":
                L.append("\\addlinespace")
            o = OP(f, c)
            r = [NAME[f], sg(o["steer"]["gain"]), sg(100 * o["steer"]["dvm"], 1)]
            for m in ("temp", "minp", "topp", "topk"):
                r += [setting(o[m]["cell"]), sg(o[m]["gain"]), sg(100 * o[m]["dvm"], 1)]
            L.append(" & ".join(r) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}",
              (f"\\caption{{A13, {cap}, 28 confirmation tasks: the operating point of each method ($T$: the temperature; $\\minp$, $p$, $k$: the threshold of min-p, the mass kept by top-p, and the number of tokens kept by top-k, each applied after the temperature $T$; chosen on the held-out tasks "
              "with the rule of A8), its gain in $\\log\\Neff$ (nats), and its change of valid mass (points). All methods "
              "were computed in one run on RTX 6000 Ada GPUs; the operating points of steering, temperature, and min-p "
              "are those of A8 (Table~\\ref{tab:a8}), and their gains differ from A8 by at most \\RobAEightMaxDiff{} nats "
              "in each of the two formats.}" if c == "base" else
               "\\caption{A13, plain chat format, 28 confirmation tasks: columns as in Table~\\ref{tab:rob-trunc}; the operating "
               "points of steering, temperature, and min-p are those of A8 in this format (Table~\\ref{tab:a8-chat}).}"),
              f"\\label{{tab:{lab}}}", "\\end{table*}"]
        (out / f"{lab.replace('-', '_')}.tex").write_text("\n".join(L) + "\n")

    L = ["% generated by scripts/make_robust_outputs.py; do not edit", "\\begin{table*}[t]", "\\centering\\small" + BLUE,
         "\\setlength{\\tabcolsep}{3.2pt}", "\\begin{tabular}{@{}l rrr rrr rrr ll@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{alternatives kept (\\%)} & \\multicolumn{3}{c}{invalid token kept (\\%)} & "
         "\\multicolumn{3}{c}{single-answer gain} & \\multicolumn{2}{c}{min-p minus} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-12}",
         "Family & min-p & top-p & top-k & min-p & top-p & top-k & min-p & top-p & top-k & top-p & top-k \\\\", "\\midrule"]
    for f in FIVE:
        if f == "olmo3_7b":
            L.append("\\addlinespace")
        o, t = OP(f), TS(f)
        r = [NAME[f]] + [f"{100 * o[m]['mechanism'][k]:.0f}" for k in ("alt_kept", "invalid_kept") for m in ("minp", "topp", "topk")]
        r += [sg(o[m]["single_gain"]) for m in ("minp", "topp", "topk")]
        pk = t["minp_vs_topk"].get("p_holm", t["minp_vs_topk"]["t_task"])
        r += [f"{sg(t['minp_vs_topp']['ci_task']['est'])} ({pv(t['minp_vs_topp']['p_two'])})",
              f"{sg(t['minp_vs_topk']['ci_task']['est'])} ({pv(pk)})"]
        L.append(" & ".join(r) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{A13, completion format, at the operating points of Table~\\ref{tab:rob-trunc}. Alternatives kept: mean "
          "share of a prompt's alternatives inside the kept set; invalid token kept: share of prompts whose most likely "
          "invalid token is inside it; single-answer gain: change of $\\log\\Neff$ on the single-answer questions (nats), "
          "where a gain is an error. Min-p minus: mean over tasks of the paired difference of $\\log\\Neff$, with the "
          "two-sided $p$ against top-p (no direction was registered) and the one-sided $p$ against top-k (registered "
          "prediction; Holm over the three primary families).}", "\\label{tab:rob-mech}", "\\end{table*}"]
    (out / "rob_mech.tex").write_text("\n".join(L) + "\n")

    PAIRS = [("topp_vs_temp", "top-p $-$ temp."), ("topk_vs_temp", "top-k $-$ temp."), ("minp_vs_topp", "min-p $-$ top-p"),
             ("minp_vs_topk", "min-p $-$ top-k"), ("steer_vs_topp", "steering $-$ top-p"), ("steer_vs_topk", "steering $-$ top-k")]
    TWO = {"minp_vs_topp", "steer_vs_topp", "steer_vs_topk"}
    L = ["% generated by scripts/make_robust_outputs.py; do not edit", "\\begin{table*}[t]", "\\centering\\small" + BLUE,
         "\\setlength{\\tabcolsep}{2.2pt}\\footnotesize", "\\begin{tabular}{@{}l " + "l" * len(PAIRS) + "@{}}", "\\toprule",
         "Family & " + " & ".join(lab for _, lab in PAIRS) + " \\\\", "\\midrule"]
    for c, head in (("base", "Completion format"), ("chat", "Plain chat format")):
        L.append(f"\\multicolumn{{{len(PAIRS) + 1}}}{{@{{}}l}}{{\\emph{{{head}}}}} \\\\")
        for f in FIVE:
            r = [NAME[f]]
            for k, _ in PAIRS:
                t = TS(f, c)[k]
                p = t["p_two"] if k in TWO else t.get("p_holm", t["t_task"])
                r.append(f"{sg(t['ci_task']['est'])} ({pv(p)})")
            L.append(" & ".join(r) + " \\\\")
        if c == "base":
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{A13: mean over the 28 confirmation tasks of the paired difference of $\\log\\Neff$ between two methods "
          "at their operating points (nats), with its task-level $p$. The first two columns and min-p against top-k are "
          "one-sided (the registered predictions; Holm-corrected over the three primary families in the completion "
          "format, uncorrected elsewhere); the other three are two-sided, since no direction was registered.}",
          "\\label{tab:rob-tests}", "\\end{table*}"]
    (out / "rob_tests.tex").write_text("\n".join(L) + "\n")
    ch = {f: TS(f, "chat") for f in PRIM}       # statements about the chat format made in the appendix text
    assert all(OP(f, "chat")["minp"]["gain"] > max(OP(f, "chat")[m]["gain"] for m in ("topk", "topp", "temp", "steer")) for f in PRIM)
    assert ch["olmo2_7b"]["minp_vs_topk"]["t_task"] < 0.01 and ch["qwen25_7b"]["minp_vs_topk"]["t_task"] < 0.01
    assert ch["tulu3_8b"]["minp_vs_topk"]["t_task"] > 0.01 and ch["tulu3_8b"]["minp_vs_topp"]["p_two"] > 0.01
    assert all(TS(f)["minp_vs_topp"]["ci_task"]["est"] > 0 for f in FIVE)
    for f in PRIM:
        for k, K in (("steer_vs_topp", "SteerVsTopP"), ("steer_vs_topk", "SteerVsTopK")):
            mac(f"{K}{TAG[f]}", sg(TS(f)[k]["ci_task"]["est"]))

    # figure of the four samplers' paths (both formats) and the gains at a common loss of two points (as A8, interpolated)
    figs = Path(a.paper) / "figures"
    for c, nm in (("base", "trunc"), ("chat", "trunc_chat")):
        issues = F.fig_trunc(T, Path("/tmp/robust_fig"), context=c, name=f"fig_{nm}", first_letter=0 if c == "base" else 5)
        assert not issues, issues
        shutil.copy(f"/tmp/robust_fig/fig_{nm}.pdf", figs / f"{nm}.pdf")
    at = {f: {m: F.interp_at(F.trunc_paths(T["families"][f]["base"])[m], -2.0) for m in ("minp", "topk", "topp", "temp")} for f in FIVE}
    for f in FIVE:
        for m, K in (("minp", "Minp"), ("topk", "TopK"), ("topp", "TopP")):
            mac(f"{K}AtTwo{TAG[f]}", sg(at[f][m]))
    assert all(at[f]["minp"] > max(at[f]["topk"], at[f]["topp"]) + 0.04 for f in PRIM)       # statement in the text
    assert abs(at["olmo3_7b"]["minp"] - at["olmo3_7b"]["topk"]) < 0.01 and at["olmo2_1b"]["minp"] > at["olmo2_1b"]["topk"] + 0.1

    # ------------------------------------------------------------------------------------------------ A14
    GF = G["families"]
    for f in FIVE:
        E = GF[f]
        mac(f"Cos{TAG[f]}", f"{E['meta']['cos_v_vg']:.2f}")
        for m, K in (("gen", "Gen"), ("steer", "Dir")):
            o = E["operating_points"][m]
            mac(f"{K}Gain{TAG[f]}", sg(o["gain"]))
            mac(f"{K}Rec{TAG[f]}", f"{100 * o['recovery']:.0f}\\%")
            mac(f"{K}Loss{TAG[f]}", f"{-100 * o['dvm']:.1f}")
    mac("GenSingleMax", f"{max(abs(GF[f]['operating_points'][m]['single_gain']) for f in PRIM for m in ('gen', 'steer')):.3f}")
    pr = [GF[f]["meta"]["mu_g_along_v"] / GF[f]["meta"]["norm_v"] for f in PRIM]
    mac("GenProjRange", f"{min(pr):.2f} to {max(pr):.2f}")
    q = max(GF[f]["meta"]["cos_null_q99"] for f in FIVE)
    mac("CosNullMax", f"{math.ceil(q * 100) / 100:.2f}")
    assert G["predictions"]["steer_vs_gen"]["held_in"] == 2
    held = [f for f in PRIM if GF[f]["tests"]["steer_vs_gen"]["p_holm"] < 0.01]
    assert held == ["olmo2_7b", "tulu3_8b"]
    mac("DirVsGenPMax", pv(max(GF[f]["tests"]["steer_vs_gen"]["p_holm"] for f in held)))
    mac("DirVsGenPQwen", pv(GF["qwen25_7b"]["tests"]["steer_vs_gen"]["p_holm"]))
    mac("GenVsRandPMaxOther", pv(max(GF[f]["tests"]["gen_vs_random"]["t_task"] for f in ("olmo3_7b", "olmo2_1b"))))
    assert all(GF[f]["tests"]["gen_vs_random"]["p_holm"] < 0.01 for f in PRIM)
    L = ["% generated by scripts/make_robust_outputs.py; do not edit", "\\begin{table*}[t]", "\\centering\\small" + BLUE,
         "\\setlength{\\tabcolsep}{2.4pt}\\footnotesize", "\\begin{tabular}{@{}l rrr rrrr rrrr r ll@{}}", "\\toprule",
         " & & & & \\multicolumn{4}{c}{registered direction $v$} & \\multicolumn{4}{c}{generic direction $v_g$} & & "
         "\\multicolumn{2}{c}{tests ($p$)} \\\\", "\\cmidrule(lr){5-8}\\cmidrule(lr){9-12}\\cmidrule(l){14-15}",
         "Family & $\\cos$ & $\\tfrac{\\|v_g\\|}{\\|v\\|}$ & proj. & $\\alpha$ & gain & $\\Delta\\vmass$ & rec. & $\\alpha$ & gain & "
         "$\\Delta\\vmass$ & rec. & rand. & $v$ over $v_g$ & $v_g$ over rand. \\\\", "\\midrule"]
    for f in FIVE:
        if f == "olmo3_7b":
            L.append("\\addlinespace")
        E = GF[f]
        me, o = E["meta"], E["operating_points"]
        r = [NAME[f], f"{me['cos_v_vg']:.2f}", f"{me['norm_v_g_raw'] / me['norm_v']:.2f}", f"{me['mu_g_along_v'] / me['norm_v']:.2f}"]
        for m in ("steer", "gen"):
            r += [setting(o[m]["cell"]), sg(o[m]["gain"]), sg(100 * o[m]["dvm"], 1), f"{100 * o[m]['recovery']:.0f}"]
        r.append(neg(f"{100 * o['gen']['random_recovery']:.0f}"))
        for k in ("steer_vs_gen", "gen_vs_random"):
            t = E["tests"][k]
            r.append(f"{sg(t['ci_task']['est'])} ({pv(t.get('p_holm', t['t_task']))})")
        L.append(" & ".join(r) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{A14, completion format, 28 confirmation tasks. $\\cos$: cosine between the registered direction $v$ and "
          "the direction $v_g$ learned on generic text (99th percentile of the absolute cosine of 1000 random unit vectors: at most "
          "\\RobCosNullMax); norm ratio before rescaling; proj.: the component of the mean base-minus-post difference on generic text along $v$, as a fraction of the norm of $v$. For each direction, the strength $\\alpha$ at the operating point (A8 rule), its gain in "
          "$\\log\\Neff$ (nats), change of valid mass (points), and recovery (\\% of the gap); rand.: recovery of five random "
          "directions at the strength of $v_g$. Tests: mean over tasks of the paired difference of $\\log\\Neff$ with the "
          "one-sided task-level $p$ (Holm over the three primary families; uncorrected below the rule).}",
          "\\label{tab:rob-generic}", "\\end{table*}"]
    (out / "rob_generic.tex").write_text("\n".join(L) + "\n")

    # ------------------------------------------------------------------------------------------------ A15
    SF = S["families"]
    P = S["predictions"]
    mac("ShotsIViol", str(len(P["i_max_share"]["violations"])))
    mac("ShotsIChecked", str(P["i_max_share"]["checked"]))
    mac("ShotsIIViol", str(len(P["ii_sign"]["violations"])))
    mac("ShotsIIChecked", str(P["ii_sign"]["checked"]))
    mac("ShotsAgree", f"{math.ceil(S['agreement_with_main_study']['max_abs_diff_G'] * 1000) / 1000:.3f}")
    sh = lambda f, v, t: SF[f]["variants"][v][t]  # noqa: E731
    for v in P["i_max_share"]["violations"]:
        f, t, var = v.split("/")
        assert sh(f, var, t)["format_share"]["est"] < -0.5, v
    for v in P["ii_sign"]["violations"]:
        f, t, var = v.split("/")
        x = sh(f, var, t)["format_share"]
        assert sh(f, "base", t)["format_share"]["est"] > 0 > x["est"] and x["lo"] < 0 < x["hi"], v
    move, pos_all = {"tier1": 0.0, "tier2": 0.0}, []
    for f in EIGHT:
        for t in ("tier1", "tier2"):
            b = sh(f, "base", t)
            for v in VARIANTS:
                x = sh(f, v, t)
                if x["share_defined"]:
                    pos_all.append((x["format_share"]["est"], f, t, v))
                    if b["share_defined"] and v not in ("base", "base_k0"):
                        move[t] = max(move[t], abs(x["format_share"]["est"] - b["format_share"]["est"]))
    top = max(pos_all)
    assert top[1:] == ("olmo2_32b", "tier2", "base"), top
    mac("ShotsMoveSampling", f"{100 * move['tier1']:.0f}")
    mac("ShotsMoveKnowledge", f"{100 * move['tier2']:.0f}")
    mac("ShotsMaxPosRegistered", f"{100 * top[0]:.0f}\\%")
    mac("ShotsMaxPosOther", f"{100 * max(p[0] for p in pos_all if p[3] != 'base'):.0f}\\%")
    vm0 = [sh(f, "base_k0", t)["vm"]["vm_bb"] for f in EIGHT for t in ("tier1", "tier2")]
    mac("ShotsZeroVMRange", f"{min(vm0):.2f} to {max(vm0):.2f}")
    head = "0 shots & 1 shot & 3 shots (registered) & 5 shots & other three"
    for kind, lab in (("share", "rob-shots"), ("gap", "rob-shots-gap")):
        L = ["% generated by scripts/make_robust_outputs.py; do not edit", "\\begin{table*}[t]", "\\centering\\small" + BLUE,
             "\\setlength{\\tabcolsep}{2.8pt}", "\\begin{tabular}{@{}ll lllll@{}}", "\\toprule",
             f"Family & Tasks & {head} \\\\", "\\midrule"]
        for f in EIGHT:
            for t, tl in (("tier1", "sampling"), ("tier2", "knowledge")):
                r = [NAME[f] if t == "tier1" else "", tl]
                for v in VARIANTS:
                    x = sh(f, v, t)
                    if kind == "gap":
                        r.append(neg(f"{x['G']['est']:.2f}") + f" ({x['vm']['vm_bb']:.2f}, {x['vm']['vm_pb']:.2f})")
                    elif not x["share_defined"]:
                        r.append("n.s.")
                    else:
                        s = x["format_share"]
                        r.append(neg(f"{100 * s['est']:.0f} [{100 * s['lo']:.0f}, {100 * s['hi']:.0f}]"))
                L.append(" & ".join(r) + " \\\\")
        cap = ("A15: the format share (\\%, 95\\% interval) when the completion format has zero, one, three, or five demonstrations (shots) or three "
               "other demonstrations, paired with the plain chat format; n.s.: the interval of the gap includes zero, so "
               "the share is undefined and not reported (amendment A5)." if kind == "share" else
               "A15: the gap $G$ (nats) for each completion variant, with the mean valid mass of the base and of the post-trained model in that "
               "variant in parentheses. The two chat cells do not depend on the variant (Appendix~\\ref{app:decomp}).")
        L += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{cap}}}", f"\\label{{tab:{lab}}}", "\\end{table*}"]
        (out / f"{lab.replace('-', '_')}.tex").write_text("\n".join(L) + "\n")

    # ---- main-text table: every method at a common loss of two points (values from the A8 and A13 macros; best per family in bold)
    import re as _re
    vals = {}
    for tf in list(out.glob("*.tex")):
        for mm in _re.finditer(r"\\newcommand\{\\([A-Za-z]+AtTwo(?:OTwoSeven|Tulu|Qwen))\}\{([^}]*)\}", tf.read_text()):
            vals[mm.group(1)] = mm.group(2)
    for mm in _re.finditer(r"\\newcommand\{\\([A-Za-z]+AtTwo(?:OTwoSeven|Tulu|Qwen))\}\{([^}]*)\}", "\n".join(M)):
        vals[mm.group(1)] = mm.group(2)
    num_of = lambda t: float(t.replace("$-$", "-").replace("+", ""))
    rows = [("Steering", "AEightSteer"), ("Temperature", "AEightTemp"), ("Min-p", "AEightMinp"), ("Top-p", "RobTopP"), ("Top-k", "RobTopK")]
    cols = ["OTwoSeven", "Tulu", "Qwen"]
    best = {c: max(rows, key=lambda r: num_of(vals[f"{r[1]}AtTwo{c}"]))[1] for c in cols}
    assert best["Tulu"] == "AEightMinp" and best["Qwen"] == "AEightMinp"        # statement in the text
    L = [r"\begin{table}[t]", r"  \centering\small", r"  \begin{tabular}{@{}lccc@{}}", r"    \toprule",
         r"    Method & OLMo 2 7B & T\"ulu 3 8B & Qwen2.5 7B \\", r"    \midrule"]
    for lab, key in rows:
        cells = [(r"\textbf{\%s}" if best[c] == key else r"\%s") % f"{key}AtTwo{c}" for c in cols]
        L.append(("    \\rowcolor{minpshade} " if key == "AEightMinp" else "    ") + lab + " & " + " & ".join(cells) + r" \\")
    L += [r"    \bottomrule", r"  \end{tabular}",
          r"  \caption{Gain in $\log\Neff$ (nats) at a common loss of two points of valid mass, on the 28 confirmation tasks in the completion format. The min-p row is shaded, and bold marks the largest gain in each family. Each value is interpolated along the method's path in Figures~\ref{fig:pareto} and~\ref{fig:trunc}; these readings are descriptive and carry no test.}",
          r"  \label{tab:attwo}", r"\end{table}"]
    (out / "attwo_main.tex").write_text("\n".join(L) + "\n")
    (out / "robust_macros.tex").write_text("% generated by scripts/make_robust_outputs.py; do not edit\n" + "\n".join(M) + "\n")
    print(f"wrote {len(M)} macros, 7 tables, and 2 figures")


if __name__ == "__main__":
    main()
