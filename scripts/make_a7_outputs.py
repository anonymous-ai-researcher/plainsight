"""A7 outputs for the paper from summary_a7.json and the raw A7 rows: figure (fig_a7), main table (tab:a7), the
per-task table (tab:a7-tasks), and macros (A7*). Usage:
  python scripts/make_a7_outputs.py --results <dir with a7/ and analysis_a7/> --paper <paper dir> [--figs <dir>]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p0 import figures as F  # noqa: E402

FAMS = ["olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b"]
TAG = {"olmo2_7b": "OTwoSeven", "tulu3_8b": "Tulu", "qwen25_7b": "Qwen", "olmo3_7b": "OThree", "olmo2_1b": "OTwoOne"}
NAME = {"olmo2_7b": "OLMo~2 7B", "tulu3_8b": "T\\\"ulu~3 8B", "qwen25_7b": "Qwen2.5 7B", "olmo3_7b": "Olmo~3 7B",
        "olmo2_1b": "OLMo~2 1B"}
TASKNAME = {
    "great_lakes": "Great Lakes", "oceans": "oceans", "nordic_countries": "Nordic countries",
    "un_security_council": "UN Security Council (P5)", "japanese_main_islands": "main islands of Japan",
    "german_states": "German states", "mexican_states": "Mexican states", "indian_states": "Indian states",
    "italian_regions": "Italian regions", "spanish_communities": "Spanish communities",
    "brazilian_states": "Brazilian states", "central_american_countries": "Central American countries",
    "asean_members": "ASEAN members", "uk_countries": "countries of the UK", "ivy_league": "Ivy League",
    "chess_pieces": "chess pieces", "card_suits": "card suits", "platonic_solids": "Platonic solids",
    "basic_tastes": "basic tastes", "dna_bases": "DNA bases", "quark_flavors": "quark flavors",
    "galilean_moons": "Galilean moons", "dwarf_planets": "dwarf planets", "arabian_peninsula": "Arabian Peninsula states",
    "taxonomic_ranks": "taxonomic ranks", "ancient_wonders": "Seven Wonders", "beatles": "Beatles",
    "amino_acids": "amino acids"}


NAME9 = {"olmo2_13b": "OLMo~2 13B", "gemma2_9b": "Gemma~2 9B", "olmo2_32b": "OLMo~2 32B"}


def runs(ls):
    """[32, 33, 34, 36] -> '32--34, 36'; [] -> 'none'."""
    ls = sorted(int(x) for x in ls)
    if not ls:
        return "none"
    out, a = [], ls[0]
    for p, q in zip(ls, ls[1:] + [None]):
        if q != p + 1:
            out.append(f"{a}" if a == p else f"{a}--{p}")
            a = q
    return ", ".join(out)


def lg(x):
    return math.log(max(x, 1e-300))


def pct(x):
    v = round(100 * x)
    return f"$-${-v}" if v < 0 else f"{v}"


def num(x, d=1, sign=True):
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if round(x, d) == 0:
        s = s.lstrip("+")
    return s.replace("-", "$-$") if s.startswith("-") else s


def pfmt(p):
    if p is None:
        return "--"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--figs", default=None)
    ap.add_argument("--min_gap", type=float, default=0.1)
    ap.add_argument("--scale", default=None, help="A9 results dir (scale/ and analysis_scale/): adds three families")
    a = ap.parse_args()
    R, P = Path(a.results), Path(a.paper)
    S = json.loads((R / "analysis_a7" / "summary_a7.json").read_text())
    rows = {}
    for f in FAMS:
        rr = [json.loads(l) for l in gzip.open(R / "a7" / f"{f}__a7.jsonl.gz", "rt")]
        rows[f] = [r for r in rr if lg(r["base"][1]) - lg(r["post_clean"][1]) >= a.min_gap]
    C = F.a7_cells(rows, S)
    SC = None
    if a.scale:
        RS = Path(a.scale)
        SC = json.loads((RS / "analysis_scale" / "summary_scale.json").read_text())
        rs, ad = {}, {"families": {}}
        for f, E in SC["families"].items():
            rr = [json.loads(l) for l in gzip.open(RS / "scale" / f"{f}__confirm.jsonl.gz", "rt")]
            rs[f] = [r for r in rr if lg(r["base"][1]) - lg(r["post_clean"][1]) >= a.min_gap]
            c = E["confirm"]
            ad["families"][f] = {"steer_layer": E["chosen_layer"], "steer": {
                "recovery": c["recovery"], "dvm": c["dvm"], "per_task_recovery": c["per_task_recovery"],
                "t_task": c["t_task"], "flip_task": c["flip_task"], "p_holm": c["p_holm"], "a7": c["a7"],
                "primary": True, "controls": {"steer_rand": {"ci_task": c["ci_task"], "t_task": c["t_task"],
                                                             "flip_task": c["flip_task"],
                                                             "n_tasks_positive": c["n_tasks_positive"]}}}}
        C.update(F.a7_cells(rs, ad))
    issues = F.fig_a7(C, Path(a.figs or P / "figures"))
    print("figure audit:", issues)
    (Path(a.figs or P / "figures") / "fig_a7.pdf").rename(P / "figures" / "a7.pdf") if (Path(a.figs or P / "figures") / "fig_a7.pdf").exists() else None
    json.dump(C, open(R / "analysis_a7" / "a7_cells.json", "w"), indent=1)

    # ---------------- macros
    M = []
    def mac(n, v):
        M.append(f"\\newcommand{{\\A7{n}}}{{{v}}}".replace("\\A7", "\\ASeven"))
    mac("Tasks", S["families"]["olmo2_7b"]["n_tasks"])
    np_ = [C[f]["n_prompts"] for f in FAMS]
    mac("PromptsMin", min(np_)); mac("PromptsMax", max(np_))
    for f in FAMS:
        t = TAG[f]
        mac(f"Prompts{t}", C[f]["n_prompts"])
        for kind, K in (("steer", "Steer"), ("a4", "Patch")):
            c = C[f][kind]
            r = c["recovery"]
            mac(f"{K}Rec{t}", pct(r["est"])); mac(f"{K}Lo{t}", pct(r["lo"])); mac(f"{K}Hi{t}", pct(r["hi"]))
            mac(f"{K}VM{t}", num(100 * c["dvm"], 2))
            mac(f"{K}Layer{t}", C[f][f"{kind}_layer"])
            mac(f"{K}P{t}", pfmt(c["p_holm"] if c["p_holm"] is not None else c["t_task"]))
            for cn, cc in c["controls"].items():
                CN = {"steer_rand": "Rand", "a4_rand": "Rand", "a4_cross": "Cross"}[cn]
                mac(f"{K}{CN}Rec{t}", pct(cc["recovery"]["est"]))
                mac(f"{K}{CN}Pos{t}", cc["n_pos"])
                mac(f"{K}{CN}P{t}", pfmt(cc["t_task"]))
            mac(f"{K}TasksHalf{t}", sum(v >= 0.5 for v in c["per_task"].values()))
            mac(f"{K}TasksNeg{t}", sum(v < 0 for v in c["per_task"].values()))
    if SC:
        TG = {"olmo2_13b": "OTwoThirteen", "gemma2_9b": "Gemma", "olmo2_32b": "OTwoThirtyTwo"}
        for f, E in SC["families"].items():
            t, c, sc = TG[f], E["confirm"], E["screen"][str(E["chosen_layer"])]
            M.append(f"\\newcommand{{\\ANineLayer{t}}}{{{E['chosen_layer']}}}")
            M.append(f"\\newcommand{{\\ANineLayers{t}}}{{{E['n_layers']}}}")
            M.append(f"\\newcommand{{\\ANineRec{t}}}{{{pct(c['recovery']['est'])}}}")
            M.append(f"\\newcommand{{\\ANineRecFine{t}}}{{{100 * c['recovery']['est']:.1f}}}")
            M.append(f"\\newcommand{{\\ANineLo{t}}}{{{pct(c['recovery']['lo'])}}}")
            M.append(f"\\newcommand{{\\ANineHi{t}}}{{{pct(c['recovery']['hi'])}}}")
            M.append(f"\\newcommand{{\\ANineVM{t}}}{{{num(100 * c['dvm'], 2)}}}")
            M.append(f"\\newcommand{{\\ANineRand{t}}}{{{pct(c['random_recovery'])}}}")
            M.append(f"\\newcommand{{\\ANinePos{t}}}{{{c['n_tasks_positive']}/{E['n_tasks_confirm']}}}")
            M.append(f"\\newcommand{{\\ANineP{t}}}{{{pfmt(c['p_holm'])}}}")
            M.append(f"\\newcommand{{\\ANineHeldRec{t}}}{{{pct(sc['recovery'])}}}")
            M.append(f"\\newcommand{{\\ANineHeldVM{t}}}{{{num(100 * sc['dvm'], 2)}}}")
            M.append(f"\\newcommand{{\\ANineHeldP{t}}}{{{pfmt(sc['p_holm'])}}}")
            M.append(f"\\newcommand{{\\ANineAsix{t}}}{{{runs(E['a6_layers'])}}}")
            M.append(f"\\newcommand{{\\ANineN{t}}}{{{E['n_confirm']}}}")
        # valid-mass cost of steering in the six families where the direction restores diversity (limitations)
        six = [abs(100 * S["families"][f]["steer"]["dvm"]) for f in ("olmo2_7b", "tulu3_8b", "qwen25_7b")] + \
              [abs(100 * E["confirm"]["dvm"]) for E in SC["families"].values()]
        M.append(f"\\newcommand{{\\ASevenSteerCostMin}}{{{min(six):.1f}}}")
        M.append(f"\\newcommand{{\\ASevenSteerCostMax}}{{{max(six):.1f}}}")
        L9 = [r"% generated by scripts/make_a7_outputs.py", r"\begin{table*}[t]", r"\centering\small",
              r"\setlength{\tabcolsep}{2.3pt}", r"\begin{tabular}{@{}l r r r r l r r r r r r c@{}}", r"\toprule",
              r" & & \multicolumn{4}{c}{held-out tasks (layer choice)} & \multicolumn{7}{c}{28 confirmation tasks} \\",
              r"\cmidrule(lr){3-6}\cmidrule(lr){7-13}",
              r"Family & Layer & rec. (\%) & $\Delta\vmass$ & Holm $p$ & A6 layers & $n$ & rec. (\%) [95\% CI] & random & $\Delta\vmass$ & tasks $+$ & Holm $p$ & A7 \\",
              r"\midrule"]
        for f in ("olmo2_13b", "gemma2_9b", "olmo2_32b"):
            if f not in SC["families"]:
                continue
            E = SC["families"][f]; c = E["confirm"]; sc = E["screen"][str(E["chosen_layer"])]
            L9.append(f"{NAME9[f]} & {E['chosen_layer']}/{E['n_layers']} & {pct(sc['recovery'])} & {num(100 * sc['dvm'], 2)} & "
                      f"{pfmt(sc['p_holm'])} & {runs(E['a6_layers'])} & {E['n_confirm']} & "
                      f"{pct(c['recovery']['est'])} [{pct(c['recovery']['lo'])}, {pct(c['recovery']['hi'])}] & "
                      f"{pct(c['random_recovery'])} & {num(100 * c['dvm'], 2)} & {c['n_tasks_positive']}/{E['n_tasks_confirm']} & "
                      f"{pfmt(c['p_holm'])} & {'yes' if c['a7'] else 'no'} \\\\")
        L9 += [r"\bottomrule", r"\end{tabular}",
               r"\caption{A9: the one-dimensional steering direction in three more families (final checkpoints, completion format, RTX 6000 Ada). Layer: the layer chosen on the eight held-out tasks (largest recovery with a valid-mass change within two points), out of all layers; on the held-out tasks, its recovery, valid-mass change, and Holm-corrected $p$ (over layers, task-level $t$ test against ten random directions of the same norm), and the layers that meet A6 with the task as the unit. On the confirmation tasks ($n$: prompts with a gap of at least 0.1 nats): recovery with a 95\% interval from resampling tasks, the same for the random directions, valid-mass change in points, tasks whose paired difference is positive, Holm-corrected $p$ over the three families, and the A7 criterion.}",
               r"\label{tab:a9}", r"\end{table*}"]
        (P / "tables" / "a9_main.tex").write_text("\n".join(L9) + "\n")
    (P / "tables" / "a7_macros.tex").write_text("% generated by scripts/make_a7_outputs.py\n" + "\n".join(M) + "\n")

    # ---------------- main table
    L = [r"% generated by scripts/make_a7_outputs.py",
         r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{@{}l r r c r r c r r r r c@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{recovered (\%)} & & & \multicolumn{4}{c}{intervention minus control} & \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){8-11}",
         r"Family & Layer & $n$ & intervention [95\% CI] & control & $\Delta\vmass$ & & control & tasks $+$ & $t$ test $p$ & Holm $p$ & A7 \\",
         r"\midrule"]
    for kind, head in (("steer", "One-dimensional steering ($k=1$), registered A6 direction"),
                       ("a4", "Base residual at the decision position (A4)")):
        L.append(rf"\multicolumn{{12}}{{@{{}}l}}{{\textit{{{head}}}}} \\")
        for f in FAMS:
            c = C[f][kind]
            r = c["recovery"]
            first = True
            for cn, cc in c["controls"].items():
                lab = {"steer_rand": "random", "a4_rand": "random", "a4_cross": "other task"}[cn]
                if first:
                    met = "yes" if c["a7"] else ("no" if c["primary"] else "--")
                    nm = NAME[f] + ("" if c["primary"] else r"$^{\dagger}$")
                    L.append(f"{nm} & {C[f][kind + '_layer']} & {C[f]['n_prompts']} & "
                             f"{pct(r['est'])} [{pct(r['lo'])}, {pct(r['hi'])}] & {num(100 * cc['recovery']['est'], 0)} & "
                             f"{num(100 * c['dvm'], 2)} & & {lab} & {cc['n_pos']}/{C[f]['n_tasks']} & {pfmt(cc['t_task'])} & "
                             f"{pfmt(c['p_holm'])} & {met} \\\\")
                    first = False
                else:
                    L.append(f" & & & & {num(100 * cc['recovery']['est'], 0)} & & & {lab} & {cc['n_pos']}/{C[f]['n_tasks']} & "
                             f"{pfmt(cc['t_task'])} & & \\\\")
        if kind == "steer":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{A7: the pre-registered cells on the \ASevenTasks{} confirmation tasks (completion format, final checkpoints; $n$: prompts with a gap of at least 0.1 nats). Recovered: fraction of the gap, pooled over prompts, with a 95\% interval from resampling tasks; control: the same for the control (mean over 10 random directions of the same norm, or the base residual of the same template of the next task). $\Delta\vmass$: change of valid mass in points (tolerance $-2$). Tasks $+$: tasks whose mean paired difference to the control is positive. $p$: one-sided one-sample $t$ test of the task means against the control (A4: the larger of the two); Holm over the primary families of each cell. A7 criterion: recovery at least 50\%, $\Delta\vmass$ at least $-2$ points, Holm $p<0.01$. $^{\dagger}$Not a primary family; reported.}",
          r"\label{tab:a7}", r"\end{table*}"]
    (P / "tables" / "a7_main.tex").write_text("\n".join(L) + "\n")

    # ---------------- per-task table
    T = sorted(C["olmo2_7b"]["steer"]["per_task"].keys(), key=lambda k: TASKNAME[k].lower())
    L = [r"% generated by scripts/make_a7_outputs.py", r"\begin{table*}[t]", r"\centering\small",
         r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}l " + "r" * 10 + "@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{steering, $k=1$} & \multicolumn{5}{c}{base residual (A4)} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
         " & " + " & ".join([NAME[f].rsplit(" ", 1)[0] for f in FAMS] * 2) + r" \\",
         "Task & " + " & ".join([NAME[f].rsplit(" ", 1)[1] for f in FAMS] * 2) + r" \\",
         r"\midrule"]
    for k in T:
        vals = [C[f][kind]["per_task"].get(k) for kind in ("steer", "a4") for f in FAMS]
        L.append(TASKNAME[k] + " & " + " & ".join("--" if v is None else num(100 * v, 0, sign=False) for v in vals)
                 + r" \\")
    L.append(r"\midrule")
    L.append("pooled & " + " & ".join(pct(C[f][kind]["recovery"]["est"]) for kind in ("steer", "a4") for f in FAMS)
             + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{A7: percentage of the gap recovered in each confirmation task (ratio of the task's mean change of $\log\Neff$ to its mean gap), for the fixed steering cell and the fixed A4 cell of each family. Tasks with a small gap give unstable ratios, beyond $\pm100\%$ in a few cells; the pooled value (last row) weights tasks by their gap. --: no prompt of the task has a gap of at least 0.1 nats.}",
          r"\label{tab:a7-tasks}", r"\end{table*}"]
    (P / "tables" / "a7_tasks.tex").write_text("\n".join(L) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
