"""A8 outputs for the paper from summary_pareto.json (and summary_pareto_drop.json): the main figure (three primary
families, completion format), two appendix figures (all five families, completion and chat), the tables tab:a8 and
tab:a8-chat, and macros (AEight*), including the exploratory comparison at a matched valid-mass change of -2 points
on the confirmation tasks.
Usage: python scripts/make_a8_outputs.py --summary_dir <analysis_pareto> --paper <paper dir> [--figs <dir>]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p0 import figures as F  # noqa: E402

FAMS = ["olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b"]
PRIM = ["olmo2_7b", "tulu3_8b", "qwen25_7b"]
TAG = {"olmo2_7b": "OTwoSeven", "tulu3_8b": "Tulu", "qwen25_7b": "Qwen", "olmo3_7b": "OThree", "olmo2_1b": "OTwoOne"}
NAME = {"olmo2_7b": "OLMo~2 7B", "tulu3_8b": "T\\\"ulu~3 8B", "qwen25_7b": "Qwen2.5 7B", "olmo3_7b": "Olmo~3 7B",
        "olmo2_1b": "OLMo~2 1B"}


def num(x, d=2, sign=True):
    if x is None:
        return "--"
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if round(x, d) == 0:
        s = s.lstrip("+")
    return s.replace("-", "$-$")


def pct(x):
    if x is None:
        return "--"
    v = round(100 * x)
    return f"$-${-v}" if v < 0 else f"{v}"


def pf(p):
    if p is None or p != p:
        return "--"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def param(cell):
    m = re.match(r"steer_a(.+)$", cell)
    if m:
        return f"$\\alpha={m.group(1)}$"
    m = re.match(r"temp_T(.+)$", cell)
    if m:
        return f"$T={m.group(1)}$"
    m = re.match(r"minp_m(.+)_T(.+)$", cell)
    if m:
        return f"$m={m.group(1)}$, $T={m.group(2)}$"
    return cell


def short(cell):
    """Grid value only: alpha, T, or m/T."""
    m = re.match(r"(?:steer_a|temp_T)(.+)$", cell)
    if m:
        return m.group(1)
    m = re.match(r"minp_m(.+)_T(.+)$", cell)
    return f"{m.group(1)}/{m.group(2)}" if m else cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_dir", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--figs", default=None)
    a = ap.parse_args()
    S = json.loads((Path(a.summary_dir) / "summary_pareto.json").read_text())
    SD = json.loads((Path(a.summary_dir) / "summary_pareto_drop.json").read_text())
    P = Path(a.paper)
    fd = Path(a.figs or P / "figures")
    fd.mkdir(parents=True, exist_ok=True)
    print("audit main:", F.fig_pareto(S, fd, PRIM, "base", name="fig_pareto"))
    print("audit all base:", F.fig_pareto(S, fd, FAMS, "base", name="fig_pareto_all_base"))
    print("audit all chat:", F.fig_pareto(S, fd, FAMS, "chat", name="fig_pareto_all_chat"))
    for src, dst in (("fig_pareto", "pareto"), ("fig_pareto_all_base", "pareto_all_base"),
                     ("fig_pareto_all_chat", "pareto_all_chat")):
        if (fd / f"{src}.pdf").exists() and fd != P / "figures":
            (fd / f"{src}.pdf").replace(P / "figures" / f"{dst}.pdf")
        elif (fd / f"{src}.pdf").exists():
            (fd / f"{src}.pdf").replace(P / "figures" / f"{dst}.pdf")

    M = []
    mac = lambda n, v: M.append(f"\\newcommand{{\\AEight{n}}}{{{v}}}")
    for f in FAMS:
        for ctx, K in (("base", ""), ("chat", "Chat")):
            E = S["families"][f][ctx]
            t = TAG[f] + K
            for meth, MK in (("steer", "Steer"), ("temp", "Temp"), ("minp", "Minp")):
                o = E["operating_points"][meth]
                mac(f"{MK}Gain{t}", num(o["gain"])); mac(f"{MK}Rec{t}", pct(o["recovery"]))
                mac(f"{MK}VM{t}", num(100 * o["dvm"], 1)); mac(f"{MK}Par{t}", param(o["cell"]))
                mac(f"{MK}Single{t}", num(o.get("single_gain"), 3))
            for k, KK in (("steer_vs_temp", "VsTemp"), ("steer_vs_minp", "VsMinp"), ("steer_vs_random", "VsRand")):
                tt = E["tests"].get(k)
                if tt:
                    mac(f"{KK}{t}", num(tt["ci_task"]["est"])); mac(f"{KK}Lo{t}", num(tt["ci_task"]["lo"]))
                    mac(f"{KK}Hi{t}", num(tt["ci_task"]["hi"])); mac(f"{KK}P{t}", pf(tt.get("p_holm", tt["t_task"])))
                    mac(f"{KK}Pos{t}", f"{tt['n_tasks_positive']}/{tt['n_tasks']}")
            paths = F.pareto_paths(E)
            for meth, MK in (("steer", "Steer"), ("temp", "Temp"), ("minp", "Minp")):
                v = F.interp_at(paths[meth], -2.0)
                mac(f"{MK}AtTwo{t}", num(v))
            mac(f"BaseGain{t}", num(E["logn1_base"]["test"] - E["logn1_post"]["test"]))
            mac(f"BaseVM{t}", num(100 * (E["vm_base"]["test"] - E["vm_post"]["test"]), 1))
            # best tested min-p setting that keeps at least the base model's valid mass, against the base model
            vb, lb = E["vm_base"]["test"], E["logn1_base"]["test"]
            keep = [v[0] for k, v in E["frontier"]["test"].items() if k.startswith("minp") and v[1] >= vb]
            mac(f"MinpAtBaseVM{t}", num(max(keep) - lb) if keep else "--")
            dd = SD["families"][f][ctx]["tests"]["steer_vs_minp"]
            mac(f"VsMinpDrop{t}", num(dd["ci_task"]["est"])); mac(f"MinpDropped{t}", dd["n_dropped"])
    prim = [S["families"][f]["base"]["operating_points"] for f in ("olmo2_7b", "tulu3_8b", "qwen25_7b")]
    mac("SingleMaxPrim", f"{max(abs(o[m]['single_gain']) for o in prim for m in ('steer', 'temp', 'minp')):.3f}")
    (P / "tables" / "a8_macros.tex").write_text("% generated by scripts/make_a8_outputs.py\n" + "\n".join(M) + "\n")

    for ctx, lab, cap in (("base", "tab:a8", "completion format (primary)"), ("chat", "tab:a8-chat", "plain chat format (reported)")):
        L = [r"% generated by scripts/make_a8_outputs.py", r"\begin{table*}[t]", r"\centering\small",
             r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}l l r r l r r l r r r r c@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{steering} & \multicolumn{3}{c}{temperature} & \multicolumn{3}{c}{min-p and temperature} & \multicolumn{2}{c}{steering minus} & \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
             r"Family & $\alpha$ & gain & $\Delta\vmass$ & $T$ & gain & $\Delta\vmass$ & $m$/$T$ & gain & $\Delta\vmass$ & temp. & min-p & A8 \\",
             r"\midrule"]
        for f in FAMS:
            E = S["families"][f][ctx]
            o = E["operating_points"]
            tv, tm = E["tests"].get("steer_vs_temp"), E["tests"].get("steer_vs_minp")
            a8 = E.get("a8")
            cells = [NAME[f]]
            for meth in ("steer", "temp", "minp"):
                cells += [short(o[meth]["cell"]), num(o[meth]["gain"]), num(100 * o[meth]["dvm"], 1)]
            cells += [f"{num(tv['ci_task']['est'])} ({pf(tv.get('p_holm', tv['t_task']))})",
                      f"{num(tm['ci_task']['est'])} ({pf(tm.get('p_holm', tm['t_task']))})",
                      "--" if a8 is None else ("yes" if a8 else "no")]
            L.append(" & ".join(cells) + r" \\")
            if f == "qwen25_7b":
                L.append(r"\addlinespace")
        L += [r"\bottomrule", r"\end{tabular}",
              (rf"\caption{{A8, {cap}, 28 confirmation tasks (560 prompts). $\alpha$, $T$, $m$/$T$: each method's operating point, chosen on the eight held-out tasks as the largest mean $\log\Neff$ with a valid-mass change of at least $-2$ points there. Gain: mean change of $\log\Neff$ over the valid first tokens from the post-trained model (nats); $\Delta\vmass$: change of valid first-token mass (points) on the confirmation tasks. Steering minus: mean over tasks of the paired difference of $\log\Neff$ between the steering point and the other method's point, with the one-sided task-level $p$ (Holm over the three primary families in the completion format, where this is the registered test against temperature). A8: the registered criterion (steering beats temperature and keeps $\Delta\vmass$ $\ge -2$ on the confirmation tasks). Prompts where min-p keeps no valid first token count as $\log\Neff=0$ (amendment A8.1).}}" if ctx == "base" else
               r"\caption{A8, plain chat format, with each family's chat steering vector; reported, not judged. The 28 confirmation tasks (560 prompts); columns as in Table~\ref{tab:a8}, with the criterion of the last column shown for comparison only.}"),
              rf"\label{{{lab}}}", r"\end{table*}"]
        (P / "tables" / f"a8_{ctx}.tex").write_text("\n".join(L) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
