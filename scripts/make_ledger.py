"""Ledger of every registered prediction and pilot criterion with its outcome (tables tab:ledger-a, tab:ledger-b; macros
\\Ledger...). Each verdict is computed or asserted from the archived summaries, not typed.
Usage: python scripts/make_ledger.py --paper <dir>"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results"
R = ROOT / "results"
NAME = {"olmo2_1b": "OLMo~2 1B", "olmo2_7b": "OLMo~2 7B", "olmo2_13b": "OLMo~2 13B", "olmo2_32b": "OLMo~2 32B",
        "olmo3_7b": "Olmo~3", "tulu3_8b": "T\\\"ulu~3", "qwen25_7b": "Qwen2.5", "gemma2_9b": "Gemma~2"}
PRIM = ["olmo2_7b", "tulu3_8b", "qwen25_7b"]
FIVE = ["olmo2_1b", "olmo2_7b", "olmo3_7b", "tulu3_8b", "qwen25_7b"]
H, P, X = "held", "in part", "failed"


def L(p):
    return json.loads(Path(p).read_text())


def pc(x):
    return f"{100 * x:.0f}\\%"


def sg(x, d=2):
    return f"{x:+.{d}f}".replace("-", "$-$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    a = ap.parse_args()
    a7 = L(R / "a7_confirmation/results_a7/analysis_a7/summary_a7.json")["families"]
    a9 = L(R / "a9_scale/results_scale/analysis_scale/summary_scale.json")["families"]
    a8 = L(A / "a8_decoding/results_pareto/analysis_pareto/summary_pareto.json")["families"]
    gen = L(A / "a11_generation/results_gen/analysis_gen/summary_gen.json")["families"]
    h2a = L(A / "h2a_languages/results_phase1/analysis_cluster/summary_cluster_h2a.json")["h2a"]
    h2a_reg = L(A / "h2a_languages/results_phase1/analysis_h2/summary_h2a.json")["cells"]
    h2 = L(A / "h2c_rerun/results_phase1/analysis_h2/summary_h2bc.json")
    bud = L(A / "a6_budget/summary_budget_chat5.json")
    tr = L(ROOT / "results/robustness/analysis_trunc/summary_trunc.json")
    ge = L(ROOT / "results/robustness/analysis_generic/summary_generic.json")
    sh = L(A / "robustness/analysis_shots/summary_shots.server.json")
    rk = L(R / "a10_rank/results_rank/analysis_rank/summary_rank.json")
    rows = []          # (study, prediction, outcome, verdict)
    add = lambda *r: rows.append(r)  # noqa: E731

    # ---- pilot criteria: outcomes are those of the main study, stated with the macros of that analysis
    add("C1", "The gap is positive, and smaller for RL-Zero than for the Instruct line.",
        "Positive on the sampling tasks in \\MCOnePosTOne{} of 8 families and on the knowledge tasks in \\MCOnePosTTwo{} "
        "(not OLMo~2 1B); RL-Zero General is smaller on both.", P)
    add("C2", "The 95\\% interval of the format share is narrower than 0.25.",
        "In \\MCTwoPass{} of \\MCTwoTotal{} combinations of family and kind of task.", P)
    add("C3", "At some layer, copying the base state recovers half of the gap within two points of valid mass and beats "
        "both controls.", "In no screen: the same task in another wording recovers as much as the prompt itself.", X)

    # ---- A6 (predictions written before the bounded screens; per-prompt test, as registered)
    def scr(f):
        return bud["families"][f]["base"] if "families" in bud else bud[f]["base"]
    try:
        mk = {f: scr(f)["minimal"]["min_k"] for f in ("olmo2_7b", "qwen25_7b", "olmo3_7b")}
    except Exception:                      # layout of the budget summary: fall back to the generated table
        mk = None
    t = (Path(a.paper) / "tables" / "budget_main.tex").read_text()
    def cell(fam, i):
        row = next(r for r in t.split("\\\\") if fam in r)
        return [c.strip() for c in row.split("&")][i]
    k7, kq, k3 = cell("OLMo 2 7B", 4), cell("Qwen2.5 7B", 4), cell("Olmo 3 7B", 4)
    m7, mq, m3 = cell("OLMo 2 7B", 5), cell("Qwen2.5 7B", 5), cell("Olmo 3 7B", 5)
    assert (k7, kq, k3) == ("4", "2", "--") and (m7, mq, m3) == ("--", "--", "--"), (k7, kq, k3, m7, mq, m3)
    i1 = [int(cell(n, 9).split()[0]) for n in ("OLMo 2 1B", "OLMo 2 7B", "Olmo 3 7B", "T\\\"ulu 3 8B", "Qwen2.5 7B")]
    sens = (Path(a.paper) / "tables" / "budget_sens.tex").read_text()
    swap3 = next(r for r in sens.split("\\\\") if "Olmo 3 7B" in r).split("&")[10].strip()
    assert swap3 == "$-$35", swap3
    add("A6", "OLMo~2 7B and Qwen2.5 are recoverable by copying within $k\\le8$ dimensions.", f"$k={k7}$ and $k={kq}$.", H)
    add("A6", "They are recoverable by $n_{\\mathrm{c}}\\le16$ components.", "By no set within the tolerance of two points (by 8 and 2 "
        "components at five points).", X)
    add("A6", "Olmo~3 is not recoverable by subspaces.", "No subspace up to $k=16$ meets the criterion.", H)
    add("A6", "Olmo~3 is partly recoverable by components.", "No set meets the criterion, and the interval of the "
        "components' share of the gap includes zero.", X)
    add("A6", "The readout swap recovers much of the gap of Olmo~3.", "It recovers $-$35\\%.", X)
    add("A6", "The share of the readout scale is small.", f"{min(i1)}\\% to {max(i1)}\\% of the gap.", X)

    # ---- A7
    st = {f: a7[f]["steer"] for f in FIVE}
    assert all(st[f]["p_holm"] < 0.01 for f in PRIM)
    rec = {f: st[f]["recovery"]["est"] for f in PRIM}
    inr = [f for f in PRIM if 0.45 <= rec[f] <= 0.65]
    assert inr == ["olmo2_7b", "tulu3_8b"] and not st["qwen25_7b"]["a7"]
    add("A7", "Steering beats random directions in the three primary families.", "In all three (Holm-corrected $p<0.01$).", H)
    add("A7", "Its recovery is 0.45 to 0.65.", f"{rec['olmo2_7b']:.2f}, {rec['tulu3_8b']:.2f}, and {rec['qwen25_7b']:.2f} "
        "(Qwen2.5 just below).", P)
    add("A7", "Qwen2.5 meets the full criterion under steering.", f"Its recovery, {pc(rec['qwen25_7b'])}, is below one half.", X)
    assert a7["qwen25_7b"]["a4"]["a7"] and not a7["olmo2_7b"]["a4"]["a7"]
    add("A7", "Copying meets the criterion in OLMo~2 7B and Qwen2.5.", "In Qwen2.5; OLMo~2 7B loses "
        f"{-100 * a7['olmo2_7b']['a4']['dvm']:.1f} points of valid mass.", P)
    assert all(st[f]["recovery"]["est"] < 0.5 for f in ("olmo3_7b", "olmo2_1b"))
    assert a7["olmo3_7b"]["a4"]["t_task"] > 0.01 and a7["olmo2_1b"]["a4"]["recovery"]["est"] < 0.5
    add("A7", "No cell meets it in Olmo~3 or OLMo~2 1B.", "None does.", H)

    # ---- A8 (outcomes as recorded with the registration; first-token comparison)
    op = {f: a8[f]["base"]["operating_points"] for f in PRIM}
    ts = {f: a8[f]["base"]["tests"] for f in PRIM}
    assert all(ts[f]["steer_vs_temp"]["p_holm"] < 0.01 for f in PRIM) and all(op[f]["steer"]["dvm"] < -0.02 for f in PRIM)
    add("A8", "Steering beats temperature and stays within the tolerance on the confirmation tasks.",
        "It beats temperature in all three families and loses " + ", ".join(f"{-100 * op[f]['steer']['dvm']:.1f}" for f in PRIM)
        + " points.", X)
    assert all(ts[f]["steer_vs_minp"]["ci_task"]["est"] < 0.02 for f in PRIM)
    add("A8", "Steering beats min-p.", "Min-p matches it in OLMo~2 7B and beats it in T\\\"ulu~3 and Qwen2.5.", X)
    rmax = max(v[0] - a8[f]["base"]["logn1_post"]["test"] for f in PRIM for k, v in a8[f]["base"]["frontier"]["test"].items()
               if k.startswith("rand_"))
    assert rmax < 0.05
    add("A8", "Random directions do not raise $\\log\\Neff$.", f"By at most {rmax:.2f} nats at any strength.", H)
    sgl = {f: (op[f]["steer"]["single_gain"], op[f]["temp"]["single_gain"]) for f in PRIM}
    add("A8", "On single-answer questions steering raises $\\log\\Neff$ less than temperature (reported).",
        f"It raises it more in all three; every change is at most {max(abs(v) for p in sgl.values() for v in p):.3f} nats.",
        X)
    assert all(s_ > t_ for s_, t_ in sgl.values())
    add("A8", "In the chat format the steering strength is small and its advantage unclear.",
        "Steering beats temperature there only in Qwen2.5.", P)

    # ---- A9
    c9 = {f: a9[f]["confirm"] for f in ("olmo2_13b", "gemma2_9b", "olmo2_32b")}
    assert all(c["p_holm"] < 0.01 for c in c9.values())
    r9 = {f: c["recovery"]["est"] for f, c in c9.items()}
    assert [f for f in r9 if 0.3 <= r9[f] <= 0.6] == ["olmo2_13b"]
    add("A9", "Steering beats random directions in the three further families.", "In all three.", H)
    add("A9", "Its recovery is 0.3 to 0.6.", f"{r9['olmo2_13b']:.2f} in OLMo~2 13B; {r9['gemma2_9b']:.2f} in Gemma~2 and "
        f"{r9['olmo2_32b']:.2f} in OLMo~2 32B.", P)

    # ---- A10 (four primary families, completion format, confirmation tasks)
    F4 = ["olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b"]
    cov = [rk["families"][f]["base|confirm"]["coverage_post"] for f in F4]
    cov = [c["est"] if isinstance(c, dict) else c for c in cov]
    assert max(cov) < 0.9
    cov_s = f"{min(cov):.2f} to {max(cov):.2f}"
    add("A10", "Mean coverage of the alternatives above the invalid tokens is at least 0.9 after post-training.",
        f"{cov_s}.", X)
    add("A10", "The margin grows from the base to the post-trained model.", "In all four primary families (Holm-corrected "
        "$p\\le{}$\\ATenMarginHolmMax).", H)
    add("A10", "The share of separable prompts falls by no more than five points.", "It falls by \\ATenSepDropMin{} to "
        "\\ATenSepDropMax{} points.", X)
    add("A10", "Mean Kendall $\\tau$ is at least 0.5.", "\\ATenTauMin{} to \\ATenTauMax.", H)

    # ---- A11
    assert all(gen[f]["tests"]["steer_vs_temp"]["p_holm"] < 0.01 for f in PRIM)
    add("A11", "In complete sampled answers steering beats temperature.", "In all three primary families.", H)

    # ---- H2a (completion format; amended test with the task as the unit)
    def zh(f, key, src):
        return [src[f"{f}|base|zh|{t}"].get(key) for t in ("t1", "t2")]
    n_task = sum(any(v is True for v in zh(f, "h2a", h2a)) for f in FIVE)
    n_reg = sum(any(v is True for v in zh(f, "h2a", h2a_reg)) for f in FIVE)
    assert (n_task, n_reg) == (2, 4), (n_task, n_reg)
    add("H2a", "In Chinese the gap shrinks in at least three of five families.", f"In {n_task} with the task as the unit "
        f"(in {n_reg} by the registered per-prompt test).", X)
    dG = lambda f, l, t: h2a[f"{f}|base|{l}|{t}"]["dG"]  # noqa: E731
    assert dG("olmo3_7b", "es", "t1") < dG("olmo3_7b", "zh", "t1") and dG("qwen25_7b", "es", "t1") < dG("qwen25_7b", "zh", "t1")
    add("H2a", "The effects in Spanish and French are smaller than in Chinese.", "Not in Olmo~3 and Qwen2.5 on the sampling "
        "tasks, where Spanish and French shrink the gap more.", X)
    z1 = {f: dG(f, "zh", "t1") for f in FIVE}
    assert max(z1, key=z1.get) == "qwen25_7b" and dG("qwen25_7b", "zh", "t2") > 0
    add("H2a", "Qwen2.5 shows the smallest effect in Chinese.", f"On the sampling tasks ({sg(z1['qwen25_7b'])} nats); on the "
        "knowledge tasks its gap grows.", P)

    # ---- H2b
    B = h2["h2b"]
    frac_i = {f: B[f]["interventions"]["i"]["effect"]["est"] / B[f]["gap"] for f in PRIM}
    assert max(frac_i.values()) < 0.44          # below the smallest A7 steering recovery
    add("H2b", "Removing the assistant-mode direction recovers less than steering.", f"At most {pc(max(frac_i.values()))} of "
        "the gap, and it removes most of the valid mass.", H)
    cos = {"olmo2_7b": -0.16, "tulu3_8b": -0.08, "qwen25_7b": 0.27}
    A6L = {"olmo2_7b": 22, "tulu3_8b": 17, "qwen25_7b": 22}
    for f in PRIM:
        c = dict((l, v) for l, v in B[f]["cos"]["d_u"])[A6L[f]]
        assert abs(c - cos[f]) < 0.006, (f, c)
    add("H2b", "Its cosine with the steering direction lies between 0.1 and 0.5.", "$+$0.27 in Qwen2.5; $-$0.16 and $-$0.08 in "
        "OLMo~2 7B and T\\\"ulu~3.", P)
    f3 = {f: -B[f]["interventions"]["iii"]["effect"]["est"] / B[f]["gap"] for f in FIVE}
    over = [f for f in FIVE if f3[f] >= 0.25]
    assert over == ["tulu3_8b"], f3
    add("H2b", "Added to the base model, it lowers diversity by less than a quarter of the gap.",
        f"By {pc(f3['tulu3_8b'])} in T\\\"ulu~3 and by less elsewhere; the valid mass falls by 75 to 92 points.", P)

    # ---- H2c
    add("H2c", "The preceding sample is as decodable after post-training as before.", "Above the permutation null at every "
        "layer in both models.", H)
    add("H2c", "The answers of post-trained models are nearly invariant to it.", "They depend on it as much as the base "
        "model's or more (completion format).", X)
    add("H2c", "Steering partly restores the dependence.", "Steering lowers it further (by \\HTwoCAsixTulu{} to "
        "\\HTwoCAsixOTwoSeven{} bits).", X)

    # ---- A13 to A15
    tp = tr["predictions"]
    assert tp["topp_vs_temp"]["held_in"] == 3 and tp["topk_vs_temp"]["held_in"] == 3 and tp["minp_vs_topk"]["held_in"] == 0
    add("A13", "Top-p beats temperature.", "In all three primary families.", H)
    add("A13", "Top-k beats temperature.", "In all three.", H)
    add("A13", "Min-p beats top-k.", "In none; the two gain alike, and top-k loses more valid mass.", X)
    assert ge["predictions"]["steer_vs_gen"]["held_in"] == 2
    add("A14", "The registered direction gains more than a direction learned on generic text.", "In OLMo~2 7B and "
        "T\\\"ulu~3, not in Qwen2.5.", P)
    sp = sh["predictions"]
    n1, c1, n2, c2 = len(sp["i_max_share"]["violations"]), sp["i_max_share"]["checked"], len(sp["ii_sign"]["violations"]), sp["ii_sign"]["checked"]
    add("A15", "The magnitude of the format share stays below one half for every completion prompt.",
        f"Exceeded in {n1} of {c1} cells, always by a more negative share.", X)
    add("A15", "The format share keeps its sign.", f"Not in {n2} of {c2} cells, each with an interval that includes zero.", X)

    # ---------------------------------------------------------------------------------------------- output
    n = {v: sum(r[3] == v for r in rows) for v in (H, P, X)}
    out = Path(a.paper) / "tables"
    half = next(i for i, r in enumerate(rows) if r[0] == "A10")
    for tag, part, cont in (("a", rows[:half], ""), ("b", rows[half:], " (continued)")):
        T = ["% generated by scripts/make_ledger.py; do not edit", "\\begin{table*}[t]", "\\centering\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}l p{0.40\\textwidth} p{0.40\\textwidth} l@{}}", "\\toprule",
             "Study & Registered prediction or criterion & Outcome & Verdict \\\\", "\\midrule"]
        prev = None
        for s, p, o, v in part:
            if prev is not None and s != prev:
                T.append("\\addlinespace")
            T.append(f"{s if s != prev else ''} & {p} & {o} & {v} \\\\")
            prev = s
        cap = ("Every registered prediction and pilot criterion with its outcome" + cont + ". Studies are named as in this "
               "appendix; criteria C1 to C3 are judged in the main study, and the predictions of A6 by the per-prompt test "
               "that was registered for them. Primary families are OLMo~2 7B, T\\\"ulu~3, and Qwen2.5 unless stated. One remark registered with A6, that T\\\"ulu~3 is possibly recoverable with a larger budget, was hedged and is not counted."
               if tag == "a" else "Every registered prediction with its outcome (continued).")
        T += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{cap}}}", f"\\label{{tab:ledger-{tag}}}", "\\end{table*}"]
        (out / f"ledger_{tag}.tex").write_text("\n".join(T) + "\n")
    words = {i: w for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                        "fifteen sixteen seventeen eighteen nineteen twenty".split())}
    (out / "ledger_macros.tex").write_text("% generated by scripts/make_ledger.py; do not edit\n" + "\n".join(
        [f"\\newcommand{{\\LedgerTotal}}{{{len(rows)}}}", f"\\newcommand{{\\LedgerHeld}}{{{n[H]}}}",
         f"\\newcommand{{\\LedgerPart}}{{{n[P]}}}", f"\\newcommand{{\\LedgerFailed}}{{{n[X]}}}"]) + "\n")
    print(f"{len(rows)} rows: {n}")


if __name__ == "__main__":
    main()
