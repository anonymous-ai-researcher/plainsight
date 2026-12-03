"""Phase 0 analysis: 2x2 decomposition, stage gaps, H1a fits, temperature oracle, logit lens, patching screen,
pre-registered pass criteria. All intervals are 95% hierarchical bootstrap intervals (tasks, then templates).

Usage: python scripts/analyze.py
Writes results/analysis/summary.json, CSV tables, and figures (PDF).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import all_model_keys, dose_key, load_config, read_jsonl_gz, results_dir
from p0.metrics import affine_fit, shapley_2x2


# ------------------------------------------------------------------------------------------------ statistics
def hboot(rows, value_fns, stat_fn, n_boot, rng):
    """Hierarchical bootstrap. rows: list of dicts with 'task'. value_fns: name -> fn(row) -> float.
    stat_fn: dict name -> mean value -> statistic. Resamples tasks, then rows within each task."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    tasks = sorted(by_task)
    arrs = {t: {k: np.array([f(r) for r in by_task[t]], dtype=np.float64) for k, f in value_fns.items()} for t in tasks}
    point = stat_fn({k: np.mean(np.concatenate([arrs[t][k] for t in tasks])) for k in value_fns})
    boots = np.empty(n_boot)
    nt = len(tasks)
    for b in range(n_boot):
        pick = rng.integers(0, nt, nt)
        sums = {k: 0.0 for k in value_fns}
        cnt = 0
        for ti in pick:
            a = arrs[tasks[ti]]
            n = len(next(iter(a.values())))
            j = rng.integers(0, n, n)
            for k in value_fns:
                sums[k] += a[k][j].sum()
            cnt += n
        boots[b] = stat_fn({k: sums[k] / cnt for k in value_fns})
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"est": float(point), "lo": float(lo), "hi": float(hi), "n_tasks": nt, "n_rows": len(rows)}


def temperature_curve(S, fam, k, uids, tier, keep, n_boot, rng):
    """Mean first-token log N1 and valid mass of a post model (chat context) as a function of the readout temperature,
    with the base model's native first-token log N1 as the reference level. 95% hierarchical bootstrap bands."""
    rows = [S[(fam, k, "chat")][u] for u in uids if S[(fam, k, "chat")][u]["tier"] == tier and u in keep]
    Ts = [c[0] for c in rows[0]["temp_curve"]]
    out = dict(T=Ts, log_n1=[], log_n1_lo=[], log_n1_hi=[], valid_mass=[], valid_mass_lo=[], valid_mass_hi=[])
    for j in range(len(Ts)):
        a = hboot([dict(task=r["task"], x=math.log(r["temp_curve"][j][2])) for r in rows],
                  {"x": lambda r: r["x"]}, lambda m: m["x"], n_boot, rng)
        b = hboot([dict(task=r["task"], x=r["temp_curve"][j][1]) for r in rows],
                  {"x": lambda r: r["x"]}, lambda m: m["x"], n_boot, rng)
        out["log_n1"].append(a["est"]); out["log_n1_lo"].append(a["lo"]); out["log_n1_hi"].append(a["hi"])
        out["valid_mass"].append(b["est"]); out["valid_mass_lo"].append(b["lo"]); out["valid_mass_hi"].append(b["hi"])
    base_rows = [S[(fam, "base", "base")][u] for u in uids if S[(fam, "base", "base")][u]["tier"] == tier and u in keep]
    out["base_log_n1"] = float(np.mean([math.log(r["ft_n1"]) for r in base_rows]))
    out["base_valid_mass"] = float(np.mean([r["ft_vm"] for r in base_rows]))
    return out


def h1a_points(S, fam, k, uids, rng, max_points=4000):
    """Within-instance centered entity log-probabilities, base (base context) vs post (chat context), for the scatter
    figure of the token-level affine account (H1a). Centering removes the per-prompt offset that the affine fit absorbs."""
    pts = []
    for u in sorted(uids):
        rb, rp = S[(fam, "base", "base")][u], S[(fam, k, "chat")][u]
        if rb["n_entities"] < 3:
            continue
        x = np.asarray(rb["entity_logp"], float); y = np.asarray(rp["entity_logp"], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3:
            continue
        x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
        pts += [dict(family=fam, post=k, tier=rb["tier"], x=float(a), y=float(b)) for a, b in zip(x, y)]
    out = []
    for tier in (1, 2):
        tp = [p for p in pts if p["tier"] == tier]
        if len(tp) > max_points:
            idx = rng.choice(len(tp), max_points, replace=False)
            tp = [tp[i] for i in sorted(idx)]
        out += tp
    return out


def _finite(o):
    """Replace NaN/inf with None so summary.json is strict JSON (undefined ratios, e.g. a zero gap, become null)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, np.generic):
        return _finite(o.item())
    return o


def signflip_p(d, n_perm, rng):
    """One-sided paired sign-flip permutation test of mean(d) > 0."""
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    obs = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    return float((1 + np.sum(null >= obs)) / (n_perm + 1))


def holm(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


# ------------------------------------------------------------------------------------------------ loading
def load_scores(rdir: Path):
    S = {}
    for f in sorted((rdir / "scores").glob("*.jsonl.gz")):
        fam, key, ctx = f.name[: -len(".jsonl.gz")].split("__")
        S[(fam, key, ctx)] = {r["uid"]: r for r in read_jsonl_gz(f)}
    return S


def logN(r):
    return math.log(r["N1"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n_boot", type=int, default=None)
    ap.add_argument("--aligned", default="chat",
                    help="context used as the aligned context of the 2x2 (chat = pre-registered; chat_cue = "
                         "amendment A1). Output: results/analysis (chat) or results/analysis_<aligned>")
    args = ap.parse_args()
    cfg = load_config(args.config)
    A = cfg["analysis"]
    PR = cfg["preregistered"]
    n_boot = args.n_boot or A["n_boot"]
    rng = np.random.default_rng(cfg["seed"])
    rdir = results_dir(cfg)
    out = rdir / ("analysis" if args.aligned == "chat" else f"analysis_{args.aligned}")
    out.mkdir(exist_ok=True)
    S = load_scores(rdir)
    if args.aligned != "chat":
        # The rest of the analysis reads the aligned context under the key "chat": alias it.
        S = {k: v for k, v in S.items() if k[2] != "chat"}
        S = {(f, m, "chat" if c == args.aligned else c): v for (f, m, c), v in S.items()}
    summary = {"model_means": [], "decomposition": [], "stage_gaps": [], "h1a": [], "temperature": [],
               "lens": [], "patching": [], "pass": {}}

    for fam in cfg["families"]:
        keys = [k for k in all_model_keys(cfg, fam) if (fam, k, "chat") in S and (fam, k, "base") in S]
        if "base" not in keys:
            continue
        posts = [k for k in keys if k != "base"]
        real_posts = [k for k in posts if not k.startswith("dose_")]
        uids = set.intersection(*[set(S[(fam, k, c)]) for k in keys for c in ("base", "chat")])
        tier0 = {u for u in uids if S[(fam, "base", "base")][u]["tier"] == 0}
        uids = uids - tier0          # tier 0 (single-answer control) is summarized separately below
        heldout = {u for u in uids if S[(fam, "base", "base")][u].get("split", "phase0") == "heldout"}
        # Sorted, so that the bootstrap resamples the same rows in every run: iterating over a set of strings follows
        # Python's per-process hash seed, which made phase-0 intervals differ between runs at the third decimal.
        uids = sorted(uids)

        # ---- per-model means of log N1 and valid mass, per context and tier
        for k in keys:
            for c in ("base", "chat"):
                for tier in (1, 2):
                    rows = [S[(fam, k, c)][u] for u in uids if S[(fam, k, c)][u]["tier"] == tier]
                    if not rows:
                        continue
                    m1 = hboot(rows, {"x": logN}, lambda m: m["x"], n_boot, rng)
                    vm = hboot(rows, {"x": lambda r: r["valid_mass"]}, lambda m: m["x"], n_boot, rng)
                    summary["model_means"].append(dict(family=fam, model=k, context=c, tier=tier, logN1=m1, valid_mass=vm))

        # ---- 2x2 decomposition for every post-trained checkpoint against the base
        decomp_rows = {}
        for k in posts:
            rows = []
            for u in uids:
                bb, ba = S[(fam, "base", "base")][u], S[(fam, "base", "chat")][u]
                ab, aa = S[(fam, k, "base")][u], S[(fam, k, "chat")][u]
                d = shapley_2x2(logN(bb), logN(ba), logN(ab), logN(aa))
                d.update(task=bb["task"], tier=bb["tier"], uid=u)
                rows.append(d)
            decomp_rows[k] = rows
            for split, keep in (("all", None), ("heldout", heldout)):
                for tier in (1, 2):
                    tr = [r for r in rows if r["tier"] == tier and (keep is None or r["uid"] in keep)]
                    if not tr:
                        continue
                    vf = {"G": lambda r: r["G"], "C": lambda r: r["context"], "W": lambda r: r["weights"],
                          "I": lambda r: r["interaction"]}
                    G = hboot(tr, vf, lambda m: m["G"], n_boot, rng)
                    res = dict(family=fam, post=k, tier=tier, split=split, G=G,
                               context_share=hboot(tr, vf, lambda m: m["C"] / m["G"], n_boot, rng),
                               weight_share=hboot(tr, vf, lambda m: m["W"] / m["G"], n_boot, rng),
                               interaction_frac=hboot(tr, vf, lambda m: m["I"] / m["G"], n_boot, rng),
                               # A5 (registered 2026-11-25): a share is defined only if the CI of G excludes 0
                               share_defined=bool(G["lo"] > 0 or G["hi"] < 0))
                    summary["decomposition"].append(res)

        # ---- behavioral stage gaps: each model in its native context (base: base format; post: chat)
        native = {k: ("base" if k == "base" else "chat") for k in keys}
        lines = cfg["families"][fam].get("lines")
        if lines:      # explicit post-training lines, each starting from the base model
            pairs = [(a, b) for line in lines.values() for a, b in zip(["base"] + line[:-1], line)
                     if a in keys and b in keys]
        else:          # phase-0 behavior: consecutive checkpoints in config order
            order = ["base"] + real_posts
            pairs = list(zip(order[:-1], order[1:]))
        for a, b in pairs:
            for tier in (1, 2):
                rows = [dict(task=S[(fam, a, native[a])][u]["task"],
                             d=logN(S[(fam, a, native[a])][u]) - logN(S[(fam, b, native[b])][u]))
                        for u in uids if S[(fam, a, "base")][u]["tier"] == tier]
                if rows:
                    summary["stage_gaps"].append(dict(family=fam, frm=a, to=b, tier=tier,
                                                      gap=hboot(rows, {"x": lambda r: r["d"]}, lambda m: m["x"], n_boot, rng)))

        # ---- H1a: post (chat) entity log-probs as an affine function of base log-probs
        for k in posts:
            for ref_ctx in ("base", "chat"):
                fits = defaultdict(list)
                for u in uids:
                    rb = S[(fam, "base", ref_ctx)][u]
                    rp = S[(fam, k, "chat")][u]
                    if rb["n_entities"] < 3:
                        continue
                    f = affine_fit(rb["entity_logp"], rp["entity_logp"])
                    fits[rb["tier"]].append(dict(task=rb["task"], **f))
                if ref_ctx == "base" and k == cfg["families"][fam].get("main_post"):
                    summary.setdefault("h1a_points", []).extend(h1a_points(S, fam, k, uids, rng))
                for tier, rows in fits.items():
                    rows = [r for r in rows if np.isfinite(r["gamma"]) and np.isfinite(r["spearman"])]
                    if not rows:
                        continue
                    summary["h1a"].append(dict(
                        family=fam, post=k, base_context=ref_ctx, tier=tier,
                        gamma=hboot(rows, {"x": lambda r: r["gamma"]}, lambda m: m["x"], n_boot, rng),
                        r2=hboot([r for r in rows if np.isfinite(r["r2"])], {"x": lambda r: r["r2"]}, lambda m: m["x"], n_boot, rng),
                        spearman=hboot(rows, {"x": lambda r: r["spearman"]}, lambda m: m["x"], n_boot, rng)))

        # ---- temperature oracle at the first-token level (upper bound for a pure global-temperature account)
        tol = PR["valid_mass_tolerance"]
        for k in posts:
            rows = []
            for u in uids:
                rp, rb = S[(fam, k, "chat")][u], S[(fam, "base", "base")][u]
                curve = rp["temp_curve"]
                vm1 = [c for c in curve if abs(c[0] - 1.0) < 1e-9][0][1]
                ok = [c for c in curve if c[1] >= vm1 - tol]
                best = max(ok, key=lambda c: c[2]) if ok else [1.0, vm1, rp["ft_n1"]]
                gap = math.log(rb["ft_n1"]) - math.log(rp["ft_n1"])
                rows.append(dict(task=rp["task"], tier=rp["tier"], gap=gap, uid=u,
                                 rec=math.log(best[2]) - math.log(rp["ft_n1"]), T=best[0]))
            for tier in (1, 2):
                tr = [r for r in rows if r["tier"] == tier and r["gap"] > PR["min_gap_for_recovery"]]
                if tr:
                    keep = {r["uid"] for r in tr}
                    curve = temperature_curve(S, fam, k, uids, tier, keep, max(200, n_boot // 10), rng)
                    summary["temperature"].append(dict(
                        family=fam, post=k, tier=tier,
                        recovery_fraction=hboot(tr, {"r": lambda r: r["rec"], "g": lambda r: r["gap"]},
                                                lambda m: m["r"] / m["g"], n_boot, rng),
                        median_best_T=float(np.median([r["T"] for r in tr])), curve=curve))

        # ---- logit lens profiles (mean over instances; descriptive)
        for k in keys:
            for c in ("base", "chat"):
                rows = [S[(fam, k, c)][u] for u in uids]
                if rows and "lens_n1" in rows[0]:
                    for tier in (1, 2):
                        tr = [r for r in rows if r["tier"] == tier]
                        if tr:
                            summary["lens"].append(dict(
                                family=fam, model=k, context=c, tier=tier,
                                log_n1=np.mean([np.log(r["lens_n1"]) for r in tr], axis=0).tolist(),
                                valid_mass=np.mean([r["lens_vm"] for r in tr], axis=0).tolist(),
                                kl=np.mean([r["lens_kl"] for r in tr], axis=0).tolist(),
                                rms=np.mean([r["resid_rms"] for r in tr], axis=0).tolist()))

        # ---- tier 0: single-answer negative control (design doc Section 4). Collapse onto the correct answer is
        # expected here; reported: mass on the correct answer within the candidate set, valid mass, and the gap.
        if tier0:
            all0 = set.intersection(*[set(S[(fam, k, c)]) for k in ["base"] + real_posts for c in ("base", "chat")])
            t0 = sorted(tier0 & all0)
            for k in ["base"] + real_posts:
                for c in ("base", "chat"):
                    rows = []
                    for u in t0:
                        r = S[(fam, k, c)][u]
                        lp = np.asarray(r["entity_logp"], float)
                        rows.append(dict(task=r["task"], pc=float(np.exp(lp[r["correct"]] - np.logaddexp.reduce(lp))),
                                         vm=r["valid_mass"], ln=logN(r)))
                    summary.setdefault("single_answer", []).append(dict(
                        family=fam, model=k, context=c,
                        p_correct=hboot(rows, {"x": lambda r: r["pc"]}, lambda m: m["x"], n_boot, rng),
                        valid_mass=hboot(rows, {"x": lambda r: r["vm"]}, lambda m: m["x"], n_boot, rng),
                        logN1=hboot(rows, {"x": lambda r: r["ln"]}, lambda m: m["x"], n_boot, rng)))

        # ---- dose response (design doc 3.5): gap and shares along theta_base + alpha * (theta_post - theta_base)
        dcfg = (cfg.get("dose") or {}).get(fam)
        if dcfg:
            curve = []
            for a in sorted(set([0.0, 1.0] + [float(x) for x in dcfg["alphas"]])):
                key = "base" if a == 0 else dcfg["post"] if a == 1 else dose_key(dcfg["post"], a)
                if key not in keys:
                    continue
                for tier in (1, 2):
                    rows = []
                    for u in uids:
                        bb, ba = S[(fam, "base", "base")][u], S[(fam, "base", "chat")][u]
                        ab, aa = S[(fam, key, "base")][u], S[(fam, key, "chat")][u]
                        if bb["tier"] != tier:
                            continue
                        d = shapley_2x2(logN(bb), logN(ba), logN(ab), logN(aa))
                        d.update(task=bb["task"], vm=aa["valid_mass"])
                        rows.append(d)
                    if not rows:
                        continue
                    vf = {"G": lambda r: r["G"], "C": lambda r: r["context"], "W": lambda r: r["weights"],
                          "V": lambda r: r["vm"]}
                    G = hboot(rows, vf, lambda m: m["G"], n_boot, rng)
                    curve.append(dict(alpha=a, model=key, tier=tier, G=G,
                                      context=hboot(rows, vf, lambda m: m["C"], n_boot, rng),
                                      weights=hboot(rows, vf, lambda m: m["W"], n_boot, rng),
                                      valid_mass=hboot(rows, vf, lambda m: m["V"], n_boot, rng)))
            summary.setdefault("dose", []).append(dict(family=fam, post=dcfg["post"], curve=curve))

    # ---- patching screen and criterion 3
    pdir = rdir / "patching"
    c3, c3_a4 = {}, {}
    for f in sorted(pdir.glob("*.jsonl.gz")) if pdir.exists() else []:
        if f.name.endswith("_test.jsonl.gz"):      # quick-test outputs of run_patching --instances_per_task
            continue
        fam, post, ctx = f.name[: -len(".jsonl.gz")].split("__")
        rows = list(read_jsonl_gz(f))
        rows = [r for r in rows if math.log(r["base"][1]) - math.log(r["post_clean"][1]) > PR["min_gap_for_recovery"]]
        if not rows:
            continue
        n_layers = len(rows[0]["layers"]["last"])
        per_layer, pv, pv_a4 = [], [], []
        for l in range(n_layers):
            gap = np.array([math.log(r["base"][1]) - math.log(r["post_clean"][1]) for r in rows])
            rec = {}
            for v in rows[0]["layers"]:
                d = np.array([math.log(r["layers"][v][l][1]) - math.log(r["post_clean"][1]) for r in rows])
                dvm = np.array([r["layers"][v][l][0] - r["post_clean"][0] for r in rows])
                rec[v] = dict(recovery=float(d.mean() / gap.mean()), d_valid_mass=float(dvm.mean()))
            d_sh = [math.log(r["layers"]["last"][l][1]) - math.log(r["layers"]["shuffle"][l][1]) for r in rows]
            d_rd = [math.log(r["layers"]["last"][l][1]) - math.log(r["layers"]["random"][l][1]) for r in rows]
            p_sh, p_rd = signflip_p(d_sh, A["n_perm"], rng), signflip_p(d_rd, A["n_perm"], rng)
            p = max(p_sh, p_rd)
            pv.append(p)
            extra = {}
            if "cross_task" in rows[0]["layers"]:
                d_ct = [math.log(r["layers"]["last"][l][1]) - math.log(r["layers"]["cross_task"][l][1]) for r in rows]
                p_ct = signflip_p(d_ct, A["n_perm"], rng)
                extra = dict(p_vs_shuffle=p_sh, p_vs_random=p_rd, p_vs_cross_task=p_ct, p_a4=max(p_rd, p_ct))
                pv_a4.append(max(p_rd, p_ct))
            per_layer.append(dict(layer=l, **{f"{v}_{m}": rec[v][m] for v in rec for m in rec[v]}, p_vs_controls=p,
                                  **extra))
        adj = holm(pv)
        for pl, a in zip(per_layer, adj):
            pl["p_holm"] = a
        if pv_a4:
            for pl, a in zip(per_layer, holm(pv_a4)):
                pl["p_holm_a4"] = a
        ok_layers = [pl["layer"] for pl in per_layer
                     if pl["p_holm"] < PR["c3_alpha"] and pl["last_recovery"] > 0
                     and pl["last_d_valid_mass"] >= -PR["valid_mass_tolerance"]]
        a4_layers = [pl["layer"] for pl in per_layer
                     if pl.get("p_holm_a4", 1.0) < PR["c3_alpha"] and pl["last_recovery"] >= 0.5
                     and pl["last_d_valid_mass"] >= -PR["valid_mass_tolerance"]] if pv_a4 else None
        summary["patching"].append(dict(family=fam, post=post, context=ctx, n_prompts=len(rows), layers=per_layer,
                                        passing_layers=ok_layers, splits=sorted({r.get("split", "phase0") for r in rows}),
                                        passing_layers_a4=a4_layers))
        c3[f"{fam}/{post}/{ctx}"] = {"pass": bool(ok_layers), "passing_layers": ok_layers,
                                     "best_last_recovery": max(pl["last_recovery"] for pl in per_layer)}
        if a4_layers is not None:
            c3_a4[f"{fam}/{post}/{ctx}"] = {"pass": bool(a4_layers), "passing_layers": a4_layers}

    # ---- pre-registered pass criteria
    P = {}
    for fam, fc in cfg["families"].items():
        main = fc["main_post"]
        if not any(d["family"] == fam for d in summary["decomposition"]):
            continue
        for tier in (1, 2):
            dec = [d for d in summary["decomposition"] if d["family"] == fam and d["post"] == main and d["tier"] == tier
                   and d.get("split", "all") == "all"]
            if dec:
                d = dec[0]
                P[f"c1_gap_positive/{fam}/tier{tier}"] = bool(d["G"]["lo"] > 0)
                width = d["context_share"]["hi"] - d["context_share"]["lo"]
                P[f"c2_ci_width/{fam}/tier{tier}"] = {"width": width, "pass": bool(width < PR["c2_ci_width_max_fraction"])}
        if fc.get("rlzero_post") and (fam, fc["rlzero_post"], "chat") in S and (fam, main, "chat") in S:
            for tier in (1, 2):
                rows = []
                for u in S[(fam, main, "chat")]:
                    if u in S[(fam, fc["rlzero_post"], "chat")] and u in S[(fam, "base", "base")] and S[(fam, main, "chat")][u]["tier"] == tier:
                        gi = logN(S[(fam, "base", "base")][u]) - logN(S[(fam, main, "chat")][u])
                        gr = logN(S[(fam, "base", "base")][u]) - logN(S[(fam, fc["rlzero_post"], "chat")][u])
                        rows.append(dict(task=S[(fam, main, "chat")][u]["task"], d=gi - gr))
                if rows:
                    r = hboot(rows, {"x": lambda r: r["d"]}, lambda m: m["x"], n_boot, rng)
                    P[f"c1_rlzero_smaller/{fam}/tier{tier}"] = {"diff": r, "pass": bool(r["lo"] > 0)}
    P["c3_patching"] = c3
    if c3_a4:
        # A4 (registered 2026-11-25, held-out tasks): a layer passes if the last-position patch recovers >= 50% of the
        # gap within the valid-mass tolerance and beats the random-direction and cross-task controls (Holm across
        # layers, p < alpha). The same-task shuffle is reported (p_vs_shuffle) as a test of wording specificity.
        P["c3_a4"] = c3_a4
    # A5 (registered 2026-11-25): C2 only where the share is defined (CI of G excludes 0).
    for d in summary["decomposition"]:
        if d["post"] == cfg["families"][d["family"]]["main_post"] and d.get("split") == "heldout":
            w = d["context_share"]["hi"] - d["context_share"]["lo"]
            P[f"c2_a5/{d['family']}/tier{d['tier']}/heldout"] = (
                {"width": w, "pass": bool(w < PR["c2_ci_width_max_fraction"])} if d["share_defined"]
                else {"width": None, "pass": None, "note": "share undefined: CI of G includes 0"})
    # Amendment A2 (after phase 0 on OLMo 2 1B): C3 is evaluated on the patching screen in the 3-shot ("base")
    # context, where both models answer. In the chat context the base donor puts ~0.3% (tier 2) of its mass on valid
    # answers, so every patch, including both controls, lowers valid mass by ~0.8 and the pre-registered valid-mass
    # tolerance cannot be met at any layer. Chat-context screens are still computed and reported.
    P["c3_patching_amended"] = {k: v for k, v in c3.items() if k.endswith("/base")}
    summary["pass"] = P
    summary["aligned_context"] = args.aligned
    summary["amendments"] = [
        "A1: chat_cue context (chat template + 'Answer:' prefill) added as an aligned context; pre-registered chat "
        "context kept as the primary analysis",
        "A2: C3 evaluated on patching in the 3-shot context; chat-context patching still reported",
    ]

    (out / "summary.json").write_text(json.dumps(_finite(summary), indent=1, allow_nan=False))
    make_figures(summary, out)
    print(json.dumps(_finite(P), indent=1))


def make_figures(summary, out: Path):
    """Figures never block the analysis: summary.json is already written; on any plotting error the traceback is
    printed and figures can be re-rendered with scripts/make_figures.py."""
    try:
        from p0.figures import render_all
        render_all(summary, out)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("[figures] rendering failed; summary.json is intact. Re-run: python scripts/make_figures.py")


if __name__ == "__main__":
    main()
