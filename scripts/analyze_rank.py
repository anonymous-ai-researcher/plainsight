"""Analysis of A10 (preregistration/PREREG_A10.md). Writes results_dir/analysis_rank/summary_rank.json.

Prompts are paired across the base and the post-trained checkpoint (same uid, context, set). The alternatives A of a
prompt are its valid first tokens that carry at least rank.alt_share of the base model's valid first-token mass; a
prompt with fewer than rank.min_alts alternatives is excluded. Per prompt and checkpoint:
  coverage    fraction of A ranked above every invalid token
  inv_above   median over A of the number of invalid tokens ranked above the alternative
  margin      mean over A of log p(most likely valid token) - log p(a), in nats (a = that token contributes 0)
  separation  min over A of log p(a) minus log p(most likely invalid token): positive iff some min-p threshold keeps
              every alternative and removes every invalid token
  tau         Kendall tau between the base and post-trained log-probabilities over A (post-trained row only)
Per family, context, and set: task means with 95% task-resampling intervals for both checkpoints and for the
post-minus-base differences, the fraction of prompts with positive separation, and the registered tests:
  P1  mean coverage of the post-trained model >= coverage_target (reported with its interval; not a test)
  P2  margin increases from base to post (task-level one-sided t test; Holm over rank.primary)
  P3  separation does not fall: post-minus-base fraction of separable prompts (reported)
  P4  mean tau >= tau_target (reported with its interval)
Usage: python scripts/analyze_rank.py --config configs/rank.yaml
"""
from __future__ import annotations

import argparse
import json
import zlib

import numpy as np
from scipy.stats import kendalltau

from analyze import holm
from common import load_config, read_jsonl_gz, results_dir
from p0.cluster import ci_task, paired, task_means


def prompt_metrics(b, p, share, min_alts):
    """b, p: the base and post-trained rows of one prompt. None if fewer than min_alts alternatives."""
    lb, lp = np.array(b["valid_lp"]), np.array(p["valid_lp"])
    pb = np.exp(lb)
    vm = pb.sum()
    A = np.where(pb / vm >= share)[0] if vm > 0 else np.array([], int)
    if len(A) < min_alts:
        return None
    out = {}
    for name, row, l in (("base", b, lb), ("post", p, lp)):
        inv_lp, inv_rank = row["inv"][1], row["inv"][2]
        ranks = np.array(row["valid_rank"])[A]
        # invalid tokens above an alternative = its rank minus the valid tokens above it
        allr = np.sort(np.array(row["valid_rank"]))
        n_valid_above = np.searchsorted(allr, ranks)
        out[name] = {"coverage": float(np.mean(l[A] > inv_lp)),
                     "inv_above": float(np.median(ranks - n_valid_above)),
                     "margin": float(np.mean(l.max() - l[A])),
                     "separation": float(l[A].min() - inv_lp)}
    tau = kendalltau(lb[A], lp[A]).correlation if len(A) >= 2 else np.nan
    out["tau"] = float(tau) if tau == tau else None
    out["n_alts"] = int(len(A))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    RC = cfg["rank"]
    rd = results_dir(cfg)
    out = {"alt_share": RC["alt_share"], "min_alts": RC["min_alts"], "families": {}}
    for fam in RC["families"]:
        fb, fp = rd / "rank" / f"{fam}__base.jsonl.gz", rd / "rank" / f"{fam}__post.jsonl.gz"
        if not (fb.exists() and fp.exists()):
            print(f"[skip] {fam}", flush=True)
            continue
        B = {(r["uid"], r["context"], r["set"]): r for r in read_jsonl_gz(fb)}
        Pp = {(r["uid"], r["context"], r["set"]): r for r in read_jsonl_gz(fp)}
        out["families"][fam] = {}
        for ctx in RC["contexts"]:
            for sname in ("confirm", "tier1"):
                rng = np.random.default_rng([cfg["seed"], zlib.crc32(f"{fam}|{ctx}|{sname}".encode())])
                keys = [k for k in B if k[1] == ctx and k[2] == sname and k in Pp]
                M, tasks = [], []
                for k in keys:
                    m = prompt_metrics(B[k], Pp[k], RC["alt_share"], RC["min_alts"])
                    if m is not None:
                        M.append(m); tasks.append(B[k]["task"])
                if not M:
                    continue
                E = {"n_prompts": len(M), "n_excluded": len(keys) - len(M), "n_tasks": len(set(tasks)),
                     "n_alts_median": float(np.median([m["n_alts"] for m in M]))}
                for met in ("coverage", "inv_above", "margin", "separation"):
                    for ck in ("base", "post"):
                        v = [m[ck][met] for m in M]
                        E[f"{met}_{ck}"] = ci_task(task_means(v, tasks), a.n_boot, rng)
                    d = [m["post"][met] - m["base"][met] for m in M]
                    E[f"{met}_diff"] = paired(d, tasks, a.n_boot, rng)
                for ck in ("base", "post"):
                    E[f"separable_{ck}"] = float(np.mean([m[ck]["separation"] > 0 for m in M]))
                taus = [(m["tau"], t) for m, t in zip(M, tasks) if m["tau"] is not None]
                E["tau"] = ci_task(task_means([x for x, _ in taus], [t for _, t in taus]), a.n_boot, rng)
                out["families"][fam][f"{ctx}|{sname}"] = E
    prim = [f for f in RC["primary"] if f in out["families"] and "base|confirm" in out["families"][f]]
    ps = [out["families"][f]["base|confirm"]["margin_diff"]["t_task"] for f in prim]
    for f, p in zip(prim, holm(ps)):
        E = out["families"][f]["base|confirm"]
        E["margin_diff"]["p_holm"] = float(p)
        E["p1"] = bool(E["coverage_post"]["est"] >= RC["coverage_target"])
        E["p2"] = bool(p < RC["alpha"])
        E["p4"] = bool(E["tau"]["est"] >= RC["tau_target"])
    od = rd / "analysis_rank"
    od.mkdir(exist_ok=True)
    (od / "summary_rank.json").write_text(json.dumps(out, indent=1))
    for fam, D in out["families"].items():
        for key, E in D.items():
            print(f"A10 {fam}|{key}: n {E['n_prompts']}, coverage base {E['coverage_base']['est']:.3f} post "
                  f"{E['coverage_post']['est']:.3f}; margin base {E['margin_base']['est']:.2f} post "
                  f"{E['margin_post']['est']:.2f} (diff p {E['margin_diff']['t_task']:.2g}); separable base "
                  f"{E['separable_base']:.2f} post {E['separable_post']:.2f}; tau {E['tau']['est']:.2f}", flush=True)


if __name__ == "__main__":
    main()
