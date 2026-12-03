"""Analysis of A9 (preregistration/PREREG_A9.md). Writes results_dir/analysis_scale/summary_scale.json.

Held-out screen (prompts with a gap of at least scale.min_gap), per family and layer: recovery (ratio of mean log-N1
change to mean gap), valid-mass change, and the task-level paired test of steering against the mean of the random
directions (one-sided t test of task means, p0.cluster), Holm over layers; the A6 criterion with the task as the unit
(recovery >= 0.5, dvm >= -tolerance, Holm p < alpha).
Confirmation at the layer chosen on the held-out tasks: recovery with a task-resampling interval, valid-mass change,
the task-level test against the random directions, Holm over the three families; the A7 criterion.
Usage: python scripts/analyze_scale.py --config configs/scale.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import zlib

import numpy as np

from analyze import holm
from common import load_config, read_jsonl_gz, results_dir
from p0.cluster import paired


def lg(x):
    return math.log(max(x, 1e-300))


def rec_ci(rows, cell, n_boot, rng):
    tasks = sorted({r["task"] for r in rows})
    ta = np.array([r["task"] for r in rows])
    clean = np.array([lg(r["post_clean"][1]) for r in rows])
    g = np.array([lg(r["base"][1]) for r in rows]) - clean
    x = np.array([lg(r["cells"][cell][1]) for r in rows]) - clean
    sx = np.array([x[ta == t].sum() for t in tasks]); sg = np.array([g[ta == t].sum() for t in tasks])
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    b = sx[idx].sum(1) / sg[idx].sum(1)
    per = {t: float(sx[k] / sg[k]) if sg[k] > 0 else None for k, t in enumerate(tasks)}
    return {"est": float(x.sum() / g.sum()), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975))}, per


def versus_random(rows, cell, rand_cells, n_boot, rng):
    d = [lg(r["cells"][cell][1]) - np.mean([lg(r["cells"][c][1]) for c in rand_cells]) for r in rows]
    return paired(d, [r["task"] for r in rows], n_boot, rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    S = cfg["scale"]
    tol, alpha, min_gap, nr = S["tolerance"], S["alpha"], S["min_gap"], int(S["n_random"])
    rd = results_dir(cfg)
    out = {"tolerance": tol, "alpha": alpha, "families": {}}
    for fam in S["families"]:
        fh, fc = rd / "scale" / f"{fam}__heldout.jsonl.gz", rd / "scale" / f"{fam}__confirm.jsonl.gz"
        if not (fh.exists() and fc.exists()):
            print(f"[skip] {fam}", flush=True)
            continue
        meta = json.loads((rd / "scale" / f"{fam}__scale_meta.json").read_text())
        rng = np.random.default_rng([cfg["seed"], zlib.crc32(fam.encode())])
        H = [r for r in read_jsonl_gz(fh) if lg(r["base"][1]) - lg(r["post_clean"][1]) >= min_gap]
        layers = sorted({int(k.split("|")[1]) for k in H[0]["cells"] if k.startswith("steer|")})
        vm0 = np.mean([r["post_clean"][0] for r in H])
        screen = {}
        for l in layers:
            rec, _ = rec_ci(H, f"steer|{l}", 1000, rng)
            t = versus_random(H, f"steer|{l}", [f"rand{k}|{l}" for k in range(nr)], 1000, rng)
            screen[l] = {"recovery": rec["est"], "dvm": float(np.mean([r["cells"][f"steer|{l}"][0] for r in H]) - vm0),
                         "t_task": t["t_task"], "flip_task": t["flip_task"], "ci_task": t["ci_task"]}
        for l, p in zip(layers, holm([screen[l]["t_task"] for l in layers])):
            screen[l]["p_holm"] = float(p)
            s = screen[l]
            s["a6"] = bool(s["recovery"] >= .5 and s["dvm"] >= -tol and p < alpha)
        C = [r for r in read_jsonl_gz(fc) if lg(r["base"][1]) - lg(r["post_clean"][1]) >= min_gap]
        rec, per = rec_ci(C, "steer", a.n_boot, rng)
        t = versus_random(C, "steer", [f"steer_rand{k}" for k in range(nr)], a.n_boot, rng)
        vmc = np.mean([r["post_clean"][0] for r in C])
        rand_rec = rec_ci([dict(r, cells=dict(r["cells"], _r=[np.mean([r["cells"][f"steer_rand{k}"][0] for k in range(nr)]),
                                                                  math.exp(np.mean([lg(r["cells"][f"steer_rand{k}"][1])
                                                                                    for k in range(nr)]))]))
                           for r in C], "_r", 1000, rng)[0]
        out["families"][fam] = {
            "n_layers": meta["n_layers"], "chosen_layer": meta["chosen_layer"], "chosen_feasible": meta["chosen_feasible"],
            "n_heldout": len(H), "n_confirm": len(C), "n_tasks_confirm": len({r["task"] for r in C}),
            "screen": {str(l): screen[l] for l in layers},
            "a6_layers": [l for l in layers if screen[l]["a6"]],
            "best_within_tol": max([l for l in layers if screen[l]["dvm"] >= -tol] or layers,
                                   key=lambda l: screen[l]["recovery"]),
            "confirm": {"recovery": rec, "dvm": float(np.mean([r["cells"]["steer"][0] for r in C]) - vmc),
                        "random_recovery": rand_rec["est"], "per_task_recovery": per, **t,
                        "n_tasks_positive": None}}
        m = np.array([np.mean([lg(r["cells"]["steer"][1]) - np.mean([lg(r["cells"][f"steer_rand{k}"][1])
                                                                     for k in range(nr)]) for r in C if r["task"] == tk])
                      for tk in sorted({r["task"] for r in C})])
        out["families"][fam]["confirm"]["n_tasks_positive"] = int((m > 0).sum())
    # registered: a family with fewer than min_prompts confirmation prompts with a gap is reported, not judged
    fams = [f for f in out["families"] if out["families"][f]["n_confirm"] >= int(S.get("min_prompts", 100))]
    for f in out["families"]:
        out["families"][f]["confirm"]["judged"] = f in fams
        out["families"][f]["confirm"].setdefault("p_holm", None)
        out["families"][f]["confirm"].setdefault("a7", None)
    for f, p in zip(fams, holm([out["families"][f]["confirm"]["t_task"] for f in fams])):
        c = out["families"][f]["confirm"]
        c["p_holm"] = float(p)
        c["a7"] = bool(c["recovery"]["est"] >= .5 and c["dvm"] >= -tol and p < alpha)
    od = rd / "analysis_scale"
    od.mkdir(exist_ok=True)
    (od / "summary_scale.json").write_text(json.dumps(out, indent=1))
    for f, E in out["families"].items():
        c = E["confirm"]
        print(f"A9 {f}: held-out A6 layers {E['a6_layers']}, chosen layer {E['chosen_layer']}; confirm recovery "
              f"{c['recovery']['est']:.3f} [{c['recovery']['lo']:.3f}, {c['recovery']['hi']:.3f}], dvm {c['dvm']:+.4f}, "
              f"random {c['random_recovery']:+.3f}, tasks + {c['n_tasks_positive']}/{E['n_tasks_confirm']}, "
              f"t p {c['t_task']:.2g}, Holm {c['p_holm']}, judged {c['judged']}, A7 {c['a7']}", flush=True)


if __name__ == "__main__":
    main()
