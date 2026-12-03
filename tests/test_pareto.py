"""A8 (Pareto): decoding transforms at the decision position and the selection and test logic."""
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_pareto import stats_from_logits  # noqa: E402
import analyze_pareto as AP  # noqa: E402


def test_temperature_and_min_p():
    z = torch.tensor([[2.0, 1.0, 0.0, -1.0, -3.0]])
    ft = [[0, 1, 2]]
    vm, n1 = stats_from_logits(z, ft)[0]
    p = torch.softmax(z[0], 0)
    assert abs(vm - float(p[:3].sum())) < 1e-6
    q = p[:3] / p[:3].sum()
    assert abs(n1 - math.exp(float(-(q * q.log()).sum()))) < 1e-5
    # higher temperature: flatter over the valid tokens
    assert stats_from_logits(z, ft, T=3.0)[0][1] > n1
    # min-p 0.5: keeps tokens with p >= 0.5 max p, i.e. only token 0 (p1/p0 = e^-1 < 0.5)
    vm2, n12 = stats_from_logits(z, ft, T=1.0, min_p=0.5)[0]
    assert abs(vm2 - 1.0) < 1e-6 and abs(n12 - 1.0) < 1e-6
    # min-p that removes every valid token
    vm3, n13 = stats_from_logits(z, [[3, 4]], T=1.0, min_p=0.5)[0]
    assert vm3 == 0.0 and math.isnan(n13)


def test_selection_respects_the_tolerance():
    cells = {"steer_a0": (np.array([1.0]), np.array([0.90])), "steer_a1": (np.array([1.5]), np.array([0.89])),
             "steer_a2": (np.array([2.0]), np.array([0.80])), "temp_T1": (np.array([1.0]), np.array([0.90])),
             "temp_T2": (np.array([1.3]), np.array([0.885]))}
    ops = AP.select(cells, 0.90, 0.02)
    assert ops == {"steer": "steer_a1", "temp": "temp_T2"}


def _rows(fam_gain, n_tasks=12, per=5, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in ("select", "test", "single"):
        for t in range(n_tasks):
            for j in range(per):
                post = 2.0 + 0.1 * rng.random()
                c = {"steer_a0": [0.9, post], "steer_a1": [0.895, post * math.exp(fam_gain)],
                     "temp_T1": [0.9, post], "temp_T2": [0.895, post * math.exp(0.1)],
                     "minp_m0.1_T2": [0.9, post * math.exp(0.05)]}
                for k in range(2):
                    c[f"rand{k}_a0"] = [0.9, post]; c[f"rand{k}_a1"] = [0.9, post]
                rows.append({"uid": f"{s}{t}{j}", "task": f"t{t}", "tier": 2, "set": s, "context": "base",
                             "base": [0.5, post * 3], "post_clean": [0.9, post], "cells": c})
    return rows


def test_analysis_detects_a_planted_pareto_advantage(tmp_path):
    rd = tmp_path / "res"
    (rd / "pareto").mkdir(parents=True)
    for fam, g in (("good", 0.4), ("null", 0.1)):
        with gzip.open(rd / "pareto" / f"{fam}__pareto.jsonl.gz", "wt") as f:
            for r in _rows(g, seed=hash(fam) % 100):
                f.write(json.dumps(r) + "\n")
    cfg = {"seed": 1, "results_dir": str(rd), "a7": {"layers": {"good": {}, "null": {}}, "min_gap": 0.1},
           "pareto": {"tolerance": 0.02, "alpha_test": 0.01, "primary": ["good", "null"]}}
    import analyze_pareto
    analyze_pareto.load_config = lambda p: cfg
    analyze_pareto.results_dir = lambda c: rd
    sys.argv = ["x", "--config", "x", "--n_boot", "200"]
    analyze_pareto.main()
    S = json.loads((rd / "analysis_pareto" / "summary_pareto.json").read_text())
    G, N = S["families"]["good"]["base"], S["families"]["null"]["base"]
    assert G["operating_points"]["steer"]["cell"] == "steer_a1" and G["operating_points"]["temp"]["cell"] == "temp_T2"
    assert G["a8"] is True and N["a8"] is False
    assert abs(G["operating_points"]["steer"]["gain"] - 0.4) < 1e-9
