"""A10: rank statistics at the decision position and the per-prompt metrics."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_rank import rank_stats  # noqa: E402
from analyze_rank import prompt_metrics  # noqa: E402


def test_rank_stats_match_brute_force():
    g = torch.Generator().manual_seed(0)
    lp = torch.log_softmax(torch.randn(500, generator=g) * 3, 0)
    ft = [7, 42, 99, 300, 1]
    s = rank_stats(lp, ft)
    order = sorted(range(500), key=lambda i: (-float(lp[i]), i))
    rank = {t: order.index(t) for t in range(500)}
    assert s["valid_rank"] == [rank[t] for t in ft]
    inv = max((i for i in range(500) if i not in ft), key=lambda i: float(lp[i]))
    assert s["inv"][0] == inv and s["inv"][2] == rank[inv]
    vr = sorted(rank[t] for t in ft)
    assert s["n_inv_above_k"] == [sum(1 for i in order[:r] if i not in ft) for r in vr]
    assert s["top"][0] == order[0]


def _row(lps, inv_lp, ranks):
    return {"valid_lp": list(lps), "inv": [999, inv_lp, 0], "valid_rank": list(ranks)}


def test_prompt_metrics():
    # base: three alternatives of 0.3, 0.3, 0.2 and a fourth of 0.001; post sharpens but keeps the order
    lb = np.log([0.3, 0.3, 0.2, 0.001]); lp = np.log([0.8, 0.1, 0.05, 0.0001])
    b = _row(lb, np.log(0.05), [0, 1, 2, 40]); p = _row(lp, np.log(0.02), [0, 1, 3, 90])
    m = prompt_metrics(b, p, 0.02, 2)
    assert m["n_alts"] == 3
    assert m["base"]["coverage"] == 1.0 and m["post"]["coverage"] == 1.0
    assert abs(m["post"]["margin"] - np.mean([0, np.log(8), np.log(16)])) < 1e-9
    assert m["post"]["separation"] > 0 and abs(m["post"]["separation"] - (np.log(0.05) - np.log(0.02))) < 1e-9
    assert m["post"]["inv_above"] == 0 and m["tau"] > 0.8   # a tie in the base gives tau-b < 1
    # an alternative pushed below an invalid token
    p2 = _row(np.log([0.8, 0.1, 0.001, 0.0001]), np.log(0.02), [0, 1, 5, 90])
    m2 = prompt_metrics(b, p2, 0.02, 2)
    assert abs(m2["post"]["coverage"] - 2 / 3) < 1e-9 and m2["post"]["separation"] < 0
    # fewer than two alternatives: excluded
    assert prompt_metrics(_row(np.log([0.99, 0.001]), -9, [0, 5]), p, 0.02, 2) is None
