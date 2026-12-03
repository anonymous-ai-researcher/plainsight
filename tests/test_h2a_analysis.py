"""H2a analysis on synthetic rows: a planted smaller gap in one language is found; the valid-mass gate works."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import analyze_h2a as A  # noqa: E402


def _rows(rng, n_tasks=6, n_t=10, g=1.0, shrink=0.0, vm_post=0.8):
    be, pe, bL, pL = {}, {}, {}, {}
    for t in range(n_tasks):
        for k in range(n_t):
            uid = f"knowledge/task{t}/t{k}"
            nb = math.exp(2.0 + 0.1 * rng.standard_normal())
            np_ = nb / math.exp(g + 0.05 * rng.standard_normal())
            npl = nb / math.exp(g * (1 - shrink) + 0.05 * rng.standard_normal())
            be[uid] = dict(tier=2, task=f"task{t}", N1=nb, valid_mass=0.9)
            pe[uid] = dict(tier=2, task=f"task{t}", N1=np_, valid_mass=0.9)
            bL["es:" + uid] = dict(tier=2, task=f"task{t}", N1=nb, valid_mass=0.9)
            pL["es:" + uid] = dict(tier=2, task=f"task{t}", N1=npl, valid_mass=vm_post)
    return be, pe, bL, pL


def test_planted_smaller_gap_is_detected():
    rng = np.random.default_rng(0)
    c = A.cell(*_rows(rng, shrink=0.4), "es", 2, 20000, 200, np.random.default_rng(1))
    assert c["n"] == 60 and c["n_tasks"] == 6
    assert abs(c["d"]["est"] + 0.4) < 0.05 and c["d"]["hi"] < 0
    assert c["p"] < 1e-3
    c0 = A.cell(*_rows(rng, shrink=0.0), "es", 2, 20000, 200, np.random.default_rng(1))
    assert c0["p"] > 0.01


def test_valid_mass_ratio():
    rng = np.random.default_rng(0)
    c = A.cell(*_rows(rng, shrink=0.4, vm_post=0.3), "es", 2, 2000, 50, np.random.default_rng(1))
    assert abs(c["vm_ratio_post"] - 0.3 / 0.9) < 1e-9          # below the 0.5 gate: not evaluable


def test_only_aligned_instances_of_the_tier():
    rng = np.random.default_rng(0)
    be, pe, bL, pL = _rows(rng)
    del pL["es:knowledge/task0/t0"]
    be["x"] = dict(tier=1, task="x", N1=2.0, valid_mass=1.0)
    c = A.cell(be, pe, bL, pL, "es", 2, 2000, 50, np.random.default_rng(1))
    assert c["n"] == 59


def test_h2a_figure_renders_without_layout_issues(tmp_path):
    from p0 import figures as F
    cells = {}
    for i, f in enumerate(["olmo2_7b", "olmo3_7b", "tulu3_8b", "qwen25_7b", "olmo2_1b"]):
        for L in ("es", "fr", "zh"):
            for t in (1, 2):
                e = 0.1 * (i - 2)
                cells[f"{f}|base|{L}|t{t}"] = {"ci_task": {"est": e, "lo": e - 0.2, "hi": e + 0.2},
                                               "evaluable": L != "zh", "h2a": e > 0.05}
    assert F.fig_h2a(cells, tmp_path) == []
