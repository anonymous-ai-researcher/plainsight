"""A7: the confirmation tasks and the analysis on synthetic rows."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from common import load_config  # noqa: E402
from p0.data_a7 import A7_TASKS  # noqa: E402
from p0.tasks import build_instances  # noqa: E402
import analyze_a7 as A  # noqa: E402


def test_confirmation_tasks_only_with_the_flag_and_main_study_unchanged():
    cfg = load_config(str(ROOT / "configs" / "phase1_pinned.yaml"))
    assert not [i for i in build_instances(cfg) if i.split == "confirm"]
    c7 = load_config(str(ROOT / "configs" / "a7.yaml"))
    ins = [i for i in build_instances(c7) if i.split == "confirm"]
    assert len(ins) == 28 * 20 and len({i.task for i in ins}) == 28
    rest = [i.uid for i in build_instances(c7) if i.split != "confirm"]
    assert rest == [i.uid for i in build_instances(cfg)]
    for t, (x, ents) in A7_TASKS.items():
        forms = [f for _, fs in ents for f in fs]
        assert len(forms) == len(set(forms)) and len(ents) >= 4 and x[0].lower() not in "aeio"


def _rows(eff, n_tasks=28, n_t=20, n_rand=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_tasks):
        for k in range(n_t):
            post, gap = 2.0, 1.0
            def st(x):
                return (0.9, math.exp(x))
            cells = {"steer": st(post + eff * gap + 0.05 * rng.standard_normal()),
                     "a4": st(post + eff * gap + 0.05 * rng.standard_normal()),
                     "a4_cross": st(post + 0.05 * rng.standard_normal())}
            for r in range(n_rand):
                cells[f"steer_rand{r}"] = st(post + 0.05 * rng.standard_normal())
                cells[f"a4_rand{r}"] = st(post + 0.05 * rng.standard_normal())
            rows.append(dict(task=f"t{t:02d}", base=st(post + gap), post_clean=st(post), cells=cells))
    return rows


def test_cell_recovery_and_task_level_test():
    rng = np.random.default_rng(1)
    c = A.cell(_rows(0.6), "steer", ["steer_rand"], 3, 500, rng)
    assert abs(c["recovery"]["est"] - 0.6) < 0.02 and c["recovery"]["lo"] > 0.5
    assert c["t_task"] < 1e-10 and c["controls"]["steer_rand"]["n_tasks_positive"] == 28
    c = A.cell(_rows(0.6), "a4", ["a4_rand", "a4_cross"], 3, 500, rng)
    assert c["t_task"] < 1e-10 and set(c["controls"]) == {"a4_rand", "a4_cross"}
    c0 = A.cell(_rows(0.0), "steer", ["steer_rand"], 3, 500, rng)
    assert c0["t_task"] > 0.01


def test_a7_figure_renders_without_layout_issues(tmp_path):
    """fig_a7 from synthetic rows: pooled recovery equals the planted value and the layout audit is clean."""
    import math
    import numpy as np
    from p0 import figures as F
    rng = np.random.default_rng(0)
    fams = ["olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b"]
    rows, summ = {}, {"families": {}}
    for f in fams:
        R = []
        for t in range(28):
            for j in range(10):
                g = 0.5 + 0.1 * rng.random()
                post = 2.0
                cells = {"steer": [0.9, post * math.exp(0.5 * g)], "a4": [0.9, post * math.exp(0.6 * g)],
                         "a4_cross": [0.5, post]}
                for k in range(10):
                    cells[f"steer_rand{k}"] = [0.9, post]; cells[f"a4_rand{k}"] = [0.9, post]
                R.append({"task": f"t{t}", "base": [0.9, post * math.exp(g)], "post_clean": [0.9, post], "cells": cells})
        rows[f] = R
        ctl = {"ci_task": {"est": 0.3, "lo": 0.2, "hi": 0.4}, "t_task": 1e-6, "flip_task": 1e-5, "n_tasks_positive": 28}
        summ["families"][f] = {"steer_layer": 10, "a4_layer": 12, **{k: {
            "recovery": {"est": r, "lo": r - 0.05, "hi": r + 0.05}, "dvm": 0.0, "t_task": 1e-6, "flip_task": 1e-5,
            "p_holm": 1e-6, "a7": r >= 0.5, "primary": True,
            "per_task_recovery": {f"t{t}": r for t in range(28)},
            "controls": {c: ctl for c in (("steer_rand",) if k == "steer" else ("a4_rand", "a4_cross"))}}
            for k, r in (("steer", 0.5), ("a4", 0.6))}}
    C = F.a7_cells(rows, summ, n_boot=200)
    assert abs(C["olmo2_7b"]["steer"]["controls"]["steer_rand"]["recovery"]["est"]) < 1e-9
    assert abs(C["olmo2_7b"]["a4"]["controls"]["a4_cross"]["recovery"]["est"]) < 1e-9
    assert F.fig_a7(C, tmp_path) == []
