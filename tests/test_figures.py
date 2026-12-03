"""Every paper figure must render with zero layout issues (text/text, text/mark, off-canvas, font < 6 pt),
both on the realistic synthetic layout preview and on degenerate values (negative or zero gaps, flat curves)."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _mock():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "mock_summary.py")], check=True, cwd=ROOT / "scripts")
    return json.loads((ROOT / "results_mock" / "mock_summary.json").read_text())


def test_mock_figures_clean(tmp_path):
    from p0.figures import render_all
    rep = render_all(_mock(), tmp_path)
    assert len(rep) >= 5
    assert {k: v for k, v in rep.items() if v} == {}


def test_degenerate_figures_clean(tmp_path):
    """Flip every gap to negative and flatten the temperature curves: layouts must still be clean."""
    from p0.figures import render_all
    S = copy.deepcopy(_mock())
    for d in S["decomposition"]:
        for k in ("est", "lo", "hi"):
            d["G"][k] = -0.2 * d["G"][k]
    for t in S["temperature"]:
        c = t["curve"]
        c["log_n1"] = [c["base_log_n1"] + 0.5] * len(c["T"])
        c["log_n1_lo"] = [v - 0.6 for v in c["log_n1"]]; c["log_n1_hi"] = [v + 0.6 for v in c["log_n1"]]
        t["recovery_fraction"] = {"est": 0.0, "lo": -0.1, "hi": 0.1}
    for h in S["h1a"]:
        h["gamma"] = {"est": 1.0, "lo": 0.95, "hi": 1.05, "n_tasks": 1, "n_rows": 1}
    # undefined values arrive as null: one patching screen fully undefined, one with scattered nulls
    for pl in S["patching"][0]["layers"]:
        for k in ("last_recovery", "all_recovery", "shuffle_recovery", "random_recovery"):
            pl[k] = None
    for pl in S["patching"][1]["layers"][::3]:
        pl["random_recovery"] = None
    S = json.loads(json.dumps(S))
    rep = render_all(S, tmp_path)
    assert {k: v for k, v in rep.items() if v} == {}


def test_negative_component_is_visible(tmp_path):
    """A negative Shapley component must be drawn leftwards from 0, never hidden under a positive bar
    (bug found on the real OLMo 2 1B results, tier 2 context share < 0)."""
    import matplotlib
    from matplotlib.colors import to_hex
    from p0 import figures as F
    from p0 import viz as V
    S = copy.deepcopy(_mock())
    d = [x for x in S["decomposition"] if x["family"] == "olmo3_7b" and x["post"] == "instruct_final"
         and x["tier"] == 2][0]
    d["context_share"] = {"est": -0.6, "lo": -0.9, "hi": -0.3}
    d["weight_share"] = {"est": 1.6, "lo": 1.3, "hi": 1.9}
    captured = {}
    orig = V.save
    V.save = lambda fig, path, audit=True: captured.setdefault("fig", fig) and []
    try:
        F.fig_decomposition(F._nan(S), "olmo3_7b", tmp_path)
    finally:
        V.save = orig
    ax = captured["fig"].axes[1]
    ctx = [p for p in ax.patches if to_hex(p.get_facecolor()) == V.MECH["context"] and p.get_width() < 0]
    assert ctx and all(abs(p.get_x()) < 1e-12 for p in ctx), "negative context bar must start at 0 and go left"
    import matplotlib.pyplot as plt
    plt.close("all")


def test_temperature_note_finds_room(tmp_path):
    """Curve flat on the base line, a wide band, and validity lost everywhere (found on the phase-1 smoke data):
    every first-choice spot for the note collides, so the figure must add headroom instead of overlapping."""
    from p0.figures import render_all
    S = copy.deepcopy(_mock())
    for t in S["temperature"]:
        c = t["curve"]
        n = len(c["T"])
        c["log_n1"] = [c["base_log_n1"] - 0.05 + 0.04 * i / n for i in range(n)]
        c["log_n1_lo"] = [v - 0.65 for v in c["log_n1"]]; c["log_n1_hi"] = [v + 0.6 for v in c["log_n1"]]
        c["valid_mass"] = [0.01] * n; c["valid_mass_lo"] = [0.0] * n; c["valid_mass_hi"] = [0.02] * n
        t["recovery_fraction"] = {"est": 0.98, "lo": 0.9, "hi": 1.0}
    rep = render_all(json.loads(json.dumps(S)), tmp_path)
    assert {k: v for k, v in rep.items() if k.startswith("fig_temperature") and v} == {}


def _capture_all(S, tmp_path):
    """Render every figure, keeping the Figure objects instead of saving them."""
    from p0 import figures as F
    from p0 import viz as V
    figs = []
    orig = V.save
    V.save = lambda fig, path, audit=True: figs.append(fig) or []
    try:
        F.render_all(S, tmp_path)
    finally:
        V.save = orig
    return figs


def test_type_scale_and_font(tmp_path):
    """Every text in every figure uses the one font and one of the three sizes of the type scale (title, label, text),
    so text in the same role has the same size across panels and figures."""
    import matplotlib.pyplot as plt
    from p0 import viz as V
    figs = _capture_all(_mock(), tmp_path)
    sizes, fams = set(), set()
    for fig in figs:
        fig.canvas.draw()
        for t in fig.findobj(lambda a: hasattr(a, "get_text") and hasattr(a, "get_fontsize")):
            if t.get_text().strip() and t.get_visible():
                sizes.add(round(t.get_fontsize(), 2)); fams.add(t.get_fontname())
    plt.close("all")
    assert sizes <= {V.FS_TITLE, V.FS_LABEL, V.FS_TEXT}, sizes
    assert len(fams) == 1, fams


def test_legend_grid_columns_align(tmp_path):
    """Entries of a multi-row legend start at the same x in every row (column alignment)."""
    import matplotlib.pyplot as plt
    from p0 import viz as V
    fig = plt.figure(figsize=(3.0, 1.0))
    rows = [[("line", "a", dict(color="k")), ("line", "short", dict(color="k"))],
            [("line", "a much longer label", dict(color="k")), ("line", "b", dict(color="k"))],
            [("patch", "single entry row that is wide", dict(facecolor="k"))]]
    arts = V.legend_grid(fig, 0.02, 0.8, rows, row_step=0.3)
    texts = [a for a in arts if hasattr(a, "get_text")]
    x = [t.get_position()[0] for t in texts]
    assert abs(x[1] - x[3]) < 1e-9 and abs(x[0] - x[2]) < 1e-9 and abs(x[0] - x[4]) < 1e-9
    # the second column clears the widest first-column entry
    r = fig.canvas.get_renderer()
    assert texts[2].get_window_extent(r).x1 < texts[3].get_window_extent(r).x0 - 5
    plt.close("all")


def test_decomposition_arrows_equal_gaps(tmp_path):
    """Panel a arrows: anchored at the circle centres, with the same visible gap at the tail and at the tip (the tip's
    shrink adds the half line width that the round join extends beyond the end point)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch
    from p0 import figures as F
    from p0 import viz as V
    figs = []
    orig = V.save
    V.save = lambda fig, path, audit=True: figs.append(fig) or []
    try:
        F.fig_decomposition(F._nan(_mock()), "olmo3_7b", tmp_path)
    finally:
        V.save = orig
    ax = figs[0].axes[0]
    centres = {tuple(round(v, 9) for v in c.center): c for c in ax.patches if isinstance(c, Circle)}
    arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
    assert len(arrows) == 4
    pt_per_unit = ax.get_window_extent().width / (ax.get_xlim()[1] - ax.get_xlim()[0]) * 72 / figs[0].dpi
    for a in arrows:
        (xa, ya), (xb, yb) = a._posA_posB
        ca, cb = centres[(round(xa, 9), round(ya, 9))], centres[(round(xb, 9), round(yb, 9))]
        gap_tail = a.shrinkA - ca.radius * pt_per_unit
        gap_tip = a.shrinkB - cb.radius * pt_per_unit - a.get_linewidth() / 2
        assert abs(gap_tail - gap_tip) < 0.05 and gap_tail > 1.0, (a.get_gid(), gap_tail, gap_tip)
    plt.close("all")


def test_rlzero_branch_has_no_connector(tmp_path):
    """Panel c: the RL-Zero branch is set off by a vertical separator; no line runs from Base to RL-Zero across the
    intervals of the other checkpoints."""
    import matplotlib.pyplot as plt
    from p0 import figures as F
    from p0 import viz as V
    figs = []
    orig = V.save
    V.save = lambda fig, path, audit=True: figs.append(fig) or []
    try:
        F.fig_decomposition(F._nan(_mock()), "olmo3_7b", tmp_path)
    finally:
        V.save = orig
    ax = figs[0].axes[2]
    xr = max(ax.get_xticks())
    for ln in ax.get_lines():
        xs = list(ln.get_xdata())
        if len(xs) == 2 and xs[0] != xs[1]:
            assert not (min(xs) < 0.5 and max(xs) > xr - 0.5), "a line runs from Base to RL-Zero"
    vlines = [ln for ln in ax.get_lines() if len(set(ln.get_xdata())) == 1 and ln.get_linestyle() != "-"
              and ln.get_xdata()[0] not in ax.get_xticks()]
    assert vlines, "separator missing"
    plt.close("all")


def test_rows_figure_clean(tmp_path):
    """fig_rows on synthetic per-row data (bimodal row norms, three models) renders without layout issues."""
    import numpy as np
    from p0 import figures as F
    rng = np.random.default_rng(0)

    def mat(n):
        bn = np.concatenate([10 ** rng.normal(-2.7, 0.2, n // 2), 10 ** rng.normal(-0.1, 0.15, n - n // 2)])
        cs = np.clip(1 - 0.03 / bn * rng.uniform(0.5, 1.5, n), -0.1, 1)
        return {"rows": {"base_norm": bn.tolist(), "cos": cs.tolist(), "update_norm": (0.03 * np.ones(n)).tolist()}}

    R = {f: {"family": f, "posts": {"final": {"matrices": {
        "model.layers.0.self_attn.q_proj.weight": mat(256), "model.layers.0.self_attn.k_proj.weight": mat(256)}}}}
         for f in ("olmo2_1b", "olmo2_7b", "olmo2_13b")}
    assert F.fig_rows(R, tmp_path) == []
    assert (tmp_path / "fig_rows_layer0.pdf").exists()
    b, tq, tk = F.small_coordinates(R["olmo2_1b"]["posts"]["final"]["matrices"])
    assert 0.3 < b.mean() < 0.6 and 1e-3 < tq < 0.5


def test_main_study_figures_clean(tmp_path):
    """Cross-family figures of the main study render without layout issues from the final summary (8.23)."""
    import json
    import pytest
    from pathlib import Path
    from p0 import figures as F
    p = Path(__file__).resolve().parents[1] / "results" / "main" / "analysis" / "summary.json"
    if not p.exists():
        pytest.skip("final summary not present")
    s = F._nan(json.loads(p.read_text()))
    assert F.fig_families(s, tmp_path) == []
    assert F.fig_patch_families(s, tmp_path) == []
    assert F.fig_dose(s, tmp_path, ["olmo2_1b", "olmo2_7b", "olmo3_7b"]) == []
    for fam in ("olmo3_7b", "qwen25_7b"):
        assert F.fig_decomposition(s, fam, tmp_path) == []
        assert F.fig_affine(s, fam, tmp_path) == []
