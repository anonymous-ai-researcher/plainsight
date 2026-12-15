"""Paper figures for phase 0, rendered from summary.json. Each figure function returns its layout-audit issues.

  fig_decomposition_<fam>   (text width)   a: the 2x2 design as a square of effective-answer counts
                                           b: Shapley split of the collapse gap per checkpoint and tier
                                           c: effective answers along the training pipeline, RL-Zero branch set off by a separator
  fig_lens_<fam>            (text width)   logit-lens effective answers and valid mass by relative depth
  fig_patching_<fam>_<post> (column)       gap recovered by base-residual patching per layer, controls, Holm strip
  fig_temperature_<fam>     (column)       temperature oracle: best feasible readout temperature vs the base level
  fig_affine_<fam>          (text width)   token-level affine account (H1a): density, fit, slope across checkpoints
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import viz as V


# ------------------------------------------------------------------------------------------------ small utils
def _get(lst, **kw):
    for d in lst:
        if all(d.get(k) == v for k, v in kw.items()):
            return d
    return None


def _posts_in_order(keys):
    rank = {"sft": 0, "dpo": 1, "final": 2, "rlzero": 3}
    return sorted([k for k in keys if k != "base" and not k.startswith("dose")],
                  key=lambda k: (rank[V.stage_key(k)], k))


def _dec(summary, fam, post, tier):
    """Decomposition row over all tasks (the main study also reports a held-out split, the pilot has no split)."""
    for d in summary["decomposition"]:
        if d["family"] == fam and d["post"] == post and d["tier"] == tier and d.get("split", "all") == "all":
            return d
    return None


def _line_posts(summary, fam, keys):
    """The checkpoints of the main training line (the line of the main checkpoint: e.g. instruct_sft, instruct_dpo,
    instruct_final for Olmo 3) and one RL-Zero branch (rlzero_general if present). Interpolation points (dose_*) and
    other lines are left to their own figures, so one figure shows one pipeline."""
    posts = _posts_in_order(keys)
    main = _main_post(summary, fam)
    prefix = main[: -len("final")] if main and main.endswith("final") else ""
    line = [k for k in posts if V.stage_key(k) in ("sft", "dpo", "final") and k.startswith(prefix)
            and (prefix or "_" not in k)]
    rl = [k for k in posts if V.stage_key(k) == "rlzero"]
    rl = [k for k in rl if k == "rlzero_general"] or rl[:1]
    return line + rl


def _family_title(fam):
    return {"olmo3_7b": "Olmo 3 7B", "olmo2_1b": "OLMo 2 1B", "olmo2_7b": "OLMo 2 7B", "olmo2_13b": "OLMo 2 13B",
            "olmo2_32b": "OLMo 2 32B", "tulu3_8b": "Tülu 3 8B", "qwen25_7b": "Qwen2.5 7B",
            "gemma2_9b": "Gemma 2 9B"}.get(fam, fam)


def _main_post(summary, fam):
    for k in ("instruct_final", "final"):
        if _get(summary["decomposition"], family=fam, post=k):
            return k
    posts = [d["post"] for d in summary["decomposition"] if d["family"] == fam]
    return posts[0] if posts else None


# ================================================================================================ shared bits
def _log_ticks(ax, axis="y", ticks=(1, 2, 4, 8, 16, 32, 64)):
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(list(ticks)))
    a.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    a.set_minor_locator(NullLocator())


def _family_tag(fig, fam, y=0.965):
    fig.text(0.995, y, _family_title(fam), ha="right", va="top", fontsize=V.FS_LABEL, color=V.INK2)


def _neff(x):
    return f"{math.exp(x):.1f}"


def _delta(d):
    return f"−{d:.2f}" if d >= 0 else f"+{-d:.2f}"


# ================================================================================================ figure 1
TASKS_SHORT = {1: "sampling", 2: "knowledge"}       # names of the two task tiers as used in the paper


def fig_decomposition(summary, fam, out: Path):
    plt = V.setup()
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    main = _main_post(summary, fam)
    if main is None:
        return []
    FW, FH = V.TEXT_W, 2.6
    fig = plt.figure(figsize=(FW, FH))
    post_lab = V.STAGE_LABEL[V.stage_key(main)]

    # ---------------- a: the 2x2 square
    pa = [0.004, 0.035, 0.235, 0.80]
    ax = fig.add_axes(pa)
    wa, ha_ = pa[2] * FW, pa[3] * FH
    XW = 1.08
    ytop = XW * ha_ / wa - 0.12
    ax.set_xlim(0, XW); ax.set_ylim(-0.12, ytop); ax.axis("off")
    tier = 2 if _get(summary["model_means"], family=fam, model="base", context="base", tier=2) else 1
    cell = {}
    for w in ("base", main):
        for c in ("base", "chat"):
            m = _get(summary["model_means"], family=fam, model=w, context=c, tier=tier)
            cell[(w, c)] = m["logN1"]["est"] if m else float("nan")
    cx = {"base": 0.37, "chat": 0.83}
    cy = {"base": ytop - 0.43, main: ytop - 0.90}
    pos = {(w, c): (cx[c], cy[w]) for w in ("base", main) for c in ("base", "chat")}
    nmax = max(math.exp(v) for v in cell.values())
    rad = {k: 0.045 + 0.07 * math.sqrt(math.exp(v) / nmax) for k, v in cell.items()}
    ax.add_patch(FancyBboxPatch((0.0, 0.10), XW, ytop - 0.10 - 0.005, boxstyle="round,pad=0,rounding_size=0.045",
                                facecolor=V.PANEL, edgecolor="none", zorder=0, gid="decor"))
    for k, (x, y) in pos.items():
        col = V.STAGE["base"] if k[0] == "base" else V.STAGE[V.stage_key(main)]
        ax.add_patch(Circle((x, y), rad[k], facecolor=col, edgecolor="white", lw=1.2, zorder=3))
        ax.text(x, y, _neff(cell[k]), ha="center", va="center", fontsize=V.FS_LABEL, fontweight="semibold",
                color=V.INK if k[0] == "base" else "white", zorder=4, gid="inside")

    pt_per_unit = wa / XW * 72.0          # equal aspect: one data unit is this many points in x and in y
    ARROW_LW, ARROW_GAP_PT, RING_PT = 1.15, 2.6, 0.6     # RING_PT: inner half of the white circle outline

    def arrow(a, b, color):
        # Anchored at the two centres and shrunk by each circle's visible radius plus the same gap, so the tail and
        # the tip stop equally far from their circles; the head has a round join, whose overshoot (half the line
        # width) is added to the tip's shrink.
        ax.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle="-|>,head_length=3.2,head_width=1.8", color=color,
                                     lw=ARROW_LW, joinstyle="round", capstyle="butt", zorder=2,
                                     shrinkA=rad[a] * pt_per_unit - RING_PT + ARROW_GAP_PT,
                                     shrinkB=rad[b] * pt_per_unit - RING_PT + ARROW_GAP_PT + ARROW_LW / 2,
                                     gid=f"arrow:{a[0]}/{a[1]}->{b[0]}/{b[1]}"))

    for w, sgn, va in (("base", 1, "bottom"), (main, -1, "top")):
        arrow((w, "base"), (w, "chat"), V.MECH["context"])
        xa = (cx["base"] + rad[(w, "base")] + cx["chat"] - rad[(w, "chat")]) / 2
        ax.text(xa, cy[w] + sgn * 0.05, _delta(cell[(w, "base")] - cell[(w, "chat")]), ha="center", va=va,
                fontsize=V.FS_TEXT, color=V.INK2)
    for c, sgn, ha in (("base", -1, "right"), ("chat", 1, "left")):
        arrow(("base", c), (main, c), V.MECH["weights"])
        ya = (cy["base"] - rad[("base", c)] + cy[main] + rad[(main, c)]) / 2
        ax.text(cx[c] + sgn * 0.045, ya, _delta(cell[("base", c)] - cell[(main, c)]), ha=ha, va="center",
                fontsize=V.FS_TEXT, color=V.INK2)
    cue = summary.get("aligned_context") == "chat_cue"        # the answer-cue variant of the chat format
    for c, lab in (("base", "completion\nformat"), ("chat", "chat with\nanswer cue" if cue else "chat\nformat")):
        ax.text(cx[c], ytop - 0.05, lab, ha="center", va="top", fontsize=V.FS_TEXT, color=V.INK,
                fontweight="medium", linespacing=0.95)
    for w, lab in (("base", "Base"), (main, post_lab)):
        ax.text(0.08, cy[w], lab, ha="center", va="center", rotation=90, fontsize=V.FS_TEXT, color=V.INK,
                fontweight="medium")
    ax.text(XW / 2, 0.075, "number: effective answers $N_1$\narrow: change in $\\log N_1$",
            ha="center", va="top", fontsize=V.FS_TEXT, color=V.INK2, linespacing=1.1)

    # ---------------- b: Shapley split per checkpoint
    pb = [0.352, 0.175, 0.315, 0.60]
    ax = fig.add_axes(pb)
    posts = _line_posts(summary, fam, {d["post"] for d in summary["decomposition"] if d["family"] == fam})
    rows, labels, ypos = [], [], []
    y = 0.0
    for t in (2, 1):
        added = False
        for k in posts:
            d = _dec(summary, fam, k, t)
            if d is None:
                continue
            rows.append((t, k, d)); ypos.append(y); labels.append(V.STAGE_LABEL[V.stage_key(k)])
            y -= 1.0; added = True
        if added:
            y -= 0.7
    h = 0.64
    xmax = 0.0; xmin = 0.0
    for (t, k, d), yy in zip(rows, ypos):
        G = d["G"]["est"]; c = d["context_share"]["est"] * G; w = d["weight_share"]["est"] * G
        # diverging stack: positive parts stack rightwards from 0, negative parts leftwards from 0, so a negative
        # component is never hidden under a positive one
        pos_left, neg_left = 0.0, 0.0
        for val, col in ((c, V.MECH["context"]), (w, V.MECH["weights"])):
            if val >= 0:
                ax.barh(yy, val, height=h, left=pos_left, color=col, edgecolor="white", lw=0.8, zorder=3)
                pos_left += val
            else:
                ax.barh(yy, val, height=h, left=neg_left, color=col, edgecolor="white", lw=0.8, zorder=3)
                neg_left += val
        ax.plot([d["G"]["lo"], d["G"]["hi"]], [yy, yy], color=V.INK, lw=0.9, zorder=5, solid_capstyle="butt")
        for xx in (d["G"]["lo"], d["G"]["hi"]):
            ax.plot([xx, xx], [yy - 0.17, yy + 0.17], color=V.INK, lw=0.9, zorder=5)
        ax.plot([G], [yy], marker="D", ms=3.8, color="white", mec=V.INK, mew=0.9, zorder=6, linestyle="none")
        glo, ghi = min(d["G"]["lo"], d["G"]["hi"]), max(d["G"]["lo"], d["G"]["hi"])
        xmax = max(xmax, ghi, pos_left); xmin = min(xmin, neg_left, glo)
    def _pos_sum(d):
        G = d["G"]["est"]
        return sum(max(0.0, s * G) for s in (d["context_share"]["est"], d["weight_share"]["est"]))
    right_ends = [max(d["G"]["hi"], d["G"]["lo"], d["G"]["est"], _pos_sum(d), 0.0) for t, k, d in rows]
    xmin = min([xmin] + [min(d["G"]["lo"], d["G"]["hi"]) for t, k, d in rows])
    xmax = max([xmax] + right_ends)
    span = max(xmax - xmin, 1e-6)
    for (t, k, d), yy, re in zip(rows, ypos, right_ends):
        # a share of a gap whose interval includes zero is undefined; say so instead of printing a ratio
        g_lo, g_hi = min(d["G"]["lo"], d["G"]["hi"]), max(d["G"]["lo"], d["G"]["hi"])
        lab = ("no significant gap" if g_lo <= 0.0 <= g_hi
               else f"{100 * d['context_share']['est']:.0f}% format".replace("-", "−"))
        ax.text(re + 0.035 * span, yy, lab, ha="left", va="center", fontsize=V.FS_TEXT, color=V.INK2,
                style="italic" if g_lo <= 0.0 <= g_hi else "normal")
    ax.set_yticks(ypos, labels)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=V.FS_TEXT, labelcolor=V.INK)
    for tl, (t, k, d) in zip(ax.get_yticklabels(), rows):
        tl.set_fontweight("semibold" if V.stage_key(k) == "final" else "regular")
    ax.set_xlim(xmin - 0.04 * span, xmax + 0.5 * span)
    ax.set_ylim(min(ypos) - 0.6, max(ypos) + 0.6)
    V.soften(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=V.INK3, lw=0.6, zorder=2)
    ax.set_xlabel("gap $G = \\log N_1^{\\,\\mathrm{base}} - \\log N_1^{\\,\\mathrm{post}}$ (nats)")
    trans = ax.get_yaxis_transform()
    for t in (2, 1):
        ys = [yy for (tt, k, d), yy in zip(rows, ypos) if tt == t]
        if not ys:
            continue
        ax.plot([-0.215, -0.215], [min(ys) - 0.32, max(ys) + 0.32], transform=trans, color=V.INK3, lw=0.6,
                clip_on=False, gid="decor")
        ax.text(-0.25, (min(ys) + max(ys)) / 2, TASKS_SHORT[t], transform=trans, rotation=90, ha="center",
                va="center", fontsize=V.FS_TEXT, color=V.INK2)
    xl = pb[0] - 0.255 * pb[2]
    V.legend_grid(fig, xl, 0.885, [[("patch", "format (chat with cue)" if summary.get("aligned_context") == "chat_cue" else "format (chat template)", dict(facecolor=V.MECH["context"], lw=0)),
                                    ("patch", "weights (post-training)", dict(facecolor=V.MECH["weights"], lw=0))],
                                   [("marker", "total gap $G$ with 95% CI",
                                     dict(marker="D", ms=3.8, color="white", mec=V.INK, mew=0.9))]], row_step=0.05)

    # ---------------- c: trajectory
    pc = [0.773, 0.175, 0.19, 0.60]
    ax = fig.add_axes(pc)
    chain = ["base"] + [k for k in posts if V.stage_key(k) != "rlzero"]
    rl = [k for k in posts if V.stage_key(k) == "rlzero"]
    xs = list(range(len(chain)))
    xr = len(chain) + 0.25
    ends, allv = [], []
    for t, mk, ls, dx in ((2, "o", "-", -0.13), (1, "s", (0, (3, 1.6)), 0.13)):
        vals = [_get(summary["model_means"], family=fam, model=k, context="base" if k == "base" else "chat", tier=t)
                for k in chain]
        if any(v is None for v in vals):
            continue
        vals = [v["logN1"] for v in vals]
        est = np.exp([v["est"] for v in vals]); lo = np.exp([v["lo"] for v in vals]); hi = np.exp([v["hi"] for v in vals])
        allv += list(lo) + list(hi)
        xo = [x + dx for x in xs]
        ax.plot(xo, est, color=V.INK3, lw=1.0, ls=ls, zorder=2)
        for x, e, l, u, k in zip(xo, est, lo, hi, chain):
            ax.plot([x, x], [l, u], color=V.stage_color(k), lw=1.6, zorder=3, solid_capstyle="butt")
            ax.plot([x], [e], marker=mk, ms=5.0, color=V.stage_color(k), mec="white", mew=0.8, zorder=4)
        ends.append((t, mk, ls))
        if rl:
            m = _get(summary["model_means"], family=fam, model=rl[0], context="chat", tier=t)
            if m:
                e = math.exp(m["logN1"]["est"])
                allv += [math.exp(m["logN1"]["lo"]), math.exp(m["logN1"]["hi"])]
                ax.plot([xr + dx, xr + dx], [math.exp(m["logN1"]["lo"]), math.exp(m["logN1"]["hi"])], color=V.RLZERO,
                        lw=1.6, zorder=3, solid_capstyle="butt")
                ax.plot([xr + dx], [e], marker=mk, ms=5.0, color=V.RLZERO, mec="white", mew=0.8, zorder=4)
    if rl:
        # RL-Zero is trained from Base, not after Final: a separator marks it as a branch. (A connector from Base would
        # cross the SFT, DPO and Final intervals, which the separator avoids.)
        ax.axvline((xs[-1] + xr) / 2, color=V.INK3, lw=0.6, ls=(0, (1, 1.6)), zorder=1)
    ax.set_yscale("log"); _log_ticks(ax, "y", (1, 2, 4, 8, 16))
    ax.set_ylim(max(0.85, min(allv) * 0.8), max(allv) * 1.3)
    ticks = xs + ([xr] if rl else [])
    ax.set_xticks(ticks, [V.STAGE_LABEL[V.stage_key(k)] for k in chain] + (["RL-Zero"] if rl else []))
    ax.tick_params(axis="x", labelsize=V.FS_TEXT, labelcolor=V.INK)
    for tl in ax.get_xticklabels():
        tl.set_rotation(0)
    ax.set_xlim(-0.4, max(ticks) + 0.45)
    ax.set_ylabel("effective answers $N_1$")
    rows_c = [[("line", TASKS_SHORT[t], dict(color=V.INK3, lw=1.0, ls=ls, marker=mk, ms=4.2, mfc=V.INK3, mec="white",
                                           mew=0.6)) for t, mk, ls in ends]]
    if rl:
        rows_c.append([("vline", "RL-Zero: trained from Base", dict(color=V.INK3, lw=0.6, ls=(0, (1, 1.6))))])
    V.legend_grid(fig, pc[0] - 0.36 / FW, 0.885, rows_c, row_step=0.05, handle_pt=15)

    V.fig_title(fig, ax=fig.axes[0], letter="a", title=f"2×2 design · {TASKS_SHORT[tier]} tasks", dx_in=0.02)
    V.fig_title(fig, ax=fig.axes[1], letter="b", title="Shapley split of the gap", dx_in=-0.255 * pb[2] * FW)
    V.fig_title(fig, ax=fig.axes[2], letter="c", title="Along the pipeline", dx_in=-0.36)
    return V.save(fig, out / f"fig_decomposition_{fam}")


# ================================================================================================ figure 2
LENS_MIN_GAP = 0.1  # nats; below this the output gap is treated as absent
GAP_FILL = V.tint(V.STAGE["sft"], 0.84)   # gap between two blue model lines


def fig_lens(summary, fam, out: Path):
    plt = V.setup()
    main = _main_post(summary, fam)
    L = [l for l in summary["lens"] if l["family"] == fam]
    if not L or main is None:
        return []
    tiers = sorted({l["tier"] for l in L}, reverse=True)
    FW, FH = V.TEXT_W, 2.35
    fig = plt.figure(figsize=(FW, FH))
    n = len(tiers) + 1
    left, right, gap = 0.072, 0.988, 0.075
    w = (right - left - gap * (n - 1)) / n
    axes = [fig.add_axes([left + i * (w + gap), 0.17, w, 0.60]) for i in range(n)]
    pl = V.STAGE_LABEL[V.stage_key(main)]
    series = [("base", "base", "Base, completion format", "-"), ("base", "chat", "Base, chat format", (0, (3, 1.6))),
              (main, "chat", f"{pl}, chat format", "-"), (main, "base", f"{pl}, completion format", (0, (3, 1.6)))]
    for j, tier in enumerate(tiers):
        ax = axes[j]
        prof = {}
        for m, c, lab, ls in series:
            l = _get(L, model=m, context=c, tier=tier)
            if l is None:
                continue
            y = np.exp(l["log_n1"]); x = np.linspace(0, 1, len(y))
            prof[(m, c)] = (x, y)
            ax.plot(x, y, color=V.stage_color(m), lw=1.5 if ls == "-" else 1.1, ls=ls, zorder=3)
        ys = np.concatenate([v[1] for v in prof.values()])
        top = ys.max() * 3.2
        if ("base", "base") in prof and (main, "chat") in prof:
            x, yb = prof[("base", "base")]; _, yp = prof[(main, "chat")]
            ax.fill_between(x, yp, yb, where=yb >= yp, color=GAP_FILL, lw=0, zorder=1,
                            interpolate=True)
            d = np.log(yb) - np.log(yp)
            if d[-1] >= LENS_MIN_GAP:
                # depth from which the gap stays at or above half of its output value (robust to lens noise)
                below = np.where(d < 0.5 * d[-1])[0]
                k = int(below[-1] + 1) if len(below) else 0
                ax.axvline(x[k], color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=2)
                txt = f"gap stays above half\nfrom depth {x[k]:.2f}"
                if x[k] >= 0.5:
                    ax.text(x[k] - 0.025, 0.965, txt, transform=ax.get_xaxis_transform(), ha="right", va="top",
                            fontsize=V.FS_TEXT, color=V.INK2, linespacing=1.05)
                else:
                    ax.text(x[k] + 0.025, 0.965, txt, transform=ax.get_xaxis_transform(), ha="left", va="top",
                            fontsize=V.FS_TEXT, color=V.INK2, linespacing=1.05)
            else:
                ax.text(0.975, 0.965, "no gap at the output", transform=ax.transAxes, ha="right", va="top",
                        fontsize=V.FS_TEXT, color=V.INK2, style="italic")
        ax.set_yscale("log"); _log_ticks(ax, "y")
        ax.set_ylim(max(0.8, ys.min() * 0.8), top)
        ax.set_xlim(0, 1)
        ax.set_xlabel("relative depth (layer / last layer)")
        if j == 0:
            ax.set_ylabel("$N_1$ over valid first tokens")
    ax = axes[-1]
    vm_tier = tiers[0]
    for m, c, lab, ls in series:
        l = _get(L, model=m, context=c, tier=vm_tier)
        if l is None:
            continue
        y = np.asarray(l["valid_mass"]); x = np.linspace(0, 1, len(y))
        ax.plot(x, y, color=V.stage_color(m), lw=1.5 if ls == "-" else 1.1, ls=ls, zorder=3)
    ax.set_ylim(0, 1.04); ax.set_xlim(0, 1)
    ax.set_xlabel("relative depth (layer / last layer)")
    ax.set_ylabel("valid first-token mass")
    items = [("line", lab, dict(color=V.stage_color(m), lw=1.5 if ls == "-" else 1.1, ls=ls)) for m, c, lab, ls in series]
    items.append(("patch", "gap, each in its own format", dict(facecolor=GAP_FILL, lw=0)))
    V.legend_row(fig, 0.5, 0.87, items, ha="center", gap_pt=8, handle_pt=12)
    for j, tier in enumerate(tiers):
        V.fig_title(fig, axes[j], "abc"[j], TASKS_SHORT[tier].capitalize() + " tasks",
                    dx_in=-0.32 if j == 0 else -0.25)
    V.fig_title(fig, axes[-1], "abc"[len(tiers)], f"Valid mass ({TASKS_SHORT[vm_tier]} tasks)", dx_in=-0.3)
    return V.save(fig, out / f"fig_lens_{fam}")


# ================================================================================================ figure 3
def fig_patching(summary, p, out: Path, alpha=0.01, tol=0.02):
    """Patching screen. Phase 0 (no cross-task donor): controls = same-task shuffle and random direction, significance
    = pre-registered C3 (Holm over layers vs both controls). Main study (cross-task donor present, amendment A4):
    controls = random direction and a donor from another task; the same-task shuffled donor is drawn as its own line
    (under A4 it is a donor of the same task, not a control); significance row = A4 criterion (Holm p vs both
    controls, recovery at least 50%, valid-mass change within the tolerance)."""
    plt = V.setup()
    layers = p["layers"]
    n = len(layers)
    x = np.array([pl["layer"] for pl in layers])
    a4 = "cross_task_recovery" in layers[0]
    # geometry in inches (phase-0 layout: 3.25 in tall, three legend rows); A4 adds one legend row on top
    FW, FH = V.COL_W, (3.43 if a4 else 3.25)
    fig = plt.figure(figsize=(FW, FH))
    s_ = 3.25 / FH
    top_legend = 1 - (1 - 0.906) * s_
    L0, W0 = 0.215, 0.765
    ax = fig.add_axes([L0, 0.3707 * s_, W0, 0.4035 * s_])
    axr = fig.add_axes([L0, 0.3238 * s_, W0, 0.0328 * s_], sharex=ax)
    axv = fig.add_axes([L0, 0.1173 * s_, W0, 0.1783 * s_], sharex=ax)
    col = V.MECH["components"]
    if a4:
        ctrl = np.array([[pl.get("random_recovery", np.nan), pl.get("cross_task_recovery", np.nan)] for pl in layers])
        ctrl_styles = [(V.CONTROL["random"], (0, (2, 1.2))), (V.INK2, (0, (4, 1.2, 1, 1.2)))]
    else:
        ctrl = np.array([[pl.get("shuffle_recovery", np.nan), pl.get("random_recovery", np.nan)] for pl in layers])
        ctrl_styles = [(V.CONTROL["shuffle"], "-"), (V.CONTROL["random"], (0, (2, 1.2)))]
    ax.fill_between(x, np.nanmin(ctrl, 1), np.nanmax(ctrl, 1), color=V.tint(V.CONTROL["random"], 0.8), lw=0, zorder=1)
    # thin control lines above the main curve (zorder 6): where a control coincides with the main curve, it shows
    # as a thin line running along it instead of disappearing underneath
    for k, (c_, ls_) in enumerate(ctrl_styles):
        ax.plot(x, ctrl[:, k], color=c_, lw=0.8, ls=ls_, zorder=6)
    if a4:
        ax.plot(x, [pl["shuffle_recovery"] for pl in layers], color=V.CONTROL["shuffle"], lw=0.8, zorder=6)
    has_all = "all_recovery" in layers[0]
    if has_all:
        ax.plot(x, [pl["all_recovery"] for pl in layers], color=V.tint(col, 0.45), lw=1.2, ls=(0, (3, 1.4)), zorder=3)
    ax.plot(x, [pl["last_recovery"] for pl in layers], color=col, lw=1.6, zorder=4, marker="o", ms=2.6,
            mec="white", mew=0.4)
    ax.axhline(0.5, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    ax.axhline(0, color=V.INK3, lw=0.6, zorder=1)
    allv = np.array([[pl["last_recovery"], pl.get("all_recovery", np.nan), pl.get("shuffle_recovery", np.nan)]
                     for pl in layers], float)
    vals = np.concatenate([allv.ravel(), ctrl.ravel()])
    vals = vals[np.isfinite(vals)]
    ymax = max(1.0, vals.max() + 0.08)
    ymin = min(-0.12, vals.min() - 0.08)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-0.6, n - 0.4)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    ax.set_ylabel("fraction of gap recovered")
    ax.tick_params(axis="x", labelbottom=False)
    if a4:
        sig = np.array([pl.get("p_holm_a4", 1) < alpha and pl["last_recovery"] >= 0.5
                        and pl["last_d_valid_mass"] >= -tol for pl in layers])
        row_label = "passes A4"
    else:
        sig = np.array([pl.get("p_holm", 1) < alpha and pl["last_recovery"] > 0 for pl in layers])
        row_label = f"Holm $p<{alpha:g}$"
    axr.scatter(x[sig], np.zeros(sig.sum()), marker="s", s=8, color=col, linewidths=0, zorder=3)
    axr.scatter(x[~sig], np.zeros((~sig).sum()), marker="s", s=8, facecolors="white", edgecolors=V.INK3,
                linewidths=0.5, zorder=3)
    axr.set_ylim(-1, 1); axr.axis("off")
    axr.text(-0.02, 0.5, row_label, transform=axr.transAxes, ha="right", va="center", fontsize=V.FS_TEXT,
             color=V.INK2)
    axv.axhspan(-tol, tol, color=V.tint(V.INK3, 0.86), lw=0, zorder=0)
    axv.axhline(0, color=V.INK3, lw=0.6)
    axv.plot(x, [pl["last_d_valid_mass"] for pl in layers], color=col, lw=1.2, zorder=3)
    dv = [pl["last_d_valid_mass"] for pl in layers if np.isfinite(pl["last_d_valid_mass"])]
    vmx = max(0.045, max((abs(v) for v in dv), default=0) * 1.15)
    axv.set_ylim(-vmx, vmx)
    from matplotlib.ticker import FixedLocator, FuncFormatter
    # ticks scale with the range: +-2 pt (the tolerance) for small changes, otherwise round steps
    if vmx <= 0.06:
        ticks = [-0.02, 0, 0.02]
    else:
        step = next(s for s in (0.05, 0.1, 0.2, 0.25, 0.5) if vmx / s <= 2.2)
        k = int(vmx // step)
        ticks = [i * step for i in range(-k, k + 1)]
    axv.yaxis.set_major_locator(FixedLocator(ticks))
    axv.yaxis.set_major_formatter(FuncFormatter(lambda v, _: (f"{100 * v:+.0f} pt".replace("-", "−"))
                                                if abs(v) > 1e-12 else "0"))
    axv.set_ylabel("Δ valid mass")
    axv.set_xlabel("patched layer (base residual into post)")
    for ax_, letter in ((ax, "a"), (axv, "b")):
        ax_.text(0.018, 0.965, letter, transform=ax_.transAxes, ha="left", va="top", fontsize=V.FS_TITLE,
                 fontweight="bold", color=V.INK, zorder=9)
    V.soften(axv)
    if a4:
        # the other-task donor removes most of the valid mass: report its range instead of rescaling the panel
        cd = np.array([pl.get("cross_task_d_valid_mass", np.nan) for pl in layers], float)
        off = np.where(np.isfinite(cd) & (cd < -vmx))[0]
        if len(off):
            first = int(x[off[0]])
            txt = (f"other-task donor, layer {first} on: "
                   f"{100 * np.nanmax(cd[off[0]:]):+.0f} to {100 * np.nanmin(cd[off[0]:]):+.0f} pt").replace("-", "−")
            cands = [(0.02, 0.04, "left", "bottom", axv.transAxes), (0.02, 0.96, "left", "top", axv.transAxes)]
            V.place_best(axv, txt, cands, fontsize=V.FS_TEXT, color=V.INK2)
    fig.text(0.02, 0.985, "Activation patching", ha="left", va="top", fontsize=V.FS_TITLE, fontweight="medium",
             color=V.INK)
    fig.text(0.98, 0.985, f"{_family_title(p['family'])} {V.STAGE_LABEL[V.stage_key(p['post'])]} · n = {p['n_prompts']}",
             ha="right", va="top", fontsize=V.FS_LABEL, color=V.INK2)
    if a4:
        rows = [
            [("line", "last position", dict(color=col, lw=1.6, marker="o", ms=2.6, mec="white", mew=0.4)),
             ("line", "all positions", dict(color=V.tint(col, 0.45), lw=1.2, ls=(0, (3, 1.4))))],
            [("line", "other prompt, same task", dict(color=V.CONTROL["shuffle"], lw=0.8)),
             ("line", "random direction", dict(color=V.CONTROL["random"], lw=0.8, ls=(0, (2, 1.2))))],
            [("line", "other task (control)", dict(color=V.INK2, lw=0.8, ls=(0, (4, 1.2, 1, 1.2)))),
             ("line", "50% criterion", dict(color=V.INK3, lw=0.7, ls=(0, (1, 1.5))))],
            [("patch", "range of the two controls", dict(facecolor=V.tint(V.CONTROL["random"], 0.8), lw=0))]]
        V.legend_grid(fig, 0.02, top_legend, rows, row_step=0.04 * s_)
    else:
        V.legend_grid(fig, 0.02, 0.906, [
            [("line", "last position", dict(color=col, lw=1.6, marker="o", ms=2.6, mec="white", mew=0.4)),
             ("line", "all positions", dict(color=V.tint(col, 0.45), lw=1.2, ls=(0, (3, 1.4))))],
            [("line", "shuffled prompt, same task", dict(color=V.CONTROL["shuffle"], lw=0.8)),
             ("line", "random direction", dict(color=V.CONTROL["random"], lw=0.8, ls=(0, (2, 1.2))))],
            [("patch", "control range", dict(facecolor=V.tint(V.CONTROL["random"], 0.8), lw=0)),
             ("line", "50% criterion", dict(color=V.INK3, lw=0.7, ls=(0, (1, 1.5))))]], row_step=0.04)
    return V.save(fig, out / f"fig_patching_{p['family']}_{p['post']}_{p['context']}")


# ================================================================================================ figure 4
def fig_temperature(summary, fam, out: Path, tol=0.02):
    plt = V.setup()
    from matplotlib import transforms
    main = _main_post(summary, fam)
    T = [t for t in summary["temperature"] if t["family"] == fam and t["post"] == main and "curve" in t]
    if not T:
        return []
    FW, FH = V.COL_W, 3.1
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0.165, 0.39, 0.80, 0.39])
    axv = fig.add_axes([0.165, 0.125, 0.80, 0.21], sharex=ax)
    t = sorted(T, key=lambda d: -d["tier"])[0]
    c = t["curve"]
    Ts = np.array(c["T"]); y = np.exp(c["log_n1"]); lo = np.exp(c["log_n1_lo"]); hi = np.exp(c["log_n1_hi"])
    vm = np.array(c["valid_mass"])
    j1 = int(np.argmin(np.abs(Ts - 1.0)))
    feas = vm >= vm[j1] - tol
    post_col = V.stage_color(main)
    hatch = dict(facecolor=V.tint(V.INK3, 0.86), edgecolor=V.tint(V.INK3, 0.5), hatch="////", lw=0)
    infe = [i for i in range(len(Ts)) if not feas[i] and Ts[i] > 1]
    if infe:
        x0 = math.sqrt(Ts[infe[0] - 1] * Ts[infe[0]])
        for a in (ax, axv):
            a.axvspan(x0, Ts[-1] * 1.3, zorder=0, gid="decor", **hatch)
    ax.fill_between(Ts, lo, hi, color=V.tint(post_col, 0.8), lw=0, zorder=1)
    ax.plot(Ts, y, color=post_col, lw=1.5, zorder=3, marker="o", ms=2.6, mec="white", mew=0.4)
    yb = math.exp(c["base_log_n1"])
    ax.axhline(yb, color=V.STAGE["base"], lw=1.5, zorder=2)
    best = max([i for i in range(len(Ts)) if feas[i]], key=lambda i: y[i])
    xb = Ts[best]
    if c["base_log_n1"] > math.log(y[j1]):      # draw the recovered / unexplained bar only when a gap exists
        ax.plot([xb, xb], [y[j1], y[best]], color=V.MECH["readout"], lw=2.2, zorder=4, solid_capstyle="butt")
        ax.plot([xb, xb], [y[best], yb], color=V.MECH["weights"], lw=1.2, ls=(0, (2, 1.2)), zorder=4)
    ax.plot([xb], [y[best]], marker="*", ms=9, color=V.MECH["readout"], mec="white", mew=0.6, zorder=5)
    rf = t["recovery_fraction"]
    gap0 = c["base_log_n1"] - math.log(y[j1])
    pct = lambda v: f"{round(100 * v) + 0:.0f}%"
    unexpl = (f"{pct(1 - rf['est'])} of the gap\nnot explained\nby temperature" if gap0 > 0
              else "no collapse gap\nat $T = 1$")
    ym = math.sqrt(yb * y[best])
    tD = ax.transData
    ann_cands = [(xb, ym, "right", "center", V.offset(tD, fig, dx_pt=-4)),
                 (xb, ym, "left", "center", V.offset(tD, fig, dx_pt=4)),
                 (xb, max(yb, y[best]), "right", "bottom", V.offset(tD, fig, dx_pt=-4, dy_pt=3)),
                 (xb, max(yb, y[best]), "left", "bottom", V.offset(tD, fig, dx_pt=4, dy_pt=3)),
                 (xb, min(yb, y[best]), "right", "top", V.offset(tD, fig, dx_pt=-4, dy_pt=-3)),
                 (xb, min(yb, y[best]), "left", "top", V.offset(tD, fig, dx_pt=4, dy_pt=-3)),
                 (0.5, math.sqrt(yb * lo.min()) if yb < lo.min() else math.sqrt(yb * hi.max()), "center", "center",
                  ax.get_yaxis_transform()),
                 (0.03, 0.96, "left", "top", ax.transAxes), (0.97, 0.96, "right", "top", ax.transAxes),
                 (0.03, 0.04, "left", "bottom", ax.transAxes), (0.97, 0.04, "right", "bottom", ax.transAxes)]
    # fallback: a 3x3 grid over the plot area
    ann_cands += [(x, y, ha, va, ax.transAxes) for y, va in ((0.96, "top"), (0.5, "center"), (0.04, "bottom"))
                  for x, ha in ((0.03, "left"), (0.5, "center"), (0.97, "right"))]
    ax.set_xscale("log", base=2)
    xt = [v for v in (0.25, 0.5, 1, 2, 4, 8) if Ts.min() <= v <= Ts.max()]
    _log_ticks(ax, "x", xt); _log_ticks(axv, "x", xt)
    ax.set_yscale("log"); _log_ticks(ax, "y")
    ax.set_xlim(Ts.min() / 1.18, Ts.max() * 1.18)
    lo_v = max(0.5, min(lo.min(), y[j1], yb) * 0.8)
    hi_v = max(hi.max(), yb)
    ax.set_ylim(lo_v, hi_v * max(1.5, (hi_v / lo_v) ** 0.35))     # headroom grows with the range: room for notes
    ax.tick_params(axis="x", labelbottom=False)
    ax.set_ylabel("first-token $N_1$")
    axv.fill_between(Ts, c["valid_mass_lo"], c["valid_mass_hi"], color=V.tint(post_col, 0.8), lw=0, zorder=1)
    axv.plot(Ts, vm, color=post_col, lw=1.3, zorder=3)
    axv.axhline(vm[j1] - tol, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    axv.set_ylim(0, 1.0)
    axv.set_ylabel("valid mass")
    axv.set_xlabel("readout temperature $T$ (log scale)")
    V.soften(axv)
    for ax_, letter, y_ in ((ax, "a", 0.965), (axv, "b", 0.78)):    # b sits below the valid-mass band
        ax_.text(0.018, y_, letter, transform=ax_.transAxes, ha="left", va="top", fontsize=V.FS_TITLE,
                 fontweight="bold", color=V.INK, zorder=9)
    # If every candidate collides (wide bands, a flat curve on the base line), add headroom above the data and retry:
    # the upper corners of the plot area then become free. Never shorten the text instead.
    for _ in range(6):
        ann = V.place_best(ax, unexpl, ann_cands, fontsize=V.FS_TEXT, color=V.INK, linespacing=1.05)
        if ann._p0_issues == 0:
            break
        ann.remove()
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 * (y1 / y0) ** 0.45)
    else:
        V.place_best(ax, unexpl, ann_cands, fontsize=V.FS_TEXT, color=V.INK, linespacing=1.05)
    fig.text(0.02, 0.985, "Temperature oracle", ha="left", va="top", fontsize=V.FS_TITLE, fontweight="medium",
             color=V.INK)
    fig.text(0.98, 0.985, f"{_family_title(fam)} {V.STAGE_LABEL[V.stage_key(main)]} · {TASKS_SHORT[t['tier']]} tasks", ha="right",
             va="top", fontsize=V.FS_LABEL, color=V.INK2)
    rec_txt = f"recovers {pct(rf['est'])}" if gap0 > 0 else "no gap to recover"
    V.legend_grid(fig, 0.02, 0.9, [
        [("line", "Base, completion format", dict(color=V.STAGE["base"], lw=1.5)),
         ("line", f"{V.STAGE_LABEL[V.stage_key(main)]} at temperature $T$",
          dict(color=post_col, lw=1.5, marker="o", ms=2.6, mec="white", mew=0.4))],
        [("patch", "valid mass lost", hatch),
         ("line", "tolerance (−2 pt from $T = 1$)", dict(color=V.INK3, lw=0.7, ls=(0, (1, 1.5))))],
        [("marker", f"best feasible $T$ = {xb:g} ({rec_txt})",
          dict(marker="*", ms=8, color=V.MECH["readout"], mec="white", mew=0.5))]], row_step=0.0425)
    return V.save(fig, out / f"fig_temperature_{fam}")


# ================================================================================================ figure 5
def fig_affine(summary, fam, out: Path):
    plt = V.setup()
    from matplotlib.colors import LinearSegmentedColormap
    main = _main_post(summary, fam)
    P = [p for p in summary.get("h1a_points", []) if p["family"] == fam and p["post"] == main]
    H = [h for h in summary["h1a"] if h["family"] == fam and h["base_context"] == "base"]
    if not P or not H:
        return []
    tiers = sorted({p["tier"] for p in P}, reverse=True)
    FW, FH = V.TEXT_W, 2.45
    fig = plt.figure(figsize=(FW, FH))
    AH, AB = 0.60, 0.16
    side = AH * FH
    wfrac = side / FW
    axs = [fig.add_axes([0.075 + j * (wfrac + 0.062), AB, wfrac, AH]) for j in range(len(tiers))]
    cx0 = 0.075 + len(tiers) * (wfrac + 0.062) - 0.045
    cax = fig.add_axes([cx0, AB, 0.011, AH])
    axc = fig.add_axes([0.765, AB, 0.22, AH])
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    lim = min(9.0, max(max(abs(p["x"]), abs(p["y"])) for p in P))
    hb = None
    pl = V.STAGE_LABEL[V.stage_key(main)]
    for j, tier in enumerate(tiers):
        ax = axs[j]
        xs = np.array([p["x"] for p in P if p["tier"] == tier]); ys = np.array([p["y"] for p in P if p["tier"] == tier])
        hb = ax.hexbin(xs, ys, gridsize=24, extent=(-lim, lim, -lim, lim), cmap=cmap, mincnt=1, linewidths=0.2,
                       edgecolors="white", zorder=2)
        h = _get(H, post=main, tier=tier)
        g = h["gamma"]["est"] if h else np.polyfit(xs, ys, 1)[0]
        xx = np.array([-lim, lim])
        ax.plot(xx, xx, color=V.INK3, lw=0.8, ls=(0, (1, 1.5)), zorder=3)
        xe = lim / max(1.0, abs(g)) if np.isfinite(g) else lim      # draw the fit only inside the square
        ax.plot([-xe, xe], [-g * xe, g * xe], color=V.MECH["readout"], lw=1.6, zorder=4)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        from matplotlib.ticker import MultipleLocator
        step = 5 if lim > 6 else 2 if lim > 2.5 else 1
        ax.xaxis.set_major_locator(MultipleLocator(step)); ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.grid(False)
        ax.set_xlabel("base log-prob (centered)")
        if j == 0:
            ax.set_ylabel(f"{pl} log-prob (centered)")
        if h:
            # a steep fit can pass through the upper-left corner: take the first clean corner
            # the interval goes on its own line so that the label stays narrow next to steep fits
            g_ = h["gamma"]
            V.place_best(ax, f"$\\gamma$ = {g_['est']:.2f}\n[{g_['lo']:.2f}, {g_['hi']:.2f}]\n$R^2$ = {h['r2']['est']:.2f}",
                         [(0.05, 0.96, "left", "top", ax.transAxes), (0.95, 0.04, "right", "bottom", ax.transAxes),
                          (0.05, 0.04, "left", "bottom", ax.transAxes), (0.95, 0.96, "right", "top", ax.transAxes)],
                         fontsize=V.FS_TEXT, color=V.INK, linespacing=1.15)
    cb = fig.colorbar(hb, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=V.FS_TEXT, length=1.5, colors=V.INK3, labelcolor=V.INK2)
    cb.set_label("entities per cell", fontsize=V.FS_LABEL, color=V.INK2, labelpad=2)
    ax = axc
    posts = _line_posts(summary, fam, {h["post"] for h in H})
    for off_, tier, mk in ((-0.14, 2, "o"), (0.14, 1, "s")):
        for i, k in enumerate(posts):
            h = _get(H, post=k, tier=tier)
            if not h:
                continue
            col = V.stage_color(k)
            ax.plot([i + off_] * 2, [h["gamma"]["lo"], h["gamma"]["hi"]], color=col, lw=1.6, solid_capstyle="butt",
                    zorder=3)
            ax.plot([i + off_], [h["gamma"]["est"]], marker=mk, ms=4.6, color=col, mec="white", mew=0.7, zorder=4)
    ax.axhline(1, color=V.INK3, lw=0.8, ls=(0, (1, 1.5)), zorder=1)   # reference under the estimates
    ax.set_xticks(range(len(posts)), [V.STAGE_LABEL[V.stage_key(k)] for k in posts])
    ax.tick_params(axis="x", labelsize=V.FS_TEXT, labelcolor=V.INK)
    ax.set_xlim(-0.5, len(posts) - 0.5)
    glo = min(h["gamma"]["lo"] for h in H); ghi = max(h["gamma"]["hi"] for h in H)
    gspan = max(ghi, 1.0) - min(glo, 1.0)
    ax.set_ylim(min(glo, 1.0) - 0.3 * gspan, max(ghi, 1.0) + 0.12 * gspan)
    ax.set_ylabel("affine slope $\\gamma$")
    from matplotlib import transforms
    V.legend_row(fig, axs[0].get_position().x0 - 0.04, 0.855,
                 [("patch", "entity density", dict(facecolor="#3987e5", lw=0)),
                  ("line", "affine fit, slope $\\gamma$", dict(color=V.MECH["readout"], lw=1.6)),
                  ("line", "$\\gamma = 1$ (no sharpening)", dict(color=V.INK3, lw=0.8, ls=(0, (1, 1.5))))])
    V.legend_grid(fig, axc.get_position().x0 - 0.045, 0.855, [
        [("marker", "knowledge", dict(marker="o", ms=4.4, color=V.INK3, mec="white", mew=0.6)),
         ("marker", "sampling", dict(marker="s", ms=4.2, color=V.INK3, mec="white", mew=0.6)),
         ("vline", "95% CI", dict(color=V.INK3, lw=1.6))],
        [("line", "$\\gamma = 1$ (no sharpening)", dict(color=V.INK3, lw=0.8, ls=(0, (1, 1.5))))]],
        row_step=0.05, handle_pt=8, gap_pt=4)
    for j, tier in enumerate(tiers):
        V.fig_title(fig, axs[j], "abc"[j], TASKS_SHORT[tier].capitalize() + " tasks",
                    dx_in=-0.33 if j == 0 else -0.2)
    V.fig_title(fig, axc, "abc"[len(tiers)], "Sharpening by checkpoint", dx_in=-0.3)
    return V.save(fig, out / f"fig_affine_{fam}")


# ================================================================================================ driver
def _nan(o):
    """null (undefined, e.g. a ratio with a zero gap) -> NaN, so plotting code can treat it numerically."""
    if o is None:
        return float("nan")
    if isinstance(o, dict):
        return {k: (v if k in ("family", "post", "model", "context") else _nan(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [_nan(v) for v in o]
    return o


def render_all(summary, out: Path, families=None):
    summary = _nan(summary)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fams = families or sorted({d["family"] for d in summary["model_means"]})
    report = {}
    for fam in fams:
        report[f"fig_decomposition_{fam}"] = fig_decomposition(summary, fam, out)
        report[f"fig_lens_{fam}"] = fig_lens(summary, fam, out)
        report[f"fig_temperature_{fam}"] = fig_temperature(summary, fam, out)
        report[f"fig_affine_{fam}"] = fig_affine(summary, fam, out)
    for p in summary["patching"]:
        key = f"fig_patching_{p['family']}_{p['post']}_{p['context']}"
        rec = np.array([pl["last_recovery"] for pl in p["layers"]], float)
        if not np.isfinite(rec).any():
            report[key] = []
            report[key + " (skipped)"] = []
            print(f"[figures] {key}: skipped, recovery undefined at every layer (no base-post gap)")
            continue
        report[key] = fig_patching(summary, p, out)
    (out / "figure_audit.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    bad = {k: v for k, v in report.items() if v}
    n_skip = sum(1 for k in report if k.endswith("(skipped)"))
    print(f"[figures] {len(report) - 2 * n_skip} figures rendered, {n_skip} skipped, "
          f"{sum(len(v) for v in report.values())} layout issues")
    for k, v in bad.items():
        for i in v:
            print(f"   {k}: {i}")
    return report


# ----------------------------------------------------------------------------------------- row-level lineage (layer 0)
def _otsu_log(x) -> float:
    """Threshold between the two groups of a bimodal set of positive values (Otsu's method on log10 values)."""
    v = np.sort(np.log10(np.maximum(np.asarray(x, float), 1e-30)))
    best, thr = -1.0, v[len(v) // 2]
    for k in range(1, len(v)):
        a, b = v[:k], v[k:]
        w = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if w > best:
            best, thr = w, (v[k - 1] + v[k]) / 2
    return 10 ** thr


def small_coordinates(M: dict):
    """Rows (coordinates of the query/key space) whose base norm is in the low group of both the layer-0 query and
    key projections. Returns (mask over rows, q threshold, k threshold)."""
    q = np.array(M["model.layers.0.self_attn.q_proj.weight"]["rows"]["base_norm"])
    k = np.array(M["model.layers.0.self_attn.k_proj.weight"]["rows"]["base_norm"])
    tq, tk = _otsu_log(q), _otsu_log(k)
    return (q < tq) & (k < tk), tq, tk


def fig_rows(rows_by_family: dict, out: Path, post: str = "final"):
    """Layer-0 query (top) and key (bottom) projections: every row's base norm against its cosine to the base after
    post-training, one column per model. rows_by_family: family -> rows_<family>.json (scripts/diag_rows.py)."""
    plt = V.setup()
    fams = list(rows_by_family)
    W, H = V.TEXT_W, 2.95
    fig = plt.figure(figsize=(W, H))
    left, right, top, bottom, gx, gy = 0.085, 0.985, 0.845, 0.125, 0.035, 0.085
    pw = (right - left - gx * (len(fams) - 1)) / len(fams)
    ph = (top - bottom - gy) / 2
    col = V.STAGE["final"]
    axes = {}
    for j, fam in enumerate(fams):
        P = rows_by_family[fam]["posts"]
        M = (P.get(post) or P.get("instruct_" + post) or P[list(P)[-1]])["matrices"]
        for i, proj in enumerate(("q", "k")):
            s = M[f"model.layers.0.self_attn.{proj}_proj.weight"]
            ax = fig.add_axes([left + j * (pw + gx), top - (i + 1) * ph - i * gy, pw, ph])
            axes[(i, j)] = ax
            bn, cs = np.array(s["rows"]["base_norm"]), np.array(s["rows"]["cos"])
            ax.scatter(bn, cs, s=1.8, color=col, lw=0, alpha=0.55, rasterized=True, zorder=3)
            ax.set_xscale("log")
            ax.set_xlim(5e-4, 4)
            ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
            ax.set_ylim(-0.12, 1.08)
            ax.set_yticks([0, 0.5, 1])
            V.soften(ax, "y")
            ax.tick_params(labelsize=V.FS_TEXT)
            if j > 0:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("base row norm", fontsize=V.FS_LABEL)
        lab = _family_title(fam) + (" Instruct" if fam == "olmo3_7b" else "")
        fig.text(axes[(0, j)].get_position().x0, top + 0.03, lab, ha="left", va="bottom",
                 fontsize=V.FS_LABEL, color=V.INK, fontweight="medium")
    for i, lab in enumerate(("query", "key")):
        axes[(i, 0)].set_ylabel(f"{lab} rows:\ncosine to base", fontsize=V.FS_LABEL, linespacing=1.1)
    fig.text(0.02, 0.985, "Layer-0 attention projections, final checkpoint against base, one point per row",
             ha="left", va="top", fontsize=V.FS_TITLE, fontweight="medium", color=V.INK)
    return V.save(fig, Path(out) / "fig_rows_layer0.pdf")


# ----------------------------------------------------------------------------------------- dose response
def fig_dose(summary, out: Path, families=None):
    """Weight interpolation base + alpha (post - base): the diversity gap G (top) and the valid mass in the aligned
    context (bottom) against alpha, one column per family, tier 2 and tier 1 as in the decomposition figure."""
    plt = V.setup()
    D = {d["family"]: d for d in summary.get("dose", [])}
    fams = [f for f in (families or list(D)) if f in D]
    if not fams:
        return []
    FW, FH = V.TEXT_W * min(1.0, 0.33 * len(fams)), 3.05
    fig = plt.figure(figsize=(FW, FH))
    left, right, gx = 0.115 * 2 / max(2, len(fams)) + 0.02 * (len(fams) > 2), 0.985, 0.07 * 2 / max(2, len(fams))
    pw = (right - left - gx * (len(fams) - 1)) / len(fams)
    col = V.STAGE["final"]
    styles = {2: dict(marker="o", ls="-", ms=4.2), 1: dict(marker="s", ls=(0, (3, 1.6)), ms=3.8)}
    axes_g, axes_v = [], []
    for j, fam in enumerate(fams):
        x0 = left + j * (pw + gx)
        ag = fig.add_axes([x0, 0.405, pw, 0.335])
        av = fig.add_axes([x0, 0.13, pw, 0.19], sharex=ag)
        axes_g.append(ag); axes_v.append(av)
        curve = D[fam]["curve"]
        for t in (2, 1):
            c = sorted([c for c in curve if c["tier"] == t], key=lambda c: c["alpha"])
            a = np.array([c["alpha"] for c in c])
            g = np.array([c["G"]["est"] for c in c]); lo = np.array([c["G"]["lo"] for c in c])
            hi = np.array([c["G"]["hi"] for c in c]); vm = np.array([c["valid_mass"]["est"] for c in c])
            dx = 0.012 * (1 if t == 1 else -1)
            ag.errorbar(a + dx, g, yerr=[g - lo, hi - g], color=V.tint(col, 0.35), lw=0, elinewidth=0.8, capsize=0,
                        zorder=2)
            ag.plot(a + dx, g, color=col, lw=1.1, mfc=col, mec="white", mew=0.6, zorder=3, **styles[t])
            av.plot(a, vm, color=col, lw=1.1, mfc=col, mec="white", mew=0.6, zorder=3, **styles[t])
        for a_ in (ag, av):
            a_.axvline(1.0, color=V.INK3, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
            V.soften(a_)
            a_.tick_params(labelsize=V.FS_TEXT)
        ag.axhline(0, color=V.INK3, lw=0.6, zorder=1)
        ag.tick_params(axis="x", labelbottom=False)
        av.set_ylim(0, 1.02)
        av.set_yticks([0, 0.5, 1])
        av.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.25])
        av.set_xticklabels(["0", ".25", ".5", ".75", "1", "1.25"])
        av.set_xlabel(r"interpolation coefficient $\alpha$", fontsize=V.FS_LABEL)
        fig.text(x0, 0.765, _family_title(fam), ha="left", va="bottom", fontsize=V.FS_LABEL, color=V.INK,
                 fontweight="medium")
    lo_ = min(a.get_ylim()[0] for a in axes_g); hi_ = max(a.get_ylim()[1] for a in axes_g)
    for a in axes_g:
        a.set_ylim(lo_, hi_)
    for a in axes_g[1:] + axes_v[1:]:
        a.tick_params(labelleft=False)
    axes_g[0].set_ylabel("gap $G$ (nats)", fontsize=V.FS_LABEL)
    axes_v[0].set_ylabel("valid mass\n(chat format)", fontsize=V.FS_LABEL, linespacing=1.1)
    for letter, y_ in (("a", 0.785), ("b", 0.362)):    # a: gap; b: valid mass
        fig.text(0.008, y_, letter, ha="left", va="center", fontsize=V.FS_TITLE, fontweight="bold", color=V.INK)
    fig.text(0.02, 0.985, "Dose response: weights base + α (final − base)", ha="left", va="top",
             fontsize=V.FS_TITLE, fontweight="medium", color=V.INK)
    V.legend_row(fig, 0.02, 0.885, [
        ("line", "knowledge", dict(color=col, lw=1.1, marker="o", ms=4.2, mfc=col, mec="white", mew=0.6)),
        ("line", "sampling", dict(color=col, lw=1.1, ls=(0, (3, 1.6)), marker="s", ms=3.8, mfc=col, mec="white",
                                mew=0.6)),
        ("vline", "95% CI", dict(color=V.tint(col, 0.35), lw=0.8)),
        ("vline", r"$\alpha = 1$: released checkpoint", dict(color=V.INK3, lw=0.6, ls=(0, (1, 1.5))))],
        handle_pt=15)
    return V.save(fig, Path(out) / "fig_dose.pdf")


# ----------------------------------------------------------------------------------------- main study: all families
FAMILY_ORDER = ["olmo2_1b", "olmo2_7b", "olmo2_13b", "olmo2_32b", "olmo3_7b", "tulu3_8b", "qwen25_7b", "gemma2_9b"]
RL_ORDER = [("instruct_final", "Instruct (SFT, DPO, RL)"), ("think_final", "Think (SFT, DPO, RL)"),
            ("rlzero_general", "RL-Zero General"), ("rlzero_if", "RL-Zero IF"), ("rlzero_code", "RL-Zero Code"),
            ("rlzero_math", "RL-Zero Math"), ("rlzero_mix", "RL-Zero Mix")]


def _gap_label(d):
    g_lo, g_hi = min(d["G"]["lo"], d["G"]["hi"]), max(d["G"]["lo"], d["G"]["hi"])
    if g_lo <= 0.0 <= g_hi:
        return "no significant gap", True
    return f"{100 * d['context_share']['est']:.0f}% format".replace("-", "−"), False


def fig_families(summary, out: Path, families=None):
    """Main study, one figure for all families. a: Shapley split of the gap of each family's final checkpoint
    (all tasks), tier 2 then tier 1; b: the same gap cut into the steps of the pipeline (SFT, DPO, final stage),
    on the same rows; c: Olmo 3 7B, the gap of the two released lines and of the five RL-Zero runs, which start
    from the same base and differ in their RL data."""
    plt = V.setup()
    fams = [f for f in (families or FAMILY_ORDER) if _dec(summary, f, _main_post(summary, f) or "", 1)]
    FW, FH = V.TEXT_W, 2.90
    kv = 3.35 / FH      # margins above and below the panels keep their size in inches
    B, HT = 0.13 * kv, 1 - 0.20 * kv - 0.13 * kv
    fig = plt.figure(figsize=(FW, FH))
    rows, ypos = [], []
    y = 0.0
    for t in (2, 1):
        for f in fams:
            rows.append((t, f)); ypos.append(y); y -= 1.0
        y -= 0.8
    ylim = (min(ypos) - 0.6, max(ypos) + 0.6)
    h = 0.62

    # ---------------- a: Shapley split per family
    pa = [0.128, B, 0.212, HT]
    ax = fig.add_axes(pa)
    xmin, xmax, ends = 0.0, 0.0, []
    for (t, f), yy in zip(rows, ypos):
        d = _dec(summary, f, _main_post(summary, f), t)
        G = d["G"]["est"]; c = d["context_share"]["est"] * G; w = d["weight_share"]["est"] * G
        pos_left, neg_left = 0.0, 0.0
        for val, col in ((c, V.MECH["context"]), (w, V.MECH["weights"])):
            left = pos_left if val >= 0 else neg_left
            ax.barh(yy, val, height=h, left=left, color=col, edgecolor="white", lw=0.8, zorder=3)
            if val >= 0:
                pos_left += val
            else:
                neg_left += val
        lo, hi = sorted((d["G"]["lo"], d["G"]["hi"]))
        ax.plot([lo, hi], [yy, yy], color=V.INK, lw=0.9, zorder=5, solid_capstyle="butt")
        for xx in (lo, hi):
            ax.plot([xx, xx], [yy - 0.17, yy + 0.17], color=V.INK, lw=0.9, zorder=5)
        ax.plot([G], [yy], marker="D", ms=3.8, color="white", mec=V.INK, mew=0.9, zorder=6, linestyle="none")
        xmin = min(xmin, neg_left, lo); xmax = max(xmax, pos_left, hi)
        ends.append(max(hi, pos_left, G, 0.0))
    span = xmax - xmin
    # context share as an aligned column right of the panel: estimate and 95% interval
    COLX = 0.505
    for (t, f), yy in zip(rows, ypos):
        d = _dec(summary, f, _main_post(summary, f), t)
        lab, ns = _gap_label(d)
        yf = fig.transFigure.inverted().transform(ax.transData.transform((0, yy)))[1] if False else None
        cs = d["context_share"]
        txt = lab if ns else (f"{100 * cs['est']:.0f}%  [{100 * min(cs['lo'], cs['hi']):.0f}, "
                              f"{100 * max(cs['lo'], cs['hi']):.0f}]").replace("-", "−")
        ax.annotate(txt, xy=(COLX, yy), xycoords=("figure fraction", "data"), ha="right", va="center",
                    fontsize=V.FS_TEXT, color=V.INK3 if ns else V.INK2, style="italic" if ns else "normal")
    ax.annotate("format share [95% CI]", xy=(COLX, max(ypos) + 1.05), xycoords=("figure fraction", "data"),
                ha="right", va="bottom", fontsize=V.FS_TEXT, color=V.INK2, fontweight="medium",
                annotation_clip=False)
    ax.set_xlim(xmin - 0.04 * span, xmax + 0.04 * span)
    ax.set_ylim(*ylim)
    ax.set_yticks(ypos, [_family_title(f) for t, f in rows])
    ax.tick_params(axis="y", length=0, pad=3, labelsize=V.FS_TEXT, labelcolor=V.INK)
    V.soften(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=V.INK3, lw=0.6, zorder=2)
    ax.set_xlabel("gap $G$ of the final checkpoint (nats)")
    trans = ax.get_yaxis_transform()
    for t in (2, 1):
        ys = [yy for (tt, f), yy in zip(rows, ypos) if tt == t]
        xin = lambda inch: inch / (pa[2] * FW)       # offsets in inches, independent of the panel width
        ax.plot([-xin(0.64)] * 2, [min(ys) - 0.32, max(ys) + 0.32], transform=trans, color=V.INK3, lw=0.6,
                clip_on=False, gid="decor")
        ax.text(-xin(0.70), (min(ys) + max(ys)) / 2, {2: "knowledge tasks", 1: "sampling tasks"}[t], transform=trans, rotation=90, ha="center",
                va="center", fontsize=V.FS_TEXT, color=V.INK2)

    # ---------------- b: the same gap by pipeline step
    pb = [0.548, B, 0.16, HT]
    axb = fig.add_axes(pb, sharey=ax)
    steps = [("sft", "base → SFT"), ("dpo", "SFT → DPO"), ("final", "DPO → final")]
    bmin, bmax = 0.0, 0.0
    single = []
    for (t, f), yy in zip(rows, ypos):
        SG = [g for g in summary["stage_gaps"] if g["family"] == f and g["tier"] == t]
        main = _main_post(summary, f)
        prefix = main[: -len("final")]
        seq = []
        for st, _ in steps:
            g = next((g for g in SG if g["to"] == prefix + st), None)
            seq.append((st, g))
        if all(g is None for st, g in seq[:2]):
            single.append(yy)
            continue
        pos_left, neg_left = 0.0, 0.0
        for st, g in seq:
            if g is None:
                continue
            val = g["gap"]["est"]
            left = pos_left if val >= 0 else neg_left
            axb.barh(yy, val, height=h, left=left, color=V.STAGE[st], edgecolor="white", lw=0.8, zorder=3)
            if val >= 0:
                pos_left += val
            else:
                neg_left += val
        bmin = min(bmin, neg_left); bmax = max(bmax, pos_left)
    bspan = bmax - bmin
    for yy in single:
        axb.text(0.05 * bspan, yy, "final checkpoint only", ha="left", va="center", fontsize=V.FS_TEXT,
                 color=V.INK3, style="italic")
    axb.set_xlim(bmin - 0.05 * bspan, bmax + 0.08 * bspan)
    axb.tick_params(axis="y", left=False, labelleft=False)
    V.soften(axb, grid_axis="x")
    axb.spines["left"].set_visible(False)
    axb.axvline(0, color=V.INK3, lw=0.6, zorder=2)
    axb.set_xlabel("change in $\\log N_1$ per stage (nats)")

    # ---------------- c: Olmo 3, released lines and RL-Zero runs
    pc = [0.845, B, 0.14, HT]
    axc = fig.add_axes(pc)
    have = [(k, lab) for k, lab in RL_ORDER if _dec(summary, "olmo3_7b", k, 1)]
    yc = []
    yv = 0.0
    for i, (k, lab) in enumerate(have):
        if i == 2:
            yv -= 0.5
        yc.append(yv); yv -= 1.0
    for (k, lab), yy in zip(have, yc):
        col = V.RLZERO if V.stage_key(k) == "rlzero" else V.STAGE["final"]
        for t, mk, dy in ((2, "o", 0.17), (1, "s", -0.17)):
            d = _dec(summary, "olmo3_7b", k, t)
            lo, hi = sorted((d["G"]["lo"], d["G"]["hi"]))
            axc.plot([lo, hi], [yy + dy] * 2, color=col, lw=1.4, solid_capstyle="butt", zorder=3)
            axc.plot([d["G"]["est"]], [yy + dy], marker=mk, ms=4.4, color=col, mec="white", mew=0.7, zorder=4,
                     linestyle="none")
    axc.axvline(0, color=V.INK3, lw=0.6, zorder=1)
    axc.set_yticks(yc, [lab.replace(" (", "\n(") for k, lab in have])
    axc.tick_params(axis="y", length=0, pad=3, labelsize=V.FS_TEXT, labelcolor=V.INK)
    axc.set_ylim(min(yc) - 0.6, max(yc) + 0.6)
    V.soften(axc, grid_axis="x")
    axc.spines["left"].set_visible(False)
    axc.set_xlabel("gap $G$ (nats)")

    V.legend_grid(fig, pa[0] - 0.09, 1 - 0.105 * kv, [
        [("patch", "format (chat template)", dict(facecolor=V.MECH["context"], lw=0)),
         ("patch", "weights (post-training)", dict(facecolor=V.MECH["weights"], lw=0))],
        [("marker", "gap $G$ with 95% CI", dict(marker="D", ms=3.8, color="white", mec=V.INK, mew=0.9))]],
        row_step=0.045 * kv)
    V.legend_grid(fig, pb[0], 1 - 0.105 * kv, [
        [("patch", "SFT", dict(facecolor=V.STAGE["sft"], lw=0)),
         ("patch", "DPO", dict(facecolor=V.STAGE["dpo"], lw=0))],
        [("patch", "final stage (RL)", dict(facecolor=V.STAGE["final"], lw=0))]],
        row_step=0.045 * kv, handle_pt=9)
    V.legend_grid(fig, pc[0] - 0.11, 1 - 0.105 * kv, [
        [("marker", "knowledge", dict(marker="o", ms=4.4, color=V.INK3, mec="white", mew=0.6)),
         ("marker", "sampling", dict(marker="s", ms=4.2, color=V.INK3, mec="white", mew=0.6))],
        [("vline", "95% CI", dict(color=V.INK3, lw=1.4))]], row_step=0.045 * kv, handle_pt=9)
    V.fig_title(fig, ax, "a", "Format and weights, final checkpoints", y=1 - 0.035 * kv, dx_in=-0.72)
    V.fig_title(fig, axb, "b", "Gap by training stage", y=1 - 0.035 * kv, dx_in=-0.02)
    V.fig_title(fig, axc, "c", "Olmo 3 7B: RL domain", y=1 - 0.035 * kv, dx_in=-0.55)
    return V.save(fig, Path(out) / "fig_families.pdf")


def _clip_below(x, y, lo):
    """Polyline of y cut at the lower edge lo: points below are dropped and the crossings are added, so a curve that
    leaves the panel ends exactly at its edge."""
    xs, ys = [], []
    for i in range(len(x)):
        if i > 0 and np.isfinite(y[i - 1]) and np.isfinite(y[i]) and (y[i - 1] < lo) != (y[i] < lo):
            t = (lo - y[i - 1]) / (y[i] - y[i - 1])
            xs.append(x[i - 1] + t * (x[i] - x[i - 1])); ys.append(lo)
            if y[i] < lo:
                xs.append(np.nan); ys.append(np.nan)
        if y[i] >= lo:
            xs.append(x[i]); ys.append(y[i])
    return np.array(xs), np.array(ys)


def fig_patch_families(summary, out: Path, context="base", alpha=0.01, tol=0.02):
    """Main study, held-out tier 2: last-position patching of the base residual into the final checkpoint, one column
    per family. Top: fraction of the gap recovered by the true donor and by the two A4 controls; strip: layers that
    pass A4; bottom: change in valid mass of the true donor."""
    plt = V.setup()
    P = [p for f in FAMILY_ORDER for p in summary["patching"] if p["family"] == f and p["context"] == context]
    if not P:
        return []
    FW, FH = V.TEXT_W, 2.7
    fig = plt.figure(figsize=(FW, FH))
    left, right, gx = 0.09, 0.99, 0.02
    CLIP = -0.75         # lower edge of the recovery panels; a control that falls further is reported in text
    pw = (right - left - gx * (len(P) - 1)) / len(P)
    col = V.MECH["components"]
    top_axes, val_axes = [], []
    rmin, rmax = CLIP, 1.0
    for p in P:
        r = [pl[k] for pl in p["layers"] for k in ("last_recovery", "random_recovery", "cross_task_recovery")]
        r = [v for v in r if np.isfinite(v)]
        rmax = max(rmax, max(r) + 0.06)
    for j, p in enumerate(P):
        L = p["layers"]
        n = len(L)
        x = np.array([pl["layer"] for pl in L]) / (n - 1)
        x0 = left + j * (pw + gx)
        ax = fig.add_axes([x0, 0.445, pw, 0.36])
        axr = fig.add_axes([x0, 0.402, pw, 0.03], sharex=ax)
        axv = fig.add_axes([x0, 0.165, pw, 0.215], sharex=ax)
        top_axes.append(ax); val_axes.append(axv)
        ax.axhline(0.5, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ax.axhline(0, color=V.INK3, lw=0.6, zorder=1)
        ax.plot(x, [pl["random_recovery"] for pl in L], color=V.CONTROL["random"], lw=0.8, ls=(0, (2, 1.2)), zorder=5)
        ct = np.array([pl["cross_task_recovery"] for pl in L], float)
        ax.plot(*_clip_below(x, ct, CLIP), color=V.INK2, lw=0.8, ls=(0, (4, 1.2, 1, 1.2)), zorder=5)
        if np.nanmin(ct) < CLIP:
            # the control leaves the panel: mark where, and print its lowest value next to the exit point
            k0 = int(np.where(ct < CLIP)[0][0])
            xe = x[k0 - 1] + (CLIP - ct[k0 - 1]) / (ct[k0] - ct[k0 - 1]) * (x[k0] - x[k0 - 1])
            ax.plot([xe], [CLIP], marker="v", ms=3.2, color=V.INK2, mew=0, zorder=6, clip_on=False)
            note = f"min {100 * np.nanmin(ct):.0f}%".replace("-", "−")
            V.place_best(ax, note, [(xe + 0.05, CLIP + 0.06, "left", "bottom", ax.transData),
                                    (xe - 0.05, CLIP + 0.06, "right", "bottom", ax.transData)],
                         fontsize=V.FS_TEXT, color=V.INK2)
        ax.plot(x, [pl["last_recovery"] for pl in L], color=col, lw=1.5, zorder=4, marker="o", ms=2.0, mec="white",
                mew=0.3)
        ax.set_ylim(rmin, rmax)
        ax.set_yticks([-0.5, 0, 0.5, 1])
        ax.set_xlim(-0.04, 1.04)
        ax.tick_params(axis="x", labelbottom=False)
        V.soften(ax)
        sig = np.array([pl.get("p_holm_a4", 1) < alpha and pl["last_recovery"] >= 0.5
                        and pl["last_d_valid_mass"] >= -tol for pl in L])
        axr.scatter(x[sig], np.zeros(sig.sum()), marker="s", s=5, color=col, linewidths=0, zorder=3)
        axr.scatter(x[~sig], np.zeros((~sig).sum()), marker="s", s=5, facecolors="white", edgecolors=V.INK3,
                    linewidths=0.4, zorder=3)
        axr.set_ylim(-1, 1); axr.axis("off")
        axv.axhspan(-tol, tol, color=V.tint(V.INK3, 0.86), lw=0, zorder=0)
        axv.axhline(0, color=V.INK3, lw=0.6)
        axv.plot(x, [pl["last_d_valid_mass"] for pl in L], color=col, lw=1.2, zorder=3)
        axv.set_ylim(-0.36, 0.06)
        axv.set_yticks([-0.3, -0.2, -0.1, 0])
        axv.set_xticks([0, 0.5, 1])
        axv.set_xticklabels(["0", "0.5", "1"])
        V.soften(axv)
        if j > 0:
            ax.tick_params(labelleft=False); axv.tick_params(labelleft=False)
        passing = [pl["layer"] for pl, s_ in zip(L, sig) if s_]
        sub = (f"passes at layers {passing[0]}–{passing[-1]}" if passing else "no layer passes")
        fig.text(x0, 0.875, f"{_family_title(p['family'])} {V.STAGE_LABEL[V.stage_key(p['post'])]}",
                 ha="left", va="bottom", fontsize=V.FS_LABEL, color=V.INK, fontweight="medium")
        fig.text(x0, 0.865, sub, ha="left", va="top", fontsize=V.FS_TEXT, color=V.INK2)
    from matplotlib.ticker import FuncFormatter
    val_axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:+.0f}".replace("-", "−")
                                                        if abs(v) > 1e-12 else "0"))
    top_axes[0].set_ylabel("fraction of gap\nrecovered", linespacing=1.1)
    val_axes[0].set_ylabel("Δ valid mass\n(points)", linespacing=1.1)
    fig.text((left + right) / 2, 0.012, "patched layer (relative depth)", ha="center", va="bottom",
             fontsize=V.FS_LABEL, color=V.INK)
    fig.text(left - 0.008, 0.417, "A4", ha="right", va="center", fontsize=V.FS_TEXT, color=V.INK2)
    for letter, y_ in (("a", 0.878), ("b", 0.417)):    # a: recovery rows with the strip; b: valid mass
        fig.text(0.008, y_, letter, ha="left", va="center", fontsize=V.FS_TITLE, fontweight="bold", color=V.INK)
    V.legend_row(fig, 0.02, 0.975, [
        ("line", "base residual, last position", dict(color=col, lw=1.5, marker="o", ms=2.0, mec="white", mew=0.3)),
        ("line", "random direction", dict(color=V.CONTROL["random"], lw=0.8, ls=(0, (2, 1.2)))),
        ("line", "other task", dict(color=V.INK2, lw=0.8, ls=(0, (4, 1.2, 1, 1.2)))),
        ("line", "50% criterion", dict(color=V.INK3, lw=0.7, ls=(0, (1, 1.5)))),
        ("patch", "±2-point tolerance", dict(facecolor=V.tint(V.INK3, 0.86), lw=0)),
        ("marker", "passes A4", dict(marker="s", ms=3.0, color=col, mew=0))], handle_pt=12)
    return V.save(fig, Path(out) / f"fig_patch_families_{context}.pdf")


# ----------------------------------------------------------------------------------------------- phase 2 (A6)
def fig_budget(sb, out: Path, families=None, alpha=0.01, tol=0.02):
    """Bounded-budget patching on the held-out tasks, completion format, one column per family.
    Row a: fraction of the gap recovered by a one-dimensional intervention at each layer (k = 1): base-free steering
    along the discovery direction, copying the base state in that direction, copying another task's base state in it,
    and steering along random directions of the same norm; squares mark layers where steering passes A6.
    Row b: valid-mass change of steering and copying. Row c: the top-m components (ranked on the discovery tasks)
    copied from the base model, against random components of the same type from any layer (A6.1); filled markers
    meet A6. Row d: valid-mass change of the component copies."""
    plt = V.setup()
    fams = [f for f in (families or FAMILY_ORDER) if any(k.startswith(f + "__") and k.endswith("__base") for k in sb["screens"])]
    scr = {f: next(v for k, v in sb["screens"].items() if k.startswith(f + "__") and k.endswith("__base")) for f in fams}
    FW, FH = V.TEXT_W, 4.15
    fig = plt.figure(figsize=(FW, FH))
    left, right, gx = 0.085, 0.99, 0.02
    pw = (right - left - gx * (len(fams) - 1)) / len(fams)
    cs, cc, cr = V.MECH["steer"], V.MECH["components"], V.CONTROL["random"]
    ya = (0.555, 0.265); ys = (0.528, 0.018); yb = (0.415, 0.10)
    yc = (0.225, 0.12); yd = (0.12, 0.085)
    A, Bv, C, Dv = [], [], [], []
    from matplotlib.ticker import FuncFormatter
    pts = FuncFormatter(lambda v, _: f"{100 * v:+.0f}".replace("-", "−") if abs(v) > 1e-12 else "0")
    for j, f in enumerate(fams):
        s = scr[f]
        R = sorted([r for r in s["rank"] if r["k"] == 1], key=lambda r: r["layer"])
        n = len(R)
        x = np.array([r["layer"] for r in R]) / (n - 1)
        x0 = left + j * (pw + gx)
        ax = fig.add_axes([x0, ya[0], pw, ya[1]]); axs = fig.add_axes([x0, ys[0], pw, ys[1]], sharex=ax)
        axb = fig.add_axes([x0, yb[0], pw, yb[1]], sharex=ax)
        A.append(ax); Bv.append(axb)
        ax.axhline(0.5, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ax.axhline(0, color=V.INK3, lw=0.6, zorder=1)
        ax.plot(x, [r["steer_random_recovery"] for r in R], color=cr, lw=0.8, ls=(0, (1, 1.2)), zorder=3)
        ax.plot(x, [r["cross_recovery"] for r in R], color=V.INK2, lw=0.8, ls=(0, (4, 1.2, 1, 1.2)), zorder=4)
        ax.plot(x, [r["copy_recovery"] for r in R], color=cc, lw=1.1, ls=(0, (3, 1.5)), zorder=5)
        ax.plot(x, [r["steer_recovery"] for r in R], color=cs, lw=1.5, zorder=6)
        ax.set_ylim(-0.25, 1.0); ax.set_yticks([0, 0.5, 1]); ax.set_xlim(-0.04, 1.04)
        ax.tick_params(axis="x", labelbottom=False)
        V.soften(ax)
        sig = np.array([r["steer_recovery"] >= 0.5 and r["steer_dvm"] >= -tol and r["p_holm_steer"] < alpha for r in R])
        axs.scatter(x[sig], np.zeros(sig.sum()), marker="s", s=5, color=cs, linewidths=0, zorder=3)
        axs.scatter(x[~sig], np.zeros((~sig).sum()), marker="s", s=5, facecolors="white", edgecolors=V.INK3,
                    linewidths=0.4, zorder=3)
        axs.set_ylim(-1, 1); axs.axis("off")
        axb.axhspan(-tol, tol, color=V.tint(V.INK3, 0.86), lw=0, zorder=0)
        axb.axhline(0, color=V.INK3, lw=0.6)
        axb.plot(x, [r["copy_dvm"] for r in R], color=cc, lw=1.0, ls=(0, (3, 1.5)), zorder=3)
        axb.plot(x, [r["steer_dvm"] for r in R], color=cs, lw=1.2, zorder=4)
        lo_b = min(-0.21, min(min(r["copy_dvm"], r["steer_dvm"]) for r in R) - 0.02)
        axb.set_ylim(lo_b, 0.05); axb.set_yticks([-0.2, -0.1, 0])
        axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(["0", "0.5", "1"])
        V.soften(axb)
        # components
        Cm = s["comp"]
        m = np.array([c["m"] for c in Cm], float)
        xm = np.log2(m)
        axc = fig.add_axes([x0, yc[0], pw, yc[1]]); axd = fig.add_axes([x0, yd[0], pw, yd[1]], sharex=axc)
        C.append(axc); Dv.append(axd)
        axc.axhline(0.5, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        axc.axhline(0, color=V.INK3, lw=0.6, zorder=1)
        axc.plot(xm, [c["random_recovery"] for c in Cm], color=cr, lw=0.8, ls=(0, (1, 1.2)), marker="o", ms=2.2,
                 mfc="white", mec=cr, mew=0.6, zorder=3)
        ok = np.array([c["copy_recovery"] >= 0.5 and c["copy_dvm"] >= -tol and c["p_holm"] < alpha for c in Cm])
        axc.plot(xm, [c["copy_recovery"] for c in Cm], color=cc, lw=1.2, zorder=4)
        rec = np.array([c["copy_recovery"] for c in Cm])
        axc.plot(xm[ok], rec[ok], ls="none", marker="o", ms=3.4, color=cc, mec="white", mew=0.5, zorder=5)
        axc.plot(xm[~ok], rec[~ok], ls="none", marker="o", ms=3.0, mfc="white", mec=cc, mew=0.8, zorder=5)
        axc.set_ylim(-0.1, 1.1); axc.set_yticks([0, 0.5, 1]); axc.set_xlim(-0.35, xm.max() + 0.35)
        axc.tick_params(axis="x", labelbottom=False)
        V.soften(axc)
        axd.axhspan(-tol, tol, color=V.tint(V.INK3, 0.86), lw=0, zorder=0)
        axd.axhline(0, color=V.INK3, lw=0.6)
        axd.plot(xm, [c["copy_dvm"] for c in Cm], color=cc, lw=1.0, marker="o", ms=2.2, mec="white", mew=0.3, zorder=3)
        axd.set_ylim(min(-0.13, min(c["copy_dvm"] for c in Cm) - 0.02), 0.03); axd.set_yticks([-0.1, 0])
        axd.set_xticks(xm); axd.set_xticklabels([str(int(v)) for v in m])
        V.soften(axd)
        for a_ in (ax, axb, axc, axd):
            if j > 0:
                a_.tick_params(labelleft=False)
        for a_ in (axb, axd):
            a_.yaxis.set_major_formatter(pts)
        steer_pass = [r["layer"] for r, g in zip(R, sig) if g]
        sub = (f"steering: layers {steer_pass[0]}–{steer_pass[-1]}" if len(steer_pass) > 1 else
               f"steering: layer {steer_pass[0]}" if steer_pass else "steering: no layer")
        fig.text(x0, 0.875, f"{_family_title(f)} {V.STAGE_LABEL[V.stage_key(s['post'])]}", ha="left", va="bottom",
                 fontsize=V.FS_LABEL, color=V.INK, fontweight="medium")
        fig.text(x0, 0.868, sub, ha="left", va="top", fontsize=V.FS_TEXT, color=V.INK2)
    A[0].set_ylabel("recovered", linespacing=1.1)
    Bv[0].set_ylabel("Δ valid (pt)", linespacing=1.1)
    C[0].set_ylabel("recovered", linespacing=1.1)
    Dv[0].set_ylabel("Δ valid (pt)", linespacing=1.1)
    fig.text(left - 0.008, ys[0] + ys[1] / 2, "A6", ha="right", va="center", fontsize=V.FS_TEXT, color=V.INK2)
    fig.text((left + right) / 2, 0.362, "intervened layer (relative depth)", ha="center", va="center",
             fontsize=V.FS_TEXT, color=V.INK2)
    for letter, y_ in (("a", 0.878), ("b", 0.362)):    # a: one direction per layer; b: component sets
        fig.text(0.008, y_, letter, ha="left", va="center", fontsize=V.FS_TITLE, fontweight="bold", color=V.INK)
    fig.text((left + right) / 2, 0.03, r"number of components $n_{\mathrm{c}}$ (ranked on the discovery tasks)", ha="center",
             va="bottom", fontsize=V.FS_TEXT, color=V.INK2)
    V.legend_grid(fig, 0.02, 0.975, [
        [("line", "steering, no base model", dict(color=cs, lw=1.5)),
         ("line", "copy from base", dict(color=cc, lw=1.1, ls=(0, (3, 1.5)))),
         ("line", "copy from another task", dict(color=V.INK2, lw=0.8, ls=(0, (4, 1.2, 1, 1.2)))),
         ("line", "random directions or components", dict(color=cr, lw=0.8, ls=(0, (1, 1.2))))],
        [("marker", "steering meets A6", dict(marker="s", ms=3.0, color=cs, mew=0)),
         ("marker", "component set meets A6", dict(marker="o", ms=3.4, color=cc, mec="white", mew=0.5)),
         ("marker", "does not", dict(marker="o", ms=3.0, mfc="white", mec=cc, mew=0.8)),
         ("patch", "±2-point tolerance", dict(facecolor=V.tint(V.INK3, 0.86), lw=0))]],
        row_step=0.035, handle_pt=12)
    return V.save(fig, Path(out) / "fig_budget.pdf")


def fig_budget_swap(sb, sw, out: Path, families=None, alpha=0.01, tol=0.02):
    """Robustness of the bounded budgets to the task split (design doc 06, section 2): the same interventions with the
    discovery and held-out tasks swapped (directions and components chosen on the eight held-out tasks, judged on the
    six pilot tasks), against the registered split. Row a: steering recovery at k = 1 per layer, registered (solid)
    and swapped (dashed); strips: layers meeting A6 in each split. Row b: valid-mass change of steering. Row c: the
    top-m component copies; filled markers meet A6. Row d: their valid-mass change."""
    plt = V.setup()

    def scr(S, f):
        return next((v for k, v in S["screens"].items() if k.startswith(f + "__") and k.endswith("__base")), None)
    fams = [f for f in (families or FAMILY_ORDER) if scr(sb, f) is not None and scr(sw, f) is not None]
    FW, FH = V.TEXT_W, 4.55
    fig = plt.figure(figsize=(FW, FH))
    left, right, gx = 0.085, 0.99, 0.02
    pw = (right - left - gx * (len(fams) - 1)) / len(fams)
    cs, cc, cr = V.MECH["steer"], V.MECH["components"], V.CONTROL["random"]
    DASH = (0, (3.2, 1.6))
    ya = (0.545, 0.215); ys = (0.478, 0.062); yb = (0.385, 0.085)
    yc = (0.205, 0.115); yd = (0.105, 0.08)
    A, Bv, C, Dv = [], [], [], []
    from matplotlib.ticker import FuncFormatter
    pts = FuncFormatter(lambda v, _: f"{100 * v:+.0f}".replace("-", "−") if abs(v) > 1e-12 else "0")

    def passes(R):
        return np.array([r["steer_recovery"] >= 0.5 and r["steer_dvm"] >= -tol and r["p_holm_steer"] < alpha for r in R])

    def span(R, sig):
        L, out, i = [r["layer"] for r, g in zip(R, sig) if g], [], 0
        while i < len(L):
            j = i
            while j + 1 < len(L) and L[j + 1] == L[j] + 1:
                j += 1
            out.append(f"{L[i]}–{L[j]}" if j > i else str(L[i]))
            i = j + 1
        return ", ".join(out) if out else "none"
    ylo = min(-0.25, min(r["steer_recovery"] for S in (sb, sw) for f in fams for r in scr(S, f)["rank"]
                         if r["k"] == 1) - 0.05)
    for j, f in enumerate(fams):
        x0 = left + j * (pw + gx)
        ax = fig.add_axes([x0, ya[0], pw, ya[1]]); axs = fig.add_axes([x0, ys[0], pw, ys[1]], sharex=ax)
        axb = fig.add_axes([x0, yb[0], pw, yb[1]], sharex=ax)
        A.append(ax); Bv.append(axb)
        ax.axhline(0.5, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ax.axhline(0, color=V.INK3, lw=0.6, zorder=1)
        axb.axhspan(-tol, tol, color=V.tint(V.INK3, 0.86), lw=0, zorder=0)
        axb.axhline(0, color=V.INK3, lw=0.6)
        lo_b, subs = -0.21, []
        for S, ls, lw, ystrip, lab in ((sb, "-", 1.5, 0.45, "registered"), (sw, DASH, 1.3, -0.45, "swapped")):
            s = scr(S, f)
            R = sorted([r for r in s["rank"] if r["k"] == 1], key=lambda r: r["layer"])
            x = np.array([r["layer"] for r in R]) / (len(R) - 1)
            if S is sw:
                ax.plot(x, [r["steer_random_recovery"] for r in R], color=cr, lw=0.8, ls=(0, (1, 1.2)), zorder=3)
            ax.plot(x, [r["steer_recovery"] for r in R], color=cs, lw=lw, ls=ls, zorder=6 if S is sb else 5)
            axb.plot(x, [r["steer_dvm"] for r in R], color=cs, lw=lw - 0.3, ls=ls, zorder=4)
            lo_b = min(lo_b, min(r["steer_dvm"] for r in R) - 0.02)
            sig = passes(R)
            axs.scatter(x[sig], np.full(sig.sum(), ystrip), marker="s", s=5, color=cs, linewidths=0, zorder=3)
            axs.scatter(x[~sig], np.full((~sig).sum(), ystrip), marker="s", s=5, facecolors="white",
                        edgecolors=V.INK3, linewidths=0.4, zorder=3)
            subs.append(span(R, sig))
        ax.set_ylim(ylo, 1.0); ax.set_yticks([0, 0.5, 1]); ax.set_xlim(-0.04, 1.04)
        ax.tick_params(axis="x", labelbottom=False)
        V.soften(ax)
        axs.set_ylim(-1, 1); axs.axis("off")
        axb.set_ylim(lo_b, 0.05); axb.set_yticks([-0.2, -0.1, 0])
        axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(["0", "0.5", "1"])
        V.soften(axb)
        axc = fig.add_axes([x0, yc[0], pw, yc[1]]); axd = fig.add_axes([x0, yd[0], pw, yd[1]], sharex=axc)
        C.append(axc); Dv.append(axd)
        axc.axhline(0.5, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        axc.axhline(0, color=V.INK3, lw=0.6, zorder=1)
        axd.axhspan(-tol, tol, color=V.tint(V.INK3, 0.86), lw=0, zorder=0)
        axd.axhline(0, color=V.INK3, lw=0.6)
        lo_d = -0.13
        for S, ls, lw in ((sb, "-", 1.2), (sw, DASH, 1.1)):
            Cm = scr(S, f)["comp"]
            m = np.array([c["m"] for c in Cm], float); xm = np.log2(m)
            rec = np.array([c["copy_recovery"] for c in Cm])
            ok = np.array([c["copy_recovery"] >= 0.5 and c["copy_dvm"] >= -tol and c["p_holm"] < alpha for c in Cm])
            axc.plot(xm, rec, color=cc, lw=lw, ls=ls, zorder=4)
            axc.plot(xm[ok], rec[ok], ls="none", marker="o", ms=3.4, color=cc, mec="white", mew=0.5, zorder=5)
            axc.plot(xm[~ok], rec[~ok], ls="none", marker="o", ms=3.0, mfc="white", mec=cc, mew=0.8, zorder=5)
            axd.plot(xm, [c["copy_dvm"] for c in Cm], color=cc, lw=lw - 0.2, ls=ls, zorder=3)
            lo_d = min(lo_d, min(c["copy_dvm"] for c in Cm) - 0.02)
        axc.set_ylim(-0.1, 1.1); axc.set_yticks([0, 0.5, 1]); axc.set_xlim(-0.35, xm.max() + 0.35)
        axc.tick_params(axis="x", labelbottom=False)
        V.soften(axc)
        axd.set_ylim(lo_d, 0.03); axd.set_yticks([-0.1, 0])
        axd.set_xticks(xm); axd.set_xticklabels([str(int(v)) for v in m])
        V.soften(axd)
        for a_ in (ax, axb, axc, axd):
            if j > 0:
                a_.tick_params(labelleft=False)
        for a_ in (axb, axd):
            a_.yaxis.set_major_formatter(pts)
        s0 = scr(sb, f)
        fig.text(x0, 0.842, f"{_family_title(f)} {V.STAGE_LABEL[V.stage_key(s0['post'])]}", ha="left", va="bottom",
                 fontsize=V.FS_LABEL, color=V.INK, fontweight="medium")
        fig.text(x0, 0.835, f"registered: {subs[0]}", ha="left", va="top", fontsize=V.FS_TEXT, color=V.INK2)
        fig.text(x0, 0.805, f"swapped: {subs[1]}", ha="left", va="top", fontsize=V.FS_TEXT, color=V.INK2)
    A[0].set_ylabel("recovered", linespacing=1.1)
    Bv[0].set_ylabel("Δ valid (pt)", linespacing=1.1)
    C[0].set_ylabel("recovered", linespacing=1.1)
    Dv[0].set_ylabel("Δ valid (pt)", linespacing=1.1)
    fig.text(left - 0.008, ys[0] + ys[1] * 0.725, "reg.", ha="right", va="center", fontsize=V.FS_TEXT, color=V.INK2)
    fig.text(left - 0.008, ys[0] + ys[1] * 0.275, "swap", ha="right", va="center", fontsize=V.FS_TEXT, color=V.INK2)
    fig.text((left + right) / 2, 0.332, "intervened layer (relative depth)", ha="center", va="center",
             fontsize=V.FS_TEXT, color=V.INK2)
    for letter, y_ in (("a", 0.848), ("b", 0.332)):    # a: one direction per layer; b: component sets
        fig.text(0.008, y_, letter, ha="left", va="center", fontsize=V.FS_TITLE, fontweight="bold", color=V.INK)
    fig.text((left + right) / 2, 0.028, r"number of components $n_{\mathrm{c}}$ (ranked on the discovery tasks)", ha="center",
             va="bottom", fontsize=V.FS_TEXT, color=V.INK2)
    V.legend_grid(fig, 0.02, 0.978, [
        [("line", "steering, registered split", dict(color=cs, lw=1.5)),
         ("line", "steering, swapped split", dict(color=cs, lw=1.3, ls=DASH)),
         ("line", "components, registered", dict(color=cc, lw=1.2)),
         ("line", "components, swapped", dict(color=cc, lw=1.1, ls=DASH))],
        [("line", "random directions (swapped)", dict(color=cr, lw=0.8, ls=(0, (1, 1.2)))),
         ("marker", "layer meets A6", dict(marker="s", ms=3.0, color=cs, mew=0)),
         ("marker", "does not", dict(marker="s", ms=3.0, mfc="white", mec=V.INK3, mew=0.6)),
         ("patch", "±2-point tolerance", dict(facecolor=V.tint(V.INK3, 0.86), lw=0))],
        [("marker", "component set meets A6", dict(marker="o", ms=3.4, color=cc, mec="white", mew=0.5)),
         ("marker", "does not", dict(marker="o", ms=3.0, mfc="white", mec=cc, mew=0.8))]],
        row_step=0.032, handle_pt=12)
    return V.save(fig, Path(out) / "fig_budget_swap.pdf")


# ----------------------------------------------------------------------------------------------- A7 (confirmation)
def a7_cells(rows_by_family: dict, summary: dict, n_rand: int = 10, n_boot: int = 10000, seed: int = 0):
    """Per family and cell: recovery of the intervention and of its controls with 95% task-resampling intervals, the
    per-task recoveries, valid-mass change, and the registered test results from summary_a7.json. rows_by_family maps
    a family to its A7 rows (gap >= min_gap already applied)."""
    import zlib

    def lg(x):
        return math.log(max(x, 1e-300))
    out = {}
    for fam, rows in rows_by_family.items():
        S = summary["families"][fam]
        T = sorted({r["task"] for r in rows})
        ta = np.array([r["task"] for r in rows])
        clean = np.array([lg(r["post_clean"][1]) for r in rows])
        g = np.array([lg(r["base"][1]) for r in rows]) - clean
        rng = np.random.default_rng([seed, zlib.crc32(fam.encode())])
        idx = rng.integers(0, len(T), size=(n_boot, len(T)))
        sg = np.array([g[ta == k].sum() for k in T])

        def rec(x):
            d = x - clean
            sd = np.array([d[ta == k].sum() for k in T])
            b = sd[idx].sum(1) / sg[idx].sum(1)
            return {"est": float(d.sum() / g.sum()), "lo": float(np.quantile(b, 0.025)),
                    "hi": float(np.quantile(b, 0.975))}
        fo = {"n_prompts": len(rows), "n_tasks": len(T), "steer_layer": S["steer_layer"], "a4_layer": S.get("a4_layer")}
        for kind, ctrls in (("steer", ("steer_rand",)), ("a4", ("a4_rand", "a4_cross"))):
            if kind not in S:      # A9 families: steering only
                continue
            c = S[kind]
            x = np.array([lg(r["cells"][kind][1]) for r in rows])
            cd = {"recovery": c["recovery"], "dvm": c["dvm"], "per_task": c["per_task_recovery"], "t_task": c["t_task"],
                  "flip_task": c["flip_task"], "p_holm": c.get("p_holm"), "a7": c.get("a7"), "primary": c["primary"],
                  "controls": {}}
            for cn in ctrls:
                y = (np.array([np.mean([lg(r["cells"][f"{cn}{k}"][1]) for k in range(n_rand)]) for r in rows])
                     if cn.endswith("rand") else np.array([lg(r["cells"][cn][1]) for r in rows]))
                cc = c["controls"][cn]
                cd["controls"][cn] = {"recovery": rec(y), "dvm": float(np.mean(
                    [(np.mean([r["cells"][f"{cn}{k}"][0] for k in range(n_rand)]) if cn.endswith("rand")
                      else r["cells"][cn][0]) - r["post_clean"][0] for r in rows])),
                    "diff": cc["ci_task"], "t_task": cc["t_task"], "flip_task": cc["flip_task"],
                    "n_pos": cc["n_tasks_positive"]}
            fo[kind] = cd
        out[fam] = fo
    return out


def fig_a7(cells: dict, out: Path, order=("olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b",
                                          "olmo2_13b", "gemma2_9b", "olmo2_32b"),
           primary=None, tol=0.02, groups=((3, "reported only"), (5, "A9 families"))):
    """A7 on 28 new tasks, fixed cells. Left: the registered one-dimensional steering direction; right: the base
    residual at the decision position (A4). Per family: each task's recovery (small dots), the pooled recovery with
    its 95% task-resampling interval (filled marker: meets the A7 criterion), and the controls (random directions of
    the same norm; for A4 also the base residual of another task). Columns: layer, valid-mass change, and the number
    of tasks whose paired difference against the (first) control is positive."""
    plt = V.setup()
    primary = primary or {"steer": ("olmo2_7b", "tulu3_8b", "qwen25_7b"), "a4": ("olmo2_7b", "qwen25_7b")}
    fams = [f for f in order if f in cells]
    groups = [(i, lab) for i, lab in groups if i < len(fams)]
    starts = {i for i, _ in groups}
    XL, XH = -0.65, 1.35
    panels = {"steer": (0.125, 0.27), "a4": (0.582, 0.27)}
    ROW = 1.0
    ys = []
    y = 0.0
    for i, f in enumerate(fams):
        if i in starts:
            y += 0.35
        ys.append(y)
        y += ROW
    ymax = y - ROW + 0.62
    ymin = -0.52
    FW = V.TEXT_W
    FH = 1.621 + 0.2353 * (ymax - ymin)   # fixed header and footer (inches) plus a fixed height per row unit
    fig = plt.figure(figsize=(FW, FH))
    yt = lambda inch: 1 - inch / FH   # figure fraction at a distance (inches) from the top
    bot, top = 0.407 / FH, yt(1.214)
    col = {"steer": V.MECH["steer"], "a4": V.MECH["components"]}
    cr, cx = V.CONTROL["random"], V.INK2
    OFF = {"dots": -0.30, "main": 0.0, "steer_rand": 0.22, "a4_rand": 0.22, "a4_cross": 0.40}
    for kind, (x0, w) in panels.items():
        ax = fig.add_axes([x0, bot, w, top - bot])
        ax.set_xlim(XL, XH); ax.set_ylim(ymax, ymin)
        ax.axvline(0, color=V.INK3, lw=0.6, zorder=1)
        ax.axvline(0.5, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        for i, _ in groups:
            ax.axhline(ys[i] - 0.5 - 0.175, color=V.GRID, lw=0.8, zorder=0)
        rng = np.random.default_rng(7)
        for f, y in zip(fams, ys):
            if kind not in cells[f]:
                ax.text(0.95, y, "not run", ha="center", va="center", fontsize=V.FS_TEXT, color=V.INK3, style="italic")
                continue
            c = cells[f][kind]
            pt = np.array([v for v in c["per_task"].values() if v is not None])
            jit = rng.uniform(-0.09, 0.09, size=len(pt))
            inside = (pt >= XL + 0.03) & (pt <= XH - 0.03)
            ax.scatter(pt[inside], y + OFF["dots"] + jit[inside], s=4.5, color=V.tint(col[kind], 0.45),
                       linewidths=0, zorder=2)
            for side, sel in ((-1, pt < XL + 0.03), (1, pt > XH - 0.03)):
                if sel.any():
                    xe = XL + 0.04 if side < 0 else XH - 0.04
                    ax.plot([xe], [y + OFF["dots"]], marker="<" if side < 0 else ">", ms=2.8,
                            color=V.tint(col[kind], 0.3), mew=0, zorder=2)
                    ax.text(xe + side * -0.045, y + OFF["dots"], f"{int(sel.sum())}", ha="right" if side > 0 else "left",
                            va="center", fontsize=V.FS_TEXT - 0.5, color=V.INK2)
            for cn, cc in c["controls"].items():
                r = cc["recovery"]
                yy = y + OFF[cn]
                colc = cr if cn.endswith("rand") else cx
                ax.plot([r["lo"], r["hi"]], [yy, yy], color=colc, lw=0.9, solid_capstyle="butt", zorder=3)
                ax.plot([r["est"]], [yy], marker="o" if cn.endswith("rand") else "D",
                        ms=3.0 if cn.endswith("rand") else 2.8, mfc="white", mec=colc, mew=0.8, zorder=4)
            r = c["recovery"]
            ax.plot([r["lo"], r["hi"]], [y, y], color=col[kind], lw=1.8, solid_capstyle="butt", zorder=5)
            met = bool(c.get("a7"))
            ax.plot([r["est"]], [y], marker="o", ms=4.6, mfc=col[kind] if met else "white", mec=col[kind],
                    mew=1.1, zorder=6)
        ax.set_yticks([])
        ax.set_xticks([-0.5, 0, 0.5, 1])
        ax.set_xticklabels(["−0.5", "0", "0.5", "1"])
        ax.grid(True, axis="x"); ax.grid(False, axis="y")
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(V.INK3)
        ax.set_xlabel("fraction of the gap recovered", fontsize=V.FS_TEXT, color=V.INK2, labelpad=2)
        # statistics column
        sx = x0 + w + 0.008
        cols = (("layer", 0.040), ("Δ valid", 0.088), ("tasks +", 0.140))
        for lab, dx in cols:
            fig.text(sx + dx, top + 0.012, lab, ha="right", va="bottom", fontsize=V.FS_TEXT, color=V.INK2)
        tr = ax.transData
        for f, y in zip(fams, ys):
            if kind not in cells[f]:
                continue
            c = cells[f][kind]
            yf = fig.transFigure.inverted().transform(tr.transform((0, y)))[1]
            first = next(iter(c["controls"].values()))
            vals = (str(cells[f][f"{kind}_layer"]), f"{100 * c['dvm']:+.2f}".replace("-", "−"),
                    f"{first['n_pos']}/{cells[f]['n_tasks']}")
            for (lab, dx), v in zip(cols, vals):
                over = lab == "Δ valid" and c["dvm"] < -tol
                fig.text(sx + dx, yf, v, ha="right", va="center_baseline",
                         fontsize=V.FS_TEXT, color=V.INK if not over else V.INK, fontweight="semibold" if over else "regular")
        title = {"steer": "registered steering direction, k = 1", "a4": "base residual, decision position (A4)"}[kind]
        letter = {"steer": "a", "a4": "b"}[kind]
        V.fig_title(fig, ax, letter, title, y=top + 0.414 / FH)
    # family labels
    axl = fig.axes[0]
    for i, (f, y) in enumerate(zip(fams, ys)):
        yf = fig.transFigure.inverted().transform(axl.transData.transform((0, y)))[1]
        reported = any(g == "reported only" and i >= j and (k + 1 >= len(groups) or i < groups[k + 1][0])
                       for k, (j, g) in enumerate(groups))
        fig.text(0.008, yf, _family_title(f), ha="left", va="center_baseline", fontsize=V.FS_LABEL,
                 color=V.INK2 if reported else V.INK)
    for i, lab in groups:
        ysep = fig.transFigure.inverted().transform(axl.transData.transform((0, ys[i] - 0.5 - 0.175)))[1]
        fig.text(0.008, ysep - 0.004, lab, ha="left", va="top", fontsize=V.FS_TEXT - 0.5, color=V.INK3,
                 style="italic")
    V.legend_grid(fig, 0.008, yt(0.118), [
        [("marker", "one task", dict(marker="o", ms=2.6, color=V.tint(V.INK2, 0.45), mew=0)),
         ("marker", "pooled over tasks, meets A7", dict(marker="o", ms=4.2, color=V.INK, mew=0)),
         ("marker", "pooled over tasks, misses A7", dict(marker="o", ms=4.0, mfc="white", mec=V.INK, mew=1.0))],
        [("line", "random directions (control)", dict(color=cr, lw=0.9, marker="o", ms=2.8, mfc="white", mec=cr,
                                                      mew=0.8)),
         ("line", "other task's base residual (control)", dict(color=cx, lw=0.9, marker="D", ms=2.6, mfc="white",
                                                                mec=cx, mew=0.8)),
         ("line", "50% criterion", dict(color=V.INK3, lw=0.7, ls=(0, (1, 1.5))))]],
        row_step=0.192 / FH, handle_pt=11, gap_pt=10)
    for k, line in enumerate(["Columns:  layer, the layer intervened on;  tasks +, tasks on which the intervention "
                              "beats the first control;",
                              "Δ valid, change in valid mass in points, bold when it falls by more than %.0f points.   "
                              "Arrowhead with n: n tasks beyond the axis."
                              % (100 * tol)]):
        fig.text(0.008, yt(0.496 + 0.163 * k), line, ha="left", va="center_baseline", fontsize=V.FS_TEXT, color=V.INK2)
    return V.save(fig, Path(out) / "fig_a7.pdf")


# ----------------------------------------------------------------------------------------------- H2a (conjugate prompts)
def fig_h2a(cells: dict, out: Path, context="base", families=("olmo2_7b", "olmo3_7b", "tulu3_8b", "qwen25_7b",
                                                                "olmo2_1b"), langs=("es", "fr", "zh"), name=None):
    """H2a with the task as the unit: reduction of the gap in each language, -dG = G_en - G_L (positive: the gap is
    smaller than in English), with its 95% task-resampling interval, per family, language, and tier. Filled: H2a holds
    (Holm over the six cells of the family, task-level t test, p < 0.01); hollow: does not; gray cross: not evaluable
    (the post-trained model's valid mass in the language is below half its English value). cells: summary_cluster
    h2a entries keyed 'family|context|lang|t<tier>'."""
    plt = V.setup()
    col = V.MECH["context"]
    left, gap, w = 0.155, 0.06, 0.375
    rows, labels, fam_y = [], [], {}
    y = 0.0
    for f in families:
        fam_y[f] = (y, y + len(langs) - 1)
        for L in langs:
            rows.append((f, L, y)); y += 1
        y += 0.7
    ymax = y - 0.7 - 1 + 0.6
    FW = V.TEXT_W
    FH = 3.05 if len(rows) == 15 else 0.86 + 0.1237 * (ymax + 0.6) / 0.72   # same row height as the main figure
    fig = plt.figure(figsize=(FW, FH))
    bot, top = 0.42 / FH, 1 - 0.43 / FH
    vals = [cells[f"{f}|{context}|{L}|t{t}"]["ci_task"] for f in families for L in langs for t in (1, 2)]
    lo = min(v["lo"] for v in vals); hi = max(v["hi"] for v in vals)
    XL, XH = min(-0.7, lo - 0.08), max(1.0, hi + 0.08)
    axes = []
    for j, t in enumerate((1, 2)):
        ax = fig.add_axes([left + j * (w + gap), bot, w, top - bot]); axes.append(ax)
        ax.set_xlim(XL, XH); ax.set_ylim(ymax, -0.6)
        ax.axvline(0, color=V.INK3, lw=0.6, zorder=1)
        for i, f in enumerate(families[:-1]):
            ax.axhline(fam_y[f][1] + 0.85, color=V.GRID, lw=0.8, zorder=0)
        for f, L, yy in rows:
            c = cells[f"{f}|{context}|{L}|t{t}"]
            ci = c["ci_task"]
            ev = c["evaluable"]
            cc = col if ev else V.INK3
            ax.plot([ci["lo"], ci["hi"]], [yy, yy], color=cc if ev else V.tint(V.INK3, 0.3), lw=1.3,
                    solid_capstyle="butt", zorder=3)
            if not ev:
                ax.plot([ci["est"]], [yy], marker="x", ms=3.6, color=V.INK3, mew=0.9, zorder=4)
            elif c["h2a"]:
                ax.plot([ci["est"]], [yy], marker="o", ms=4.2, color=col, mec=col, mew=0.9, zorder=4)
            else:
                ax.plot([ci["est"]], [yy], marker="o", ms=4.0, mfc="white", mec=col, mew=0.9, zorder=4)
        ax.set_yticks([r[2] for r in rows]); ax.set_yticklabels([r[1] for r in rows])
        ax.tick_params(axis="y", length=0, pad=3)
        if j > 0:
            ax.set_yticklabels([])
        ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_xticklabels(["−0.5", "0", "0.5", "1"])
        ax.grid(True, axis="x"); ax.grid(False, axis="y")
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("gap reduction, $G_{\\mathrm{en}}-G_{L}$ (nats)", fontsize=V.FS_TEXT, color=V.INK2, labelpad=2)
        V.fig_title(fig, ax, "ab"[j], {1: "sampling tasks (22)", 2: "knowledge tasks (14)"}[t],
                    y=top + 0.26 / FH)
    for f in families:
        yc = (fam_y[f][0] + fam_y[f][1]) / 2
        yf = fig.transFigure.inverted().transform(axes[0].transData.transform((0, yc)))[1]
        fig.text(0.008, yf, _family_title(f), ha="left", va="center_baseline", fontsize=V.FS_LABEL, color=V.INK)
    V.legend_row(fig, 0.008, 1 - 0.076 / FH, [
        ("marker", "H2a holds (task level, Holm p < 0.01)", dict(marker="o", ms=4.0, color=col, mew=0)),
        ("marker", "does not", dict(marker="o", ms=3.8, mfc="white", mec=col, mew=0.9)),
        ("marker", "not evaluable (valid mass < half of English)", dict(marker="x", ms=3.6, color=V.INK3, mew=0.9)),
        ("vline", "95% task interval", dict(color=col, lw=1.3))], handle_pt=10, gap_pt=8)
    return V.save(fig, Path(out) / f"{name or 'fig_h2a_' + context}.pdf")


# ----------------------------------------------------------------------------------------------- A8 (Pareto)
def pareto_paths(E, split="test"):
    """Per method, the path of (valid-mass change in points, gain in log N1) on one prompt set, from summary_pareto:
    steering and random directions ordered by alpha, temperature by T, min-p as the upper envelope of all (m, T)
    (for each point, the largest gain among points with at least its valid mass)."""
    import re
    F = E["frontier"][split]
    l0, v0 = E["logn1_post"][split], E["vm_post"][split]

    def pt(nm):
        l, v = F[nm]
        return 100 * (v - v0), l - l0
    out = {}
    for meth, rx in (("steer", r"steer_a(.+)$"), ("rand", r"rand_a(.+)$"), ("temp", r"temp_T(.+)$")):
        ks = sorted(((float(re.match(rx, k).group(1)), k) for k in F if re.match(rx, k)))
        out[meth] = [pt(k) for _, k in ks]
    mp = sorted((pt(k) for k in F if k.startswith("minp_")), key=lambda p: -p[0])
    env, best = [], -1e9
    for x, y in mp:
        if y > best:
            env.append((x, y)); best = y
    out["minp"] = env
    out["minp_all"] = mp
    return out


def interp_at(path, x0):
    """Gain on a path at valid-mass change x0 (linear interpolation between the two path points around x0, walking
    the path from the unmodified model); None if the path never reaches x0."""
    for (xa, ya), (xb, yb) in zip(path, path[1:]):
        if (xa - x0) * (xb - x0) <= 0 and xa != xb:
            return ya + (yb - ya) * (x0 - xa) / (xb - xa)
    return None


def fig_pareto(S: dict, out: Path, families=("olmo2_7b", "tulu3_8b", "qwen25_7b"), context="base", tol=2.0,
               name="fig_pareto", xlim=(-14, 1), band=None, height=2.6):
    """A8: diversity against validity on the 28 confirmation tasks. x: change of valid first-token mass from the
    post-trained model (points); y: gain in log N1 over the valid first tokens (nats). Paths: steering (alpha),
    temperature (T), min-p (upper envelope over m and T), random directions of the steering norm (alpha). Open markers:
    each method's operating point, chosen on the held-out tasks; star: the base model."""
    plt = V.setup()
    n = len(families)
    FW = V.TEXT_W if n >= 3 else V.TEXT_W * 0.68
    fig = plt.figure(figsize=(FW, height))
    kv = 2.6 / height      # margins above and below the panels keep their size in inches
    left, right, bot, top = 0.075, (0.985 if band is None else 0.672), 0.17 * kv, 1 - (0.335 if band is None else 0.312) * kv
    gap = 0.05 if band is None else 0.022
    w = (right - left - gap * (n - 1)) / n
    col = {"steer": V.MECH["steer"], "temp": V.STAGE["final"], "minp": V.MECH["readout"], "rand": V.CONTROL["random"]}
    allys = []
    for f in families:
        P = pareto_paths(S["families"][f][context])
        E = S["families"][f][context]
        allys += [y for m in ("steer", "temp", "minp") for _, y in P[m]] + [E["logn1_base"]["test"] - E["logn1_post"]["test"]]
    ylo, yhi = min(-0.15, min(allys) - 0.05), max(allys) + 0.08
    for j, f in enumerate(families):
        E = S["families"][f][context]
        P = pareto_paths(E)
        ax = fig.add_axes([left + j * (w + gap), bot, w, top - bot])
        ax.set_xlim(*xlim); ax.set_ylim(ylo, yhi)
        ax.axvspan(xlim[0], -tol, color=V.GRID, alpha=0.55, lw=0, zorder=0)
        ax.axvline(-tol, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ax.axhline(0, color=V.INK3, lw=0.6, zorder=1)
        def clip(path):
            """Keep the path inside the x-limits, cutting it at the boundary by linear interpolation."""
            out = []
            for (xa, ya), (xb, yb) in zip(path, path[1:] + [path[-1]]):
                if xlim[0] <= xa <= xlim[1]:
                    out.append((xa, ya))
                for edge in xlim:
                    if (xa - edge) * (xb - edge) < 0:
                        out.append((edge, ya + (yb - ya) * (edge - xa) / (xb - xa)))
            return out
        for m, z in (("rand", 2), ("temp", 3), ("minp", 3), ("steer", 4)):
            xs, ys = zip(*clip(P[m]))
            ax.plot(xs, ys, color=col[m], lw=1.0 if m == "rand" else 1.5, zorder=z, clip_on=True,
                    marker="o", ms=1.8 if m != "minp" else 0, mew=0)
        for m in ("steer", "temp", "minp"):
            o = E["operating_points"][m]
            ax.plot([100 * o["dvm"]], [o["gain"]], marker="o", ms=5.0, mfc="white", mec=col[m], mew=1.2, zorder=6)
        bx, by = 100 * (E["vm_base"]["test"] - E["vm_post"]["test"]), E["logn1_base"]["test"] - E["logn1_post"]["test"]
        if xlim[0] <= bx <= xlim[1]:
            ax.plot([bx], [by], marker="*", ms=7, color=V.STAGE["base"], mec=V.INK2, mew=0.4, zorder=5)
        else:
            ax.annotate("", xy=(xlim[0] + 0.2, by), xytext=(xlim[0] + 1.4, by),
                        arrowprops=dict(arrowstyle="-|>", color=V.STAGE["base"], lw=0.9))
        if band is None:
            ax.set_xticks([-12, -8, -4, -2, 0]); ax.set_xticklabels(["−12", "−8", "−4", "−2", "0"])
        else:
            ax.set_xticks([-12, -8, -4, 0]); ax.set_xticklabels(["−12", "−8", "−4", "0"])
        ax.grid(True, axis="y"); ax.grid(False, axis="x")
        if n <= 3:
            ax.set_xlabel("valid-mass change (points)", fontsize=V.FS_TEXT, color=V.INK2, labelpad=2)
        else:
            ax.set_xticks([-12, -8, -4, 0]); ax.set_xticklabels(["−12", "−8", "−4", "0"])
        if j == 0:
            ax.set_ylabel("gain in log $N_1$ (nats)", fontsize=V.FS_LABEL, color=V.INK2)
        else:
            ax.set_yticklabels([])
        V.fig_title(fig, ax, "abcdefgh"[j], _family_title(f), y=top + 0.06 * kv)
    if n > 3:
        fig.text((left + right) / 2, 0.035 * kv, "valid-mass change (points)", ha="center", va="bottom",
                 fontsize=V.FS_TEXT, color=V.INK2)
    short = band is not None
    V.legend_grid(fig, 0.008, 1 - 0.042 * kv, [
        [("line", "steering (α)" if short else "steering along the registered direction (α)", dict(color=col["steer"], lw=1.5)),
         ("line", "temperature (T)", dict(color=col["temp"], lw=1.5)),
         ("line", "min-p with T (best)" if short else "min-p with T, upper envelope", dict(color=col["minp"], lw=1.5))],
        [("line", "random directions (α)" if short else "random directions, same norm (α)", dict(color=col["rand"], lw=1.0, marker="o", ms=1.8, mew=0)),
         ("marker", "operating point" if short else "operating point, chosen on held-out tasks", dict(marker="o", ms=4.4, mfc="white", mec=V.INK,
                                                                      mew=1.1)),
         ("marker", "base model", dict(marker="*", ms=6.5, color=V.STAGE["base"], mec=V.INK2, mew=0.4))],
        [("line", f"valid-mass tolerance (−{tol:.0f} pt)", dict(color=V.INK3, lw=0.7, ls=(0, (1, 1.5)))),
         ("patch", "outside the tolerance", dict(color=V.GRID, alpha=0.55, lw=0))]],
        row_step=0.07 * kv, handle_pt=11, gap_pt=8)
    if band is not None:
        fb = [x for x in ("olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b") if x in band]
        axd = fig.add_axes([0.792, bot, 0.118, top - bot])
        xmax = np.ceil(max(max(band[x]["W"], band[x]["alt_max"]["est"], band[x]["inv"]["est"]) for x in fb) + 0.4)
        axd.set_xlim(0, xmax); axd.set_ylim(len(fb) - 0.45, -0.55)
        for y, x in enumerate(fb):
            E = band[x]
            axd.add_patch(plt.Rectangle((0, y - 0.30), E["W"], 0.60, facecolor=V.tint(col["minp"], 0.55), lw=0,
                                        zorder=1, gid="decor"))
            axd.plot([E["W"], E["W"]], [y - 0.30, y + 0.30], color=col["minp"], lw=1.2, zorder=3, gid="decor")
            axd.plot([E["alt_med"]["est"], E["alt_max"]["est"]], [y - 0.10, y - 0.10], color=V.STAGE["final"], lw=1.3,
                     solid_capstyle="butt", zorder=4)
            axd.plot([E["alt_med"]["est"]], [y - 0.10], marker="o", ms=4.0, mfc=V.STAGE["final"], mec="white", mew=0.5,
                     zorder=5, ls="none")
            axd.plot([E["alt_max"]["est"]], [y - 0.10], marker="|", ms=5.0, color=V.STAGE["final"], mew=1.2, zorder=5,
                     ls="none")
            axd.plot([E["inv"]["est"]], [y + 0.13], marker="X", ms=4.2, mfc=INVALID, mec="white", mew=0.4, zorder=5,
                     ls="none")
            yf = fig.transFigure.inverted().transform(axd.transData.transform((0, y)))[1]
            fig.text(0.786, yf, _family_title(x), ha="right", va="center_baseline", fontsize=V.FS_TEXT, color=V.INK)
            fig.text(0.948, yf, f"{100 * E['kept']['est']:.0f}", ha="right", va="center_baseline", fontsize=V.FS_TEXT,
                     color=V.INK)
            fig.text(0.992, yf, f"{100 * E['inv_in']['est']:.0f}", ha="right", va="center_baseline", fontsize=V.FS_TEXT,
                     color=V.INK)
        fig.text(0.948, top + 0.012 * kv, "alt.", ha="right", va="bottom", fontsize=V.FS_TEXT, color=V.INK2)
        fig.text(0.992, top + 0.012 * kv, "inv.", ha="right", va="bottom", fontsize=V.FS_TEXT, color=V.INK2)
        axd.set_yticks([])
        axd.tick_params(labelsize=V.FS_TEXT)
        axd.grid(True, axis="x"); axd.grid(False, axis="y")
        axd.spines["left"].set_visible(False); axd.spines["bottom"].set_color(V.INK3)
        axd.set_xlabel("nats below the top token", fontsize=V.FS_TEXT, color=V.INK2, labelpad=2)
        V.fig_title(fig, axd, "d", "Where the band falls", y=top + 0.06 * kv, dx_in=-0.62)
        V.legend_grid(fig, 0.693, 1 - 0.042 * kv, [
            [("patch", "min-p band", dict(facecolor=V.tint(col["minp"], 0.55), lw=0)),
             ("marker", "invalid token", dict(marker="X", ms=4.2, mfc=INVALID, mec="white", mew=0.4))],
            [("line", "alternatives: median to farthest", dict(color=V.STAGE["final"], lw=1.3, marker="o", ms=3.6,
                                                               mfc=V.STAGE["final"], mec="white", mew=0.5))],
            [("marker", "alt., inv.: % inside the band", dict(marker="s", ms=0.1, color="white"))]],
            row_step=0.07 * kv, handle_pt=10, gap_pt=6)
    return V.save(fig, Path(out) / f"{name}.pdf")


# ----------------------------------------------------------------------------------------------- Figure 1 (teaser)
INVALID = "#b4364a"   # a valid-set outsider (the most likely invalid continuation); used only in Figure 1


def fig_teaser(example: dict, fams: dict, out: Path, order=("olmo2_1b", "olmo2_7b", "olmo2_13b", "olmo2_32b",
                                                              "olmo3_7b", "tulu3_8b", "qwen25_7b", "gemma2_9b")):
    """Figure 1. (a) One prompt: the probability of each valid answer's first token in the base and the post-trained
    model (dumbbells, base to post), with the most likely invalid continuation as its own row and as a guide line.
    (b) All eight families, 28 new tasks: mean log-probability margin between the most likely valid answer and the
    alternatives, base to post. (c) Share of prompts where every alternative is more likely than every invalid token.
    example: {"family", "question", "answers": [(label, p_base, p_post)], "invalid": (label, p_base, p_post),
              "neff": (base, post)}; fams: family -> {"margin": (base, post), "separable": (base, post)}."""
    plt = V.setup()
    from matplotlib.patches import FancyArrowPatch
    FW, FH = V.TEXT_W, 2.03
    kv = 2.42 / FH      # vertical offsets were laid out at a height of 2.42 in; margins keep their size in inches
    fig = plt.figure(figsize=(FW, FH))
    cb, cp = V.STAGE["base"], V.STAGE["final"]
    bot, top = 0.19 * kv, 1 - 0.26 * kv
    # ------------------------------------------------------------------ a
    ax = fig.add_axes([0.118, bot, 0.318, top - bot])
    ans = example["answers"]
    lab_inv, ib, ip = example["invalid"]
    n = len(ans)
    ys = list(range(n)) + [n + 0.55]
    ax.set_xscale("log")
    XL, XH = 4e-4, 1.0
    ax.set_xlim(XL, XH); ax.set_ylim(n + 1.15, -0.65)
    ax.axvline(ip, color=INVALID, lw=0.8, ls=(0, (2.2, 1.6)), zorder=1)
    rows = [(l, a, b, False) for (l, a, b) in ans] + [(lab_inv, ib, ip, True)]
    for (l, pb, pp, inv), y in zip(rows, ys):
        c0 = V.tint(INVALID, 0.55) if inv else cb
        c1 = INVALID if inv else cp
        ax.plot([pb, pp], [y, y], color=V.tint(c1, 0.72), lw=2.6, solid_capstyle="round", zorder=2)
        if abs(np.log10(pp) - np.log10(pb)) > 0.22:
            ax.add_patch(FancyArrowPatch((pb, y), (pp, y), arrowstyle="-|>", mutation_scale=6.5, lw=0,
                                         color=V.tint(c1, 0.25), shrinkA=3.2, shrinkB=3.4, zorder=3))
        ax.plot([pb], [y], marker="o", ms=4.6, mfc=c0, mec="white", mew=0.7, zorder=4)
        ax.plot([pp], [y], marker="o", ms=4.6, mfc=c1, mec="white", mew=0.7, zorder=5)
    ax.axhline(n - 0.2 + 0.275, color=V.GRID, lw=0.8, zorder=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(INVALID if r[3] else V.INK)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(["0.1%", "1%", "10%", "100%"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.grid(True, axis="x"); ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("probability of the answer's first token", fontsize=V.FS_TEXT, color=V.INK2, labelpad=2)
    nb, np_ = example["neff"]
    fig.text(ax.get_position().x1, top + 0.085 * kv, f"effective answers {nb:.1f} → {np_:.1f}", ha="right", va="top",
             fontsize=V.FS_TEXT, color=V.INK, fontweight="medium")
    V.fig_title(fig, ax, "a", "One prompt, " + _family_title(example["family"]), y=top + 0.165 * kv, dx_in=-0.68)
    fig.text(ax.get_position().x0 - 0.68 / FW, top + 0.085 * kv, f"“{example['question']}”", ha="left", va="top",
             fontsize=V.FS_TEXT, color=V.INK2, style="italic")
    # ------------------------------------------------------------------ b, c
    fy = {f: i for i, f in enumerate(order)}
    for k, (x0, w, key, xl, ticks, labs, xlabel, title) in enumerate((
            (0.572, 0.19, "margin", (0, 5.4), [0, 1, 2, 3, 4, 5], ["0", "1", "2", "3", "4", "5"],
             "nats below the most likely valid answer", "Margin to the top answer"),
            (0.795, 0.17, "separable", (0, 100), [0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"],
             "% of prompts", "Cleanly separable"))):
        ax2 = fig.add_axes([x0, bot, w, top - bot])
        ax2.set_xlim(*xl); ax2.set_ylim(len(order) - 0.4, -0.6)
        for f in order:
            y = fy[f]
            vb, vp = fams[f][key]
            if key == "separable":
                vb, vp = 100 * vb, 100 * vp
            ax2.plot([vb, vp], [y, y], color=V.tint(cp, 0.72), lw=2.6, solid_capstyle="round", zorder=2)
            if abs(vp - vb) > 0.06 * (xl[1] - xl[0]):
                ax2.add_patch(FancyArrowPatch((vb, y), (vp, y), arrowstyle="-|>", mutation_scale=6.5, lw=0,
                                              color=V.tint(cp, 0.25), shrinkA=3.2, shrinkB=3.4, zorder=3))
            ax2.plot([vb], [y], marker="o", ms=4.6, mfc=cb, mec="white", mew=0.7, zorder=4)
            ax2.plot([vp], [y], marker="o", ms=4.6, mfc=cp, mec="white", mew=0.7, zorder=5)
        ax2.set_yticks(range(len(order)))
        ax2.set_yticklabels([_family_title(f) for f in order] if k == 0 else [])
        ax2.tick_params(axis="y", length=0, pad=3)
        ax2.set_xticks(ticks); ax2.set_xticklabels(labs)
        ax2.grid(True, axis="x"); ax2.grid(False, axis="y")
        ax2.spines["left"].set_visible(False)
        ax2.set_xlabel(xlabel, fontsize=V.FS_TEXT, color=V.INK2, labelpad=2, linespacing=1.05)
        V.fig_title(fig, ax2, "bc"[k], title, y=top + 0.165 * kv, dx_in=-0.62 if k == 0 else 0.0)
    fig.text(0.572 - 0.62 / FW, top + 0.085 * kv, "eight families, 28 confirmation tasks", ha="left", va="top",
             fontsize=V.FS_TEXT, color=V.INK2, style="italic")
    fig.text(0.795, top + 0.085 * kv, "every alternative above\nevery invalid token", ha="left", va="top", linespacing=1.05,
             fontsize=V.FS_TEXT, color=V.INK2, style="italic")
    V.legend_row(fig, 0.5, 1 - 0.032 * kv, [
        ("marker", "base model", dict(marker="o", ms=4.6, mfc=cb, mec="white", mew=0.7)),
        ("marker", "post-trained model", dict(marker="o", ms=4.6, mfc=cp, mec="white", mew=0.7)),
        ("marker", "invalid answer", dict(marker="o", ms=4.6, mfc=INVALID, mec="white", mew=0.7)),
        ("line", "most likely invalid token, post-trained", dict(color=INVALID, lw=0.8, ls=(0, (2.2, 1.6))))],
        handle_pt=11, gap_pt=12, ha="center")
    return V.save(fig, Path(out) / "fig_teaser.pdf")


A11_FAM_MARK = {"olmo2_7b": "o", "tulu3_8b": "s", "qwen25_7b": "D", "olmo3_7b": "^", "olmo2_1b": "v"}
A11_FAM_NAME = {"olmo2_7b": "OLMo 2 7B", "tulu3_8b": "Tülu 3 8B", "qwen25_7b": "Qwen2.5 7B", "olmo3_7b": "Olmo 3 7B",
                "olmo2_1b": "OLMo 2 1B"}


def fig_a11(S: dict, G: dict, out: Path, context="base", name="fig_a11"):
    """A11: complete sampled answers at the A8 operating points.
    a: per family, the paired gain in sampled-answer diversity over the post-trained model (task means, 95% task
       intervals) for steering, temperature and min-p with temperature, with the change in valid samples beside it.
    b: the same gains against the A8 first-token gains (one point per family and method; line y = x)."""
    plt = V.setup()
    col = {"steer": V.MECH["steer"], "temp": V.STAGE["final"], "minp": V.MECH["readout"]}
    lab = {"steer": "steering, A8 operating point", "temp": "temperature, A8 operating point",
           "minp": "min-p with temperature, A8 operating point"}
    meths = ("steer", "temp", "minp")
    fams = [f for f in ("olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b") if f in S["families"]]
    prim = [f for f in fams if f in ("olmo2_7b", "tulu3_8b", "qwen25_7b")]
    ROW, GAPG = 1.0, 0.40
    ys, y = {}, 0.0
    for i, f in enumerate(fams):
        if i and f == "olmo3_7b":
            y += GAPG
        ys[f] = y
        y += ROW
    ymax, ymin = y - ROW + 0.62, -0.62
    FW = V.TEXT_W
    FH = 1.40 + 0.42 * (ymax - ymin)
    fig = plt.figure(figsize=(FW, FH))
    yt = lambda inch: 1 - inch / FH
    bot, top = 0.40 / FH, yt(0.98)
    # ---- panel a
    xa = [0.135, 0.355]
    ax = fig.add_axes([xa[0], bot, xa[1], top - bot])
    lo = min(G[f][m]["gain"]["ci_task"]["lo"] for f in fams for m in meths)
    hi = max(G[f][m]["gain"]["ci_task"]["hi"] for f in fams for m in meths)
    if context == "base" and all("base" in G[f] for f in fams):
        hi = max(hi, max(G[f]["base"]["gain"]["ci_task"]["est"] for f in fams) + 0.02)
    span = hi - lo
    XL, XH = min(-0.05, lo - 0.06 * span), hi + 0.06 * span
    ax.set_xlim(XL, XH); ax.set_ylim(ymax, ymin)
    ax.axvline(0, color=V.INK3, lw=0.7, zorder=1)
    off = {"steer": -0.30, "temp": 0.0, "minp": 0.30}
    for f in fams:
        for m in meths:
            c = G[f][m]["gain"]["ci_task"]
            yy = ys[f] + off[m]
            ax.plot([c["lo"], c["hi"]], [yy, yy], color=V.tint(col[m], 0.25), lw=1.6, solid_capstyle="round",
                    zorder=2)
            ax.plot([c["est"]], [yy], marker="o", ms=4.0, color=col[m], mec="white", mew=0.6, zorder=3)
    show_base = context == "base" and all("base" in G[f] for f in fams)
    if show_base:
        for f in fams:
            ax.plot([G[f]["base"]["gain"]["ci_task"]["est"]], [ys[f]], marker="*", ms=7.5, color=V.STAGE["base"],
                    mec=V.INK2, mew=0.4, zorder=4, ls="none")
    ax.set_yticks([ys[f] for f in fams])
    ax.set_yticklabels([A11_FAM_NAME[f] for f in fams], fontsize=V.FS_LABEL)
    ax.tick_params(axis="y", length=0, pad=4)
    if len(prim) < len(fams):
        ysep = ys["olmo3_7b"] - GAPG / 2 - ROW / 2
        ax.axhline(ysep, color=V.GRID, lw=0.8, zorder=0)
        ax.text(-0.012, ysep + 0.1, "reported only", transform=ax.get_yaxis_transform(), ha="right", va="top",
                fontsize=V.FS_TEXT, color=V.INK3, style="italic")
    ax.set_xlabel("gain in sampled-answer diversity, log $\\hat N_1$ (nats)", fontsize=V.FS_LABEL)
    V.soften(ax, grid_axis="x")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    # valid-sample column
    tr = ax.get_yaxis_transform()
    cx = 1.0 + 0.30 / (xa[1] * FW)
    ax.text(cx, ymin + 0.02, "Δvalid (pt)", transform=tr, ha="right", va="bottom", fontsize=V.FS_TEXT, color=V.INK2)
    for f in fams:
        for m in meths:
            v = G[f][m]["dvalid"]["ci_task"]["est"]
            s = f"{v:+.1f}".replace("-", "−") if round(v, 1) != 0 else "0.0"
            ax.text(cx, ys[f] + off[m], s, transform=tr, ha="right", va="center", fontsize=V.FS_TEXT, color=V.INK)
    V.fig_title(fig, ax, "a", "Gain in complete sampled answers", y=top + 0.30 / FH)
    # ---- panel b
    pb = [0.655, bot, 0.33 * FH / FW * 0 + (top - bot) * FH / FW, top - bot]
    pb[2] = min(pb[2], 0.985 - pb[0])
    bx = fig.add_axes(pb)
    pts = [(S["families"][f]["first_token_gain"][m], G[f][m]["gain"]["ci_task"]["est"]) for f in fams for m in meths]
    vmax = max(max(p) for p in pts) * 1.1 + 0.02
    vmin = min(-0.04, min(min(p) for p in pts) - 0.03,
               min(G[f][m]["gain"]["ci_task"]["lo"] for f in fams for m in meths) - 0.02)
    bx.set_xlim(vmin, vmax); bx.set_ylim(vmin, vmax)
    bx.plot([vmin, vmax], [vmin, vmax], color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    for f in fams:
        for m in meths:
            x0 = S["families"][f]["first_token_gain"][m]
            c = G[f][m]["gain"]["ci_task"]
            bx.plot([x0, x0], [c["lo"], c["hi"]], color=V.tint(col[m], 0.25), lw=1.2, zorder=2,
                    solid_capstyle="round")
            bx.plot([x0], [c["est"]], marker=A11_FAM_MARK[f], ms=4.0, color=col[m], mec="white", mew=0.5, zorder=3)
    bx.set_xlabel("A8 first-token gain (nats)", fontsize=V.FS_LABEL)
    bx.set_ylabel("sampled-answer gain (nats)", fontsize=V.FS_LABEL)
    V.soften(bx, grid_axis="both")
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    rhos = [S["families"][f]["agreement_spearman"] for f in fams]
    bx.text(0.04, 0.97, f"Spearman ρ over the unedited\nmodel and the three methods,\nper family: {min(rhos):.2f} to {max(rhos):.2f}", transform=bx.transAxes,
            ha="left", va="top", fontsize=V.FS_TEXT, color=V.INK, linespacing=1.3)
    V.fig_title(fig, bx, "b", "First-token gain against sampled gain", y=top + 0.30 / FH, dx_in=-0.42)
    # ---- legends
    V.legend_grid(fig, 0.008, yt(0.12), [
        [("marker", lab[m], dict(marker="o", ms=4.0, color=col[m], mec="white", mew=0.6)) for m in meths],
        [("line", "95% task-resampling interval", dict(color=V.tint(V.INK2, 0.3), lw=1.6)),
         ("line", "y = x (b)", dict(color=V.INK3, lw=0.7, ls=(0, (1, 1.5))))]
        + ([("marker", "base model (a): the whole gap", dict(marker="*", ms=7.0, color=V.STAGE["base"], mec=V.INK2,
                                                            mew=0.4))] if context == "base" else [])],
        row_step=0.18 / FH, handle_pt=10, gap_pt=10)
    fig.text(0.008, yt(0.48), "Family (marker in b):", ha="left", va="center_baseline", fontsize=V.FS_TEXT,
             color=V.INK2)
    V.legend_row(fig, 0.155, yt(0.48), [
        ("marker", A11_FAM_NAME[f], dict(marker=A11_FAM_MARK[f], ms=3.8, mfc="white", mec=V.INK, mew=0.8,
                                         ls="none")) for f in fams], handle_pt=8, gap_pt=10)
    return V.save(fig, Path(out) / f"{name}.pdf")


def fig_h2c_probe(R: dict, S: dict, out: Path, name="fig_h2c_probe"):
    """H2c probes (amendments H2c.1, H2c.2). One panel per family (columns) and format (rows): per-layer accuracy of
    decoding the prefix condition from the decision-position residual (solid) and from the logit-lens
    log-probabilities of the valid first tokens (dashed), base and post-trained model; the permutation null below.
    R: family -> raw h2c json; S: summary_h2bc.json."""
    plt = V.setup()
    fams = [f for f in ("olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b") if f in R]
    ctxs = (("base", "completion format"), ("chat", "plain chat format"))
    cb, cp = V.STAGE["base"], V.STAGE["final"]
    FW, FH = V.TEXT_W, 3.75
    fig = plt.figure(figsize=(FW, FH))
    left, right, gap = 0.085, 0.99, 0.018
    pw = (right - left - gap * (len(fams) - 1)) / len(fams)
    top, rowh, rgap = 0.75, 0.25, 0.135
    axes = {}
    for r, (ctx, ctxname) in enumerate(ctxs):
        y0 = top - rowh - r * (rowh + rgap)
        for c, f in enumerate(fams):
            ax = fig.add_axes([left + c * (pw + gap), y0, pw, rowh])
            axes[(ctx, f)] = ax
            P, L = R[f]["probe"], R[f]["probe_lens"]
            lay = lambda X: sorted([k for k in X if k.isdigit()], key=int)
            n = len(lay(P[f"base|{ctx}"]))
            dep = lambda k: int(k) / (n - 1)
            nullq = max(max(X[k]["null_q99"] for k in lay(X)) for X in
                        (P[f"base|{ctx}"], P[f"post|{ctx}"], L[f"base|{ctx}"], L[f"post|{ctx}"]))
            chance = P[f"post|{ctx}"][lay(P[f"post|{ctx}"])[0]]["chance"]
            ax.axhspan(0, nullq, color=V.GRID, alpha=0.6, lw=0, zorder=0)
            ax.axhline(chance, color=V.INK3, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
            for X, colr, ls, lw in ((P[f"base|{ctx}"], cb, "-", 1.3), (P[f"post|{ctx}"], cp, "-", 1.3),
                                    (L[f"base|{ctx}"], cb, (0, (3, 1.6)), 1.1), (L[f"post|{ctx}"], cp, (0, (3, 1.6)), 1.1)):
                ks = lay(X)
                ax.plot([dep(k) for k in ks], [X[k]["acc"] for k in ks], color=colr, ls=ls, lw=lw, zorder=3,
                        solid_capstyle="round")
            ax.set_xlim(-0.03, 1.03); ax.set_ylim(0, 1.36)
            ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
            ax.set_yticks([0, 0.5, 1])
            if c:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("probe accuracy", fontsize=V.FS_LABEL)
            V.soften(ax, grid_axis="y")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 0:
                ax.set_title(A11_FAM_NAME[f], fontsize=V.FS_LABEL, color=V.INK, pad=3)
            # final-layer lens accuracy, base -> post
            fb, fp = L[f"base|{ctx}"][lay(L[f"base|{ctx}"])[-1]]["acc"], L[f"post|{ctx}"][lay(L[f"post|{ctx}"])[-1]]["acc"]
            s = f"lens at output {fb:.2f} → {fp:.2f}"
            if S["h2c"][f][ctx]["present_but_overridden"]:
                s = "H2c criterion met\n" + s
            ax.text(0.02, 1.05, s, transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                    fontsize=V.FS_TEXT, color=V.INK, linespacing=1.25)
        V.fig_title(fig, axes[(ctx, fams[0])], "ab"[r], f"Prefix decodability, {ctxname}",
                    y=top - r * (rowh + rgap) + (0.10 if r == 0 else 0.072),
                    dx_in=-0.42)
    fig.text((left + right) / 2, 0.035, "relative depth (layer / last layer)", ha="center", va="bottom",
             fontsize=V.FS_LABEL, color=V.INK)
    V.legend_grid(fig, 0.008, 0.968, [
        [("line", "residual probe, base", dict(color=cb, lw=1.3)),
         ("line", "residual probe, post-trained", dict(color=cp, lw=1.3)),
         ("line", "chance (1 / number of prefixes)", dict(color=V.INK3, lw=0.6, ls=(0, (1, 1.5))))],
        [("line", "logit-lens probe, base", dict(color=cb, lw=1.1, ls=(0, (3, 1.6)))),
         ("line", "logit-lens probe, post-trained", dict(color=cp, lw=1.1, ls=(0, (3, 1.6)))),
         ("patch", "permutation null, 99th percentile (highest layer)", dict(color=V.GRID, alpha=0.6, lw=0))]],
        row_step=0.055, handle_pt=11, gap_pt=10)
    return V.save(fig, Path(out) / f"{name}.pdf")


# ------------------------------------------------------------------------------------- framework schematic
def _shade(hex_color: str, amount: float) -> str:
    """Darken a colour towards black by `amount` in [0, 1]."""
    h = hex_color.lstrip("#")
    r, g, bl = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(round(c * (1 - amount))) for c in (r, g, bl))


def _slab(ax, x, y, w, h, d, face, edge=None, lw=0.5, z=2):
    """An extruded box seen from the upper right: front face (x, y, w, h), depth d (inches). Decoration."""
    from matplotlib.patches import Polygon
    dx, dy = 0.62 * d, 0.42 * d
    edge = edge or _shade(face, 0.30)
    top = [(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    side = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    for pts, col in ((side, _shade(face, 0.22)), (top, V.tint(face, 0.35)), (front, face)):
        ax.add_patch(Polygon(pts, closed=True, facecolor=col, edgecolor=edge, lw=lw, zorder=z, gid="decor",
                             joinstyle="round"))


def _arrow(ax, p, q, color, lw=1.1, rad=0.0, z=6, head=5.0):
    from matplotlib.patches import FancyArrowPatch
    a = FancyArrowPatch(p, q, arrowstyle=f"-|>,head_length={head * 0.6},head_width={head * 0.32}", color=color, lw=lw,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z, mutation_scale=1.0,
                        joinstyle="round", capstyle="round")
    ax.add_patch(a)
    return a


def fig_framework(cells: dict, ruler: dict, out: Path, name="fig_framework"):
    """Schematic of the study in three steps that share one question.
    a  Where: the 2x2 of weights and prompt format; cells = {'base|base', 'base|chat', 'post|base', 'post|chat'} ->
       mean effective number of answers of one family (real numbers).
    b  What: one residual state of the post-trained model is edited, by copying the base model's state or by adding
       one direction.
    c  So what: one real prompt on a log-probability ruler (nats below the preferred answer), base and post-trained,
       and the band that min-p keeps at its operating point. ruler = {"base": {"valid": {name: margin}, "invalid":
       margin}, "post": {...}, "W": band width in nats}."""
    plt = V.setup()
    FW, FH = V.TEXT_W, 2.36
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.set_aspect("equal"); ax.axis("off")
    cb, cp = V.STAGE["base"], V.STAGE["final"]
    c_fmt, c_wt, c_st, c_dec = V.MECH["context"], V.MECH["weights"], V.MECH["steer"], V.MECH["readout"]
    T = dict(fontsize=V.FS_TEXT, color=V.INK, zorder=8)
    L = dict(fontsize=V.FS_LABEL, color=V.INK, zorder=8)
    ytitle = FH - 0.07

    def title(x, letter, s):
        t = ax.text(x, ytitle, letter, fontsize=V.FS_TITLE, fontweight="bold", color=V.INK, ha="left", va="top")
        fig.canvas.draw()
        w = t.get_window_extent().width / fig.dpi
        ax.text(x + w + 0.065, ytitle, s, fontsize=V.FS_TITLE, fontweight="medium", color=V.INK, ha="left", va="top")

    # ------------------------------------------------------------------ a: where
    xa = 0.06
    title(xa, "a", "Where: format or weights?")
    tw, th, td = 0.54, 0.46, 0.15
    cx = [xa + 0.58, xa + 1.25]
    ry = [1.20, 0.50]
    ax.text(cx[0] + tw / 2, 1.90, "completion\nformat", ha="center", va="center", linespacing=1.15, **T)
    ax.text(cx[1] + tw / 2, 1.90, "chat\nformat", ha="center", va="center", linespacing=1.15, **T)
    ax.text(xa + 0.52, ry[0] + th / 2, "base\nweights", ha="right", va="center", linespacing=1.15, **T)
    ax.text(xa + 0.52, ry[1] + th / 2, "post-trained\nweights", ha="right", va="center", linespacing=1.15, **T)
    for r, wk in enumerate(("base", "post")):
        for c, fk in enumerate(("base", "chat")):
            face = V.tint(cb, 0.45) if wk == "base" else cp
            ink = V.INK if wk == "base" else "white"
            _slab(ax, cx[c], ry[r], tw, th, td, face)
            ax.text(cx[c] + tw / 2, ry[r] + th * 0.60, f"{cells[wk + '|' + fk]:.1f}", ha="center", va="center",
                    fontsize=V.FS_TITLE, fontweight="bold", color=ink, zorder=8)
            ax.text(cx[c] + tw / 2, ry[r] + th * 0.22, "answers", ha="center", va="center", fontsize=V.FS_TEXT,
                    color=ink, zorder=8)
    # format (horizontal) and weight (vertical) effects
    yf = 0.30
    _arrow(ax, (cx[0] + 0.05, yf), (cx[1] + tw - 0.05, yf), c_fmt, lw=1.3)
    ax.text((cx[0] + cx[1] + tw) / 2, yf - 0.065, "format share", ha="center", va="top", fontsize=V.FS_TEXT,
            color=V.INK, zorder=8)
    xw = cx[1] + tw + 0.21
    _arrow(ax, (xw, ry[0] + th - 0.02), (xw, ry[1] + 0.02), c_wt, lw=1.3)
    ax.text(xw + 0.07, (ry[0] + th + ry[1]) / 2, "weight share", ha="left", va="center", rotation=90,
            rotation_mode="anchor", fontsize=V.FS_TEXT, color=V.INK, zorder=8).set_ha("center")

    # ------------------------------------------------------------------ b: what
    xb = 2.30
    title(xb, "b", "What: edit one internal state")
    sw, sh, sg, sd, n = 0.52, 0.115, 0.055, 0.19, 5
    xs = {"base": xb + 0.14, "post": xb + 1.06}
    y0 = 0.56
    k_edit = 3
    for key, face in (("base", V.tint(cb, 0.30)), ("post", V.tint(cp, 0.12))):
        for k in range(n):
            f = face
            if k == k_edit:
                f = V.tint(c_wt, 0.55) if key == "base" else V.tint(c_st, 0.35)
            _slab(ax, xs[key], y0 + k * (sh + sg), sw, sh, sd, f, lw=0.45, z=2 + k)
        ax.text(xs[key] + sw / 2 + 0.06, y0 - 0.10, "base model" if key == "base" else "post-trained model",
                ha="center", va="top", **T)
    ye = y0 + k_edit * (sh + sg) + sh / 2
    ax.text(xs["base"] - 0.07, y0 + 2 * (sh + sg) + sh / 2, "layers", ha="center", va="center", rotation=90,
            fontsize=V.FS_TEXT, color=V.INK2, zorder=8)
    # copy: base state -> post state
    _arrow(ax, (xs["base"] + sw + 0.15, ye + 0.03), (xs["post"] - 0.03, ye + 0.03), c_wt, lw=1.3)
    # steer: a direction added from the right
    xv = xs["post"] + sw + 0.15
    _arrow(ax, (xv + 0.27, ye + 0.03), (xv + 0.01, ye + 0.03), c_st, lw=1.3)
    ax.text(xv + 0.31, ye + 0.03, "v", ha="left", va="center", fontsize=V.FS_LABEL, fontweight="bold",
            fontstyle="italic", color=c_st, zorder=8)
    # legend of the two edits
    yl = 1.93
    _arrow(ax, (xb + 0.02, yl), (xb + 0.24, yl), c_wt, lw=1.3)
    ax.text(xb + 0.30, yl, "copy the base model's state", ha="left", va="center", **T)
    _arrow(ax, (xb + 0.02, yl - 0.17), (xb + 0.24, yl - 0.17), c_st, lw=1.3)
    ax.text(xb + 0.30, yl - 0.17, "add one direction v, learned on other tasks", ha="left", va="center", **T)
    ax.text(xb + 0.98, 0.16, "hidden if half of the gap returns, the answers\nstay valid, and the controls do not do the same", ha="center",
            va="center", linespacing=1.2, fontsize=V.FS_TEXT, color=V.INK, zorder=8)

    # ------------------------------------------------------------------ c: so what (real data)
    xc = 4.62
    title(xc, "c", "So what: decode in a band")
    W = ruler["W"]
    names = sorted(ruler["base"]["valid"], key=lambda n_: ruler["base"]["valid"][n_])
    top_nats = max(max(ruler[k_]["valid"].values()) for k_ in ("base", "post"))
    top_nats = max(top_nats, ruler["post"]["invalid"], W) + 0.5
    y_top = 1.62
    per = (y_top - 0.36) / top_nats                 # inches per nat
    yy = lambda nats: y_top - per * nats
    xr = {"base": xc + 0.46, "post": xc + 0.90}
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((xr["post"] - 0.13, yy(W)), 0.26, per * W + 0.07, facecolor=V.tint(c_dec, 0.55),
                           edgecolor="none", zorder=1, gid="decor"))
    ax.plot([xr["post"] - 0.13, xr["post"] + 0.13], [yy(W), yy(W)], color=c_dec, lw=1.0, zorder=3, gid="decor")
    for key, col in (("base", cb), ("post", cp)):
        ax.plot([xr[key], xr[key]], [yy(top_nats), yy(-0.3)], color=V.INK3, lw=0.6, zorder=2, gid="decor")
        vals = [ruler[key]["valid"][n_] for n_ in names]
        ax.plot([xr[key]] * (len(vals) - 1), [yy(a) for a in vals[1:]], marker="o", ms=4.2, color=col, mec="white",
                mew=0.5, zorder=6, ls="none")
        ax.plot([xr[key]], [yy(vals[0])], marker="o", ms=5.2, color=V.INK, mec="white", mew=0.5, zorder=7, ls="none")
        ax.plot([xr[key]], [yy(ruler[key]["invalid"])], marker="X", ms=4.4, color=INVALID, mec="white", mew=0.4,
                zorder=6, ls="none")
        ax.text(xr[key], yy(-0.95), "base" if key == "base" else "post-trained", ha="center", va="center", **T)
    for n_ in names[1:]:                            # the same answer in the two models
        ax.plot([xr["base"] + 0.05, xr["post"] - 0.05], [yy(ruler["base"]["valid"][n_]), yy(ruler["post"]["valid"][n_])],
                color=V.tint(V.INK3, 0.35), lw=0.5, zorder=2, gid="decor")
    for t in range(0, int(top_nats) + 1, 2):
        ax.plot([xr["base"] - 0.17, xr["base"] - 0.13], [yy(t), yy(t)], color=V.INK3, lw=0.6, gid="decor")
        ax.text(xr["base"] - 0.20, yy(t), str(t), ha="right", va="center", fontsize=V.FS_TEXT, color=V.INK2, zorder=8)
    ax.text(xc + 0.06, yy(top_nats / 2), "nats below the\npreferred answer", ha="center", va="center", rotation=90,
            linespacing=1.15, fontsize=V.FS_TEXT, color=V.INK2, zorder=8)
    xt = xr["post"] + 0.19
    cut = [n_ for n_ in names if ruler["post"]["valid"][n_] > W]
    ax.text(xt, yy(min(1.6, W / 3)), "min-p keeps\nthis band", ha="left", va="center", linespacing=1.15, **T)
    if ruler["post"]["invalid"] <= W:
        ax.text(xt, yy(ruler["post"]["invalid"]) + 0.035, "invalid, kept", ha="left", va="center", **T)
    if cut:
        ax.text(xt, yy(max(ruler["post"]["valid"][n_] for n_ in cut)) - 0.035, "valid, cut", ha="left", va="center", **T)
    yl = 2.00
    for i, (mk, col, ms, s) in enumerate((("o", V.INK, 5.0, "preferred"), ("o", cp, 4.2, "other valid"),
                                           ("X", INVALID, 4.4, "invalid"))):
        x0 = xc + 0.05 + [0, 0.56, 1.18][i]
        ax.plot([x0], [yl], marker=mk, ms=ms, color=col, mec="white", mew=0.4, ls="none", zorder=6)
        ax.text(x0 + 0.07, yl, s, ha="left", va="center", **T)
    return V.save(fig, Path(out) / f"{name}.pdf")


# ------------------------------------------------------------------------------------- A12 (exploratory): margin
A12_LINES = [("olmo2_1b", "instruct", "OLMo 2 1B"), ("olmo2_7b", "instruct", "OLMo 2 7B"),
             ("olmo2_13b", "instruct", "OLMo 2 13B"), ("olmo2_32b", "instruct", "OLMo 2 32B"),
             ("tulu3_8b", "tulu", "Tülu 3 8B"), ("olmo3_7b", "instruct", "Olmo 3 Instruct"),
             ("olmo3_7b", "think", "Olmo 3 Think")]
A12_RLZ = [("rlzero_general", "General"), ("rlzero_if", "IF"), ("rlzero_mix", "Mix"), ("rlzero_code", "Code"),
           ("rlzero_math", "Math")]


def fig_a12(S: dict, op_alpha: dict, out: Path, name="fig_a12"):
    """A12 (exploratory): the margin of the alternatives, in nats below the preferred answer.
    a: per family, the margin on the 28 confirmation tasks (completion format) when alpha times the A6 direction is
       added to the post-trained model, against random directions of the same norm; the most likely invalid token;
       the base model's margin as a reference line; the A8 operating point is ringed.
    b, c: the margin at each checkpoint of a pipeline (completion and chat format).
    d: the increase over the base model in the five Olmo 3 RL-Zero runs."""
    plt = V.setup()
    c_st, c_rd, c_b, c_p = V.MECH["steer"], V.CONTROL["random"], V.STAGE["base"], V.STAGE["final"]
    fams = [f for f in ("olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b") if f in S["steer"]]
    FW, FH = V.TEXT_W, 3.72
    fig = plt.figure(figsize=(FW, FH))
    yt = lambda inch: 1 - inch / FH
    # ---------------------------------------------------------------- a: dose response, small multiples
    alphas = [0.5, 1.0, 1.25, 2.0]
    key = lambda a: f"{a:g}"
    top, bot = yt(0.70), yt(1.72)
    x0, x1, gap = 0.068, 0.995, 0.012
    w = (x1 - x0 - gap * (len(fams) - 1)) / len(fams)
    ymax = 0.0
    for f in fams:
        c = S["steer"][f]["base|confirm"]
        ymax = max([ymax, c["post"]["inv_margin"]["est"], c["post"]["margin"]["hi"]]
                   + [c[f"rand_a{key(a)}"]["margin"]["est"] for a in alphas])
    ymax = np.ceil(ymax * 1.04)
    axs = []
    for i, f in enumerate(fams):
        ax = fig.add_axes([x0 + i * (w + gap), bot, w, top - bot]); axs.append(ax)
        c = S["steer"][f]["base|confirm"]
        xs = [0.0] + alphas
        get = lambda pre, m, fld="est": [c["post"][m][fld]] + [c[f"{pre}_a{key(a)}"][m][fld] for a in alphas]
        ax.axhline(c["base"]["margin"]["est"], color=c_b, lw=1.1, ls=(0, (3, 2)), zorder=2)
        V.ci_band(ax, xs, get("steer", "margin", "lo"), get("steer", "margin", "hi"), c_st)
        ax.plot(xs, get("rand", "margin"), color=c_rd, lw=1.1, marker="o", ms=2.6, mec="white", mew=0.4, zorder=3)
        ax.plot(xs, get("steer", "inv_margin"), color=INVALID, lw=1.1, marker="X", ms=3.6, mec="white", mew=0.4,
                zorder=4)
        ax.plot(xs, get("steer", "margin"), color=c_st, lw=1.6, marker="o", ms=3.4, mec="white", mew=0.5, zorder=5)
        a0 = op_alpha[f]
        ax.plot([a0], [c[f"steer_a{key(a0)}"]["margin"]["est"]], marker="o", ms=7.0, mfc="none", mec=V.INK, mew=0.9,
                zorder=6, ls="none")
        ax.set_xlim(-0.12, 2.12); ax.set_ylim(0, ymax)
        ax.set_xticks([0, 1, 2]); ax.set_yticks(np.arange(0, ymax + 0.1, 2))
        ax.tick_params(labelsize=V.FS_TEXT)
        if i:
            ax.set_yticklabels([])
        V.soften(ax)
        ax.set_title(A11_FAM_NAME[f], fontsize=V.FS_LABEL, color=V.INK, pad=2.5)
    axs[0].set_ylabel("nats below the\npreferred answer", fontsize=V.FS_LABEL, linespacing=1.1)
    fig.text((x0 + x1) / 2, yt(1.97), "steering strength α (multiples of the A6 direction; 0 is the unedited post-trained model)",
             fontsize=V.FS_LABEL, color=V.INK, ha="center", va="center")
    V.fig_title(fig, axs[0], "a", "Steering narrows the margin of the alternatives; random directions do not",
                y=yt(0.04), dx_in=-0.36)
    V.legend_grid(fig, x0 - 0.36 / FW, yt(0.27), [[
        ("line", "alternatives, steered", dict(color=c_st, lw=1.6, marker="o", ms=3.4, mec="white", mew=0.5)),
        ("line", "alternatives, random direction of the same norm", dict(color=c_rd, lw=1.1, marker="o", ms=2.6, mec="white", mew=0.4)),
        ("line", "alternatives, base model", dict(color=c_b, lw=1.1, ls=(0, (3, 2))))], [
        ("line", "most likely invalid token, steered", dict(color=INVALID, lw=1.1, marker="X", ms=3.6, mec="white", mew=0.4)),
        ("patch", "95% task interval of the steered margin", dict(facecolor=V.tint(c_st, 0.72), edgecolor="none")),
        ("marker", "A8 operating point", dict(marker="o", ms=7.0, mfc="none", mec=V.INK, mew=0.9))]],
        row_step=0.135 / FH, gap_pt=10.0)
    # ---------------------------------------------------------------- b, c: stages
    top2, bot2 = yt(2.58), yt(3.40)
    stages = ["base", "sft", "dpo", "final"]
    spans = {"b": (0.068, 0.205, "base|confirm", "Along the pipeline, completion format"),
             "c": (0.415, 0.205, "chat|confirm", "Along the pipeline, chat format")}
    hi2 = 0.0
    traj = {}
    for letter, (_, _, cell, _) in spans.items():
        for fam, line, lab in A12_LINES:
            if fam not in S["stage"]:
                continue
            c = S["stage"][fam][cell]
            ys = [c["base"]["margin"]["est"]] + [c[k]["margin"]["est"] for k in S["stage"][fam]["lines"][line]]
            traj[(letter, lab)] = ys; hi2 = max(hi2, max(ys))
    hi2 = np.ceil(hi2 + 0.2)
    for letter, (xl, wd, cell, ttl) in spans.items():
        ax = fig.add_axes([xl, bot2, wd, top2 - bot2])
        items = []
        for fam, line, lab in A12_LINES:
            if (letter, lab) not in traj:
                continue
            ys = traj[(letter, lab)]
            ax.plot(range(4), ys, color=V.INK3, lw=0.8, zorder=2)
            for k, s in enumerate(stages):
                ax.plot([k], [ys[k]], marker="o", ms=3.6, color=V.STAGE[s], mec="white", mew=0.5, zorder=3, ls="none")
            items.append((3, ys[-1], lab, V.STAGE["final"]))
        ax.set_xlim(-0.25, 3.25); ax.set_ylim(0.5, hi2)
        ax.set_xticks(range(4)); ax.set_xticklabels(["Base", "SFT", "DPO", "Final"], fontsize=V.FS_TEXT)
        ax.tick_params(labelsize=V.FS_TEXT)
        if letter == "b":
            ax.set_ylabel("margin of the\nalternatives (nats)", fontsize=V.FS_LABEL, linespacing=1.1)
        V.soften(ax)
        V.end_labels(ax, items, min_gap_pt=7.6)
        V.fig_title(fig, ax, letter, ttl, y=yt(2.20), dx_in=-0.36 if letter == "b" else -0.14)
    # ---------------------------------------------------------------- d: RL-Zero
    ax = fig.add_axes([0.822, bot2, 0.170, top2 - bot2])
    st = S["stage"]["olmo3_7b"]
    for j, (k, lab) in enumerate(A12_RLZ):
        vals = []
        for cell, fc in (("base|confirm", "white"), ("chat|confirm", V.RLZERO)):
            d = st[cell][k]["margin_increase"]["ci_task"]
            ax.plot([d["lo"], d["hi"]], [j, j], color=V.RLZERO, lw=0.9, zorder=2, solid_capstyle="butt")
            vals.append((d["est"], fc))
        for v, fc in vals:
            ax.plot([v], [j], marker="o", ms=4.0, mfc=fc, mec=V.RLZERO, mew=0.9, zorder=4, ls="none")
    ax.axvline(0, color=V.INK3, lw=0.7, zorder=1)
    ax.set_ylim(len(A12_RLZ) - 0.45, -0.55)
    ax.set_yticks(range(len(A12_RLZ))); ax.set_yticklabels([l for _, l in A12_RLZ], fontsize=V.FS_TEXT)
    ax.tick_params(labelsize=V.FS_TEXT)
    ax.set_xlabel("increase over base (nats)", fontsize=V.FS_LABEL, labelpad=2)
    V.soften(ax, grid_axis="x")
    V.fig_title(fig, ax, "d", "Olmo 3 RL-Zero", y=yt(2.20), dx_in=-0.42)
    V.legend_row(fig, ax.get_position().x0 - 0.42 / FW, yt(2.44), [
        ("marker", "completion", dict(marker="o", ms=4.0, mfc="white", mec=V.RLZERO, mew=0.9)),
        ("marker", "chat", dict(marker="o", ms=4.0, mfc=V.RLZERO, mec=V.RLZERO, mew=0.9))], gap_pt=6.0, handle_pt=9.0)
    return V.save(fig, Path(out) / f"{name}.pdf")


# ------------------------------------------------------------------------------------- Section 4: hidden, not erased
WHAT_ORDER = ("olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo2_13b", "gemma2_9b", "olmo2_32b", "olmo3_7b", "olmo2_1b")


def fig_what(cells: dict, margins: dict, out: Path, tol=0.02, name="fig_what"):
    """Section 4. Rows: the eight families. a: recovery of the gap on the 28 new tasks by the one steering direction
    (each task, pooled value with 95% task interval, random directions). b: the same for copying the base model's
    residual state (five families; controls: random direction, base state of another task). c: the margin D of the
    alternatives in the base model, the post-trained model, the steered model at its operating point and under random
    directions (steering was measured in five families).
    cells: output of a7_cells; margins: family -> {"base", "post", optional "steer", "rand"} (nats)."""
    plt = V.setup()
    fams = [f for f in WHAT_ORDER if f in cells]
    ys = list(range(len(fams)))
    FW, FH = V.TEXT_W, 2.10
    fig = plt.figure(figsize=(FW, FH))
    yt = lambda inch: 1 - inch / FH
    bot, top = 0.36 / FH, yt(0.80)
    ymin, ymax = -0.62, len(fams) - 0.38
    cs, ca, cr, cx = V.MECH["steer"], V.MECH["components"], V.CONTROL["random"], V.INK2
    cb, cp = V.STAGE["base"], V.STAGE["final"]
    XL, XH = -0.45, 1.25
    panels = {"steer": (0.128, 0.225, cs), "a4": (0.447, 0.190, ca)}
    axes = {}
    for kind, (x0, w, col) in panels.items():
        ax = fig.add_axes([x0, bot, w, top - bot]); axes[kind] = ax
        ax.set_xlim(XL, XH); ax.set_ylim(ymax, ymin)
        ax.axvline(0, color=V.INK3, lw=0.6, zorder=1)
        ax.axvline(0.5, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        rng = np.random.default_rng(7)
        for f, y in zip(fams, ys):
            if kind not in cells[f]:
                ax.text(0.87, y, "not run", ha="center", va="center", fontsize=V.FS_TEXT, color=V.INK3,
                        style="italic")
                continue
            c = cells[f][kind]
            pt = np.array([v for v in c["per_task"].values() if v is not None])
            jit = rng.uniform(-0.08, 0.08, size=len(pt))
            pc = np.clip(pt, XL + 0.03, XH - 0.03)
            ax.scatter(pc, y - 0.27 + jit, s=4.0, color=V.tint(col, 0.45), linewidths=0, zorder=2)
            off = 0.24
            for cn, cc in c["controls"].items():
                r = cc["recovery"]
                colc = cr if cn.endswith("rand") else cx
                ax.plot([max(r["lo"], XL), min(r["hi"], XH)], [y + off, y + off], color=colc, lw=0.9,
                        solid_capstyle="butt", zorder=3)
                ax.plot([r["est"]], [y + off], marker="o" if cn.endswith("rand") else "D", ms=2.8, mfc="white",
                        mec=colc, mew=0.8, zorder=4, ls="none")
                off += 0.17
            r = c["recovery"]
            ax.plot([max(r["lo"], XL), min(r["hi"], XH)], [y, y], color=col, lw=1.8, solid_capstyle="butt", zorder=5)
            ax.plot([r["est"]], [y], marker="o", ms=4.6, mfc=col, mec="white", mew=0.6, zorder=6, ls="none")
            yf = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
            over = c["dvm"] < -tol
            fig.text(x0 + w + 0.052, yf, f"{100 * c['dvm']:+.1f}".replace("-", "−"), ha="right", va="center_baseline",
                     fontsize=V.FS_TEXT, color=V.INK, fontweight="semibold" if over else "regular")
        fig.text(x0 + w + 0.052, top + 0.012, "Δ valid", ha="right", va="bottom", fontsize=V.FS_TEXT, color=V.INK2)
        ax.set_yticks([])
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.tick_params(labelsize=V.FS_TEXT)
        ax.grid(True, axis="x"); ax.grid(False, axis="y")
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_color(V.INK3)
        ax.set_xlabel("recovery (fraction of the gap)", fontsize=V.FS_TEXT, color=V.INK2, labelpad=2)
    for f, y in zip(fams, ys):
        yf = fig.transFigure.inverted().transform(axes["steer"].transData.transform((0, y)))[1]
        fig.text(0.006, yf, _family_title(f), ha="left", va="center_baseline", fontsize=V.FS_LABEL, color=V.INK)
    # ---------------------------------------------------------------- c: margin
    axc = fig.add_axes([0.752, bot, 0.238, top - bot])
    hi = max(max(m.values()) for m in margins.values())
    axc.set_xlim(0, np.ceil(hi + 0.3)); axc.set_ylim(ymax, ymin)
    for f, y in zip(fams, ys):
        m = margins[f]
        axc.plot([m["base"], m["post"]], [y, y], color=V.tint(cp, 0.72), lw=2.4, solid_capstyle="round", zorder=2)
        if "steer" in m:
            axc.plot([m["rand"]], [y + 0.27], marker="o", ms=3.2, mfc="white", mec=cr, mew=0.8, zorder=4, ls="none")
            axc.plot([m["steer"]], [y], marker="o", ms=4.6, mfc=cs, mec="white", mew=0.6, zorder=6, ls="none")
        axc.plot([m["base"]], [y], marker="o", ms=4.4, mfc=cb, mec="white", mew=0.6, zorder=5, ls="none")
        axc.plot([m["post"]], [y], marker="o", ms=4.4, mfc=cp, mec="white", mew=0.6, zorder=5, ls="none")
    axc.set_yticks([])
    axc.tick_params(labelsize=V.FS_TEXT)
    axc.grid(True, axis="x"); axc.grid(False, axis="y")
    axc.spines["left"].set_visible(False); axc.spines["bottom"].set_color(V.INK3)
    axc.set_xlabel("margin $D$ of the alternatives (nats)", fontsize=V.FS_TEXT, color=V.INK2, labelpad=2)
    yT = yt(0.04)
    V.fig_title(fig, axes["steer"], "a", "Adding one direction", y=yT)
    V.fig_title(fig, axes["a4"], "b", "Copying the base state", y=yT)
    V.fig_title(fig, axc, "c", "Margin under steering", y=yT)
    yl = yt(0.33)
    V.legend_grid(fig, axes["steer"].get_position().x0, yl, [
        [("marker", "one task", dict(marker="o", ms=2.6, color=V.tint(V.INK2, 0.45), mew=0)),
         ("line", "all tasks (95% CI)", dict(color=V.INK, lw=1.6, marker="o", ms=4.2, mfc=V.INK, mec="white", mew=0.6))],
        [("line", "random direction", dict(color=cr, lw=0.9, marker="o", ms=2.8, mfc="white", mec=cr, mew=0.8)),
         ("line", "half of the gap", dict(color=V.INK3, lw=0.7, ls=(0, (1, 1.5))))]],
        row_step=0.165 / FH, handle_pt=10, gap_pt=5)
    V.legend_grid(fig, axes["a4"].get_position().x0, yl, [
        [("line", "another task's base state", dict(color=cx, lw=0.9, marker="D", ms=2.6, mfc="white", mec=cx, mew=0.8))]],
        row_step=0.165 / FH, handle_pt=11, gap_pt=8)
    fig.text(axes["a4"].get_position().x0, yl - 0.165 / FH, "Δ valid: change of valid mass (points)", ha="left",
             va="center_baseline", fontsize=V.FS_TEXT, color=V.INK)
    V.legend_grid(fig, axc.get_position().x0, yl, [
        [("marker", "base", dict(marker="o", ms=4.2, mfc=cb, mec="white", mew=0.6)),
         ("marker", "post-trained", dict(marker="o", ms=4.2, mfc=cp, mec="white", mew=0.6))],
        [("marker", "steered", dict(marker="o", ms=4.4, mfc=cs, mec="white", mew=0.6)),
         ("marker", "random", dict(marker="o", ms=3.2, mfc="white", mec=cr, mew=0.8))]],
        row_step=0.165 / FH, handle_pt=9, gap_pt=6)
    return V.save(fig, Path(out) / f"{name}.pdf")


def trunc_paths(E, split="test"):
    """A13: per sampler, the path of (valid-mass change in points, gain in log N1) on one prompt set. Temperature is
    ordered by T; min-p, top-p, and top-k are upper envelopes over their parameter and T, as min-p in pareto_paths."""
    import re
    F = E["frontier"][split]
    l0, v0 = E["logn1_post"][split], E["vm_post"][split]
    pt = lambda k: (100 * (F[k][1] - v0), F[k][0] - l0)  # noqa: E731
    ks = sorted((float(re.match(r"temp_T(.+)$", k).group(1)), k) for k in F if k.startswith("temp_T"))
    out = {"temp": [pt(k) for _, k in ks]}
    for m in ("minp", "topp", "topk"):
        env, best = [(0.0, 0.0)], 0.0                      # every rule contains the unmodified model as a limit
        for x, y in sorted((pt(k) for k in F if k.startswith(m + "_") and np.isfinite(F[k][0])), key=lambda p: -p[0]):
            if x <= 0 and y > best:
                env.append((x, y)); best = y
        out[m] = env
    return out


def fig_trunc(S: dict, out: Path, families=("olmo2_7b", "tulu3_8b", "qwen25_7b", "olmo3_7b", "olmo2_1b"), context="base",
              tol=2.0, name="fig_trunc", xlim=(-14, 1), first_letter=0):
    """A13: diversity against validity for four samplers on the 28 confirmation tasks, one panel per family, drawn as
    fig_pareto. Paths: temperature (T) and the upper envelopes of min-p, top-p, and top-k with temperature; open
    markers: operating points chosen on the held-out tasks; star: the base model."""
    plt = V.setup()
    n = len(families)
    fig = plt.figure(figsize=(V.TEXT_W, 2.6))
    left, right, bot, top = 0.075, 0.985, 0.17, 0.665
    gap = 0.05
    w = (right - left - gap * (n - 1)) / n
    col = {"temp": V.STAGE["final"], "minp": V.MECH["readout"], "topp": V.MECH["weights"], "topk": V.MECH["context"]}
    ls = {"temp": "-", "minp": "-", "topp": (0, (4, 1.6)), "topk": (0, (1.2, 1.2))}
    lab = {"temp": "temperature (T)", "minp": "min-p with T", "topp": "top-p with T", "topk": "top-k with T"}
    def cut(path):
        """The part of a path right of the left x-limit, closed at the limit by linear interpolation."""
        res = []
        for (xa, ya), (xb, yb) in zip(path, path[1:] + [path[-1]]):
            if xa >= xlim[0]:
                res.append((xa, ya))
            if (xa - xlim[0]) * (xb - xlim[0]) < 0:
                res.append((xlim[0], ya + (yb - ya) * (xlim[0] - xa) / (xb - xa)))
        return res
    P = {f: {m: cut(v) for m, v in trunc_paths(S["families"][f][context]).items()} for f in families}
    allys = [y for f in families for m in col for x, y in P[f][m]]
    allys += [S["families"][f][context]["logn1_base"]["test"] - S["families"][f][context]["logn1_post"]["test"] for f in families]
    ylo, yhi = min(-0.15, min(allys) - 0.05), max(allys) + 0.08
    for j, f in enumerate(families):
        E = S["families"][f][context]
        ax = fig.add_axes([left + j * (w + gap), bot, w, top - bot])
        ax.set_xlim(*xlim); ax.set_ylim(ylo, yhi)
        ax.axvspan(xlim[0], -tol, color=V.GRID, alpha=0.55, lw=0, zorder=0)
        ax.axvline(-tol, color=V.INK3, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ax.axhline(0, color=V.INK3, lw=0.6, zorder=1)
        for m, z in (("temp", 3), ("topk", 4), ("topp", 4), ("minp", 5)):
            xs, ys = zip(*P[f][m])
            ax.plot(xs, ys, color=col[m], lw=1.5, ls=ls[m], zorder=z, clip_on=True)
        for m in col:
            o = E["operating_points"][m]
            ax.plot([100 * o["dvm"]], [o["gain"]], marker="o", ms=5.0, mfc="white", mec=col[m], mew=1.2, zorder=6)
        bx, by = 100 * (E["vm_base"]["test"] - E["vm_post"]["test"]), E["logn1_base"]["test"] - E["logn1_post"]["test"]
        if xlim[0] <= bx <= xlim[1]:
            ax.plot([bx], [by], marker="*", ms=7, color=V.STAGE["base"], mec=V.INK2, mew=0.4, zorder=5)
        else:
            ax.annotate("", xy=(xlim[0] + 0.2, by), xytext=(xlim[0] + 1.4, by),
                        arrowprops=dict(arrowstyle="-|>", color=V.STAGE["base"], lw=0.9))
        ax.set_xticks([-12, -8, -4, 0]); ax.set_xticklabels(["−12", "−8", "−4", "0"])
        ax.grid(True, axis="y"); ax.grid(False, axis="x")
        if j == 0:
            ax.set_ylabel("gain in log $N_1$ (nats)", fontsize=V.FS_LABEL, color=V.INK2)
        else:
            ax.set_yticklabels([])
        V.fig_title(fig, ax, "abcdefghijkl"[first_letter + j], _family_title(f), y=top + 0.06)
    fig.text((left + right) / 2, 0.035, "valid-mass change (points)", ha="center", va="bottom", fontsize=V.FS_TEXT,
             color=V.INK2)
    V.legend_grid(fig, 0.008, 0.958, [
        [("line", lab[m], dict(color=col[m], lw=1.5, ls=ls[m])) for m in ("temp", "minp", "topp", "topk")],
        [("marker", "operating point, chosen on held-out tasks", dict(marker="o", ms=4.4, mfc="white", mec=V.INK, mew=1.1)),
         ("marker", "base model", dict(marker="*", ms=6.5, color=V.STAGE["base"], mec=V.INK2, mew=0.4))],
        [("line", f"valid-mass tolerance (−{tol:.0f} pt)", dict(color=V.INK3, lw=0.7, ls=(0, (1, 1.5)))),
         ("patch", "outside the tolerance", dict(color=V.GRID, alpha=0.55, lw=0))]],
        row_step=0.07, handle_pt=11, gap_pt=8)
    return V.save(fig, Path(out) / f"{name}.pdf")
