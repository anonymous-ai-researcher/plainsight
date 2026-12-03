"""Figure system for the paper: one palette with fixed semantic roles, bundled typography, ACL page geometry,
small drawing helpers, and an automatic layout auditor.

Semantic color roles (every figure uses the same color for the same meaning):
  stage ramp   Base -> SFT -> DPO -> Final : one blue hue, light to dark ("darker = more collapsed"); grayscale-monotone
  RL-Zero      orange, a separate training branch
  mechanisms   H2 context = aqua, weights (H1+H3+H4 in phase 0) = violet, H1 readout/temperature = amber,
               H3 components = violet, H4 residual = magenta
  controls     neutral grays
The categorical set was checked with the dataviz palette validator (adjacent-pair CVD and normal-vision separation pass;
three hues are below 3:1 contrast on white, so every series is direct-labeled).
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = ROOT / "assets" / "fonts"

# ---------------------------------------------------------------------------------------------- geometry (inches)
COL_W = 3.03      # ACL single column (7.7 cm)
TEXT_W = 6.30     # ACL text width (16 cm)
MIN_FONT_PT = 6.0

# ---------------------------------------------------------------------------------------------- palette
INK = "#1d1d1b"          # primary text
INK2 = "#55544f"         # secondary text, tick labels
INK3 = "#8b8a84"         # muted text, axis lines
GRID = "#e9e8e4"
SURFACE = "#ffffff"
PANEL = "#f6f5f2"        # soft panel background for insets and schematic boxes

# Colour logic of the paper: models (training stages) are a cool blue ramp; mechanisms are warm hues; controls are
# grays. The four mechanism colours were chosen by search (docs: figure design system, 2026-11-25) so that every
# pair is distinct under normal vision (OKLab dE >= 15.4) and under protan and deutan simulation (dE >= 9.9), each is
# at least dE 16.9 from every stage blue, and their lightness differs pairwise (0.48 / 0.68 / 0.73 / 0.78), so they
# also separate in grayscale. RL-Zero, a separate training branch, is a deep green far from all of them (dE >= 23).
STAGE = {"base": "#86b6ef", "sft": "#3987e5", "dpo": "#1c5cab", "final": "#0d366b"}
RLZERO = "#036819"
MECH = {"context": "#e67339", "weights": "#88358e", "readout": "#dab33a", "components": "#88358e",
        "residual": "#e183c3", "interaction": "#b9b8b1",
        "steer": "#008a7e"}   # base-free steering (A6): validated against context, weights and the stage navy
CONTROL = {"shuffle": "#a3a29b", "random": "#6f6e69"}

# Type scale: three sizes, one per role, used by every figure.
FS_TITLE = 8.0     # figure and panel titles, panel letters (bold)
FS_LABEL = 7.0     # axis labels, figure subtitles, values inside markers
FS_TEXT = 6.5      # tick labels, legends, annotations, direct labels, colour-bar labels

# lighter tints for bands (alpha-free, so they print identically)
def tint(hex_color: str, amount: float) -> str:
    """Mix a color toward white. amount=0 returns the color, 1 returns white."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (round(c + (255 - c) * amount) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


STAGE_LABEL = {"base": "Base", "sft": "SFT", "dpo": "DPO", "final": "Final", "rlzero": "RL-Zero"}
TIER_LABEL = {1: "Tier 1 · sampling tasks", 2: "Tier 2 · knowledge questions"}


def stage_key(model_key: str) -> str:
    """Map a config model key (e.g. 'instruct_sft', 'final', 'rlzero_general') to a stage role."""
    k = model_key.lower()
    if "rlzero" in k or "rl_zero" in k:
        return "rlzero"
    for s in ("sft", "dpo"):
        if k.endswith(s) or f"_{s}" in k:
            return s
    if k == "base":
        return "base"
    return "final"


def stage_color(model_key: str) -> str:
    s = stage_key(model_key)
    return RLZERO if s == "rlzero" else STAGE[s]


# ---------------------------------------------------------------------------------------------- style
_STYLED = False


def setup():
    """Register the bundled fonts and set rcParams. Idempotent."""
    global _STYLED
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager as fm
    import matplotlib.pyplot as plt
    if _STYLED:
        return plt
    for f in sorted(FONT_DIR.glob("*.ttf")):
        fm.fontManager.addfont(str(f))
    family = "Fira Sans" if any(FONT_DIR.glob("FiraSans-*.ttf")) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "font.size": FS_LABEL, "font.weight": "regular",
        "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:semibold", "mathtext.sf": family, "mathtext.cal": family,
        "mathtext.fallback": "stixsans",
        "axes.titlesize": FS_TITLE, "axes.titleweight": "medium", "axes.titlecolor": INK, "axes.titlepad": 4,
        "axes.labelsize": FS_LABEL, "axes.labelcolor": INK, "axes.labelpad": 2.5,
        "axes.edgecolor": INK3, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.facecolor": SURFACE, "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.55, "grid.linestyle": "-",
        "xtick.color": INK3, "ytick.color": INK3, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": FS_TEXT, "ytick.labelsize": FS_TEXT, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "legend.fontsize": FS_TEXT, "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.2, "legend.columnspacing": 1.0, "legend.labelspacing": 0.3,
        "lines.linewidth": 1.4, "lines.markersize": 4, "lines.solid_capstyle": "round",
        "hatch.linewidth": 0.5, "hatch.color": "#ffffff",
        "figure.facecolor": SURFACE, "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.bbox": "standard", "savefig.facecolor": SURFACE,
    })
    _STYLED = True
    return plt


# ---------------------------------------------------------------------------------------------- helpers
def panel_label(ax, letter: str, title: str | None = None, x: float = 0.0, y: float = 1.0, pad_pt: float = 6):
    """Bold panel letter at the top-left of the axes, followed by an optional medium-weight title on the same line."""
    from matplotlib.offsetbox import AnchoredText  # noqa: F401
    from matplotlib import transforms
    t = transforms.offset_copy(ax.transAxes, fig=ax.figure, x=0, y=pad_pt, units="points")
    ax.text(x, y, letter, transform=t, fontsize=FS_TITLE, fontweight="bold", color=INK, ha="left", va="bottom",
            gid="panel_label")
    if title:
        t2 = transforms.offset_copy(ax.transAxes, fig=ax.figure, x=10, y=pad_pt, units="points")
        ax.text(x, y, title, transform=t2, fontsize=FS_TITLE, fontweight="medium", color=INK, ha="left",
                va="bottom", gid="panel_title")


def fig_title(fig, ax, letter, title, y=0.965, dx_in=0.0, size=FS_TITLE):
    """Panel letter + title in figure coordinates, so all panels of a figure share one baseline.
    dx_in shifts the start left (negative) of the axes' left edge, e.g. to clear y tick labels."""
    x = ax.get_position().x0 + dx_in / fig.get_figwidth()
    t1 = fig.text(x, y, letter, fontsize=size, fontweight="bold", color=INK, ha="left", va="top")
    fig.canvas.draw()
    w = t1.get_window_extent().width / fig.bbox.width
    t2 = None
    if title:
        t2 = fig.text(x + w + 4.5 / 72 / fig.get_figwidth(), y, title,
                      fontsize=size, fontweight="medium", color=INK, ha="left", va="top")
    return t1, t2


def legend_row(fig, x, y, items, gap_pt=9.0, fontsize=FS_TEXT, handle_pt=13.0, ha="left"):
    """A single row of legend entries laid out by measured text width (never overlaps).
    items: list of (kind, label, style) with kind in {"line", "vline", "marker", "patch"}; style is a dict of artist
    kwargs ("vline": a short vertical stroke, for interval bars drawn vertically in the plot).
    (x, y) in figure fraction is the left end of the row at its vertical middle (ha="center": its center;
    ha="right_edge": its right end)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    px = fig.dpi / 72.0
    # measure
    widths = []
    for kind, label, style in items:
        t = fig.text(0, 0, label, fontsize=fontsize)
        widths.append(t.get_window_extent(r).width)
        t.remove()
    hw = handle_pt * px
    pad = 4.0 * px
    total = sum(hw + pad + w for w in widths) + gap_pt * px * (len(items) - 1)
    cx = x * W - {"center": total / 2, "right_edge": total}.get(ha, 0)
    cy = y * H
    arts = []
    for (kind, label, style), w in zip(items, widths):
        if kind == "line":
            ln = Line2D([cx / W, (cx + hw) / W], [cy / H, cy / H], transform=fig.transFigure, **style)
            fig.add_artist(ln); arts.append(ln)
        elif kind == "vline":
            hh = 7.0 * px
            ln = Line2D([(cx + hw / 2) / W] * 2, [(cy - hh / 2) / H, (cy + hh / 2) / H], transform=fig.transFigure,
                        solid_capstyle="butt", **style)
            fig.add_artist(ln); arts.append(ln)
        elif kind == "marker":
            ln = Line2D([(cx + hw / 2) / W], [cy / H], transform=fig.transFigure, linestyle="none", **style)
            fig.add_artist(ln); arts.append(ln)
        elif kind == "patch":
            hh = 6.0 * px
            p = Rectangle(((cx + hw * 0.1) / W, (cy - hh / 2) / H), hw * 0.8 / W, hh / H, transform=fig.transFigure,
                          **style)
            fig.add_artist(p); arts.append(p)
        t = fig.text((cx + hw + pad) / W, cy / H, label, fontsize=fontsize, color=INK, ha="left", va="center_baseline")
        arts.append(t)
        cx += hw + pad + w + gap_pt * px
    return arts


def legend_grid(fig, x, y, rows, row_step=0.04, gap_pt=9.0, fontsize=FS_TEXT, handle_pt=13.0):
    """Legend entries in rows whose columns line up: column j starts at the same x in every row, at the widest
    entry of the columns before it (rows with a single entry do not set column widths). rows: list of lists of (kind, label, style) as in legend_row; (x, y) is the
    left end of the first row at its vertical middle, rows go down by row_step (figure fraction)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W = fig.bbox.width
    px = fig.dpi / 72.0
    ncol = max(len(row) for row in rows)
    colw = [0.0] * ncol
    for row in rows:
        if len(row) < 2:      # a single-entry row starts at the left edge and does not widen the columns
            continue
        for j, (kind, label, style) in enumerate(row):
            t = fig.text(0, 0, label, fontsize=fontsize)
            colw[j] = max(colw[j], (handle_pt + 4.0) * px + t.get_window_extent(r).width)
            t.remove()
    arts = []
    for i, row in enumerate(rows):
        cx = x * W
        for j, item in enumerate(row):
            arts += legend_row(fig, cx / W, y - i * row_step, [item], fontsize=fontsize, handle_pt=handle_pt)
            cx += colw[j] + gap_pt * px
    return arts


def place_best(ax, s, candidates, **textkw):
    """Add text at the first candidate position that the layout auditor finds clean.
    candidates: list of (x, y, ha, va, transform). Call after all marks of the axes are drawn.
    If no candidate is clean, the one with the fewest issues is used (and the final audit reports it)."""
    fig = ax.figure
    key = repr(s)
    best = None
    for x, y, ha, va, tr in candidates:
        t = ax.text(x, y, s, ha=ha, va=va, transform=tr, **textkw)
        n = sum(1 for i in audit_layout(fig) if key in i)
        bb, ab = t.get_window_extent(fig.canvas.get_renderer()), ax.bbox
        if bb.x0 < ab.x0 - 1 or bb.x1 > ab.x1 + 1 or bb.y0 < ab.y0 - 1 or bb.y1 > ab.y1 + 1:
            n += 1          # an annotation must stay inside its plot area
        if n == 0:
            t._p0_issues = 0
            return t
        if best is None or n < best[0]:
            best = (n, (x, y, ha, va, tr))
        t.remove()
    x, y, ha, va, tr = best[1]
    t = ax.text(x, y, s, ha=ha, va=va, transform=tr, **textkw)
    t._p0_issues = best[0]          # callers may make room (e.g. more headroom) and try again
    return t


def offset(tr, fig, dx_pt=0.0, dy_pt=0.0):
    from matplotlib import transforms
    return transforms.offset_copy(tr, fig=fig, x=dx_pt, y=dy_pt, units="points")


def soften(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis)
    if grid_axis == "x":
        ax.grid(False, axis="y")
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)


def ci_band(ax, x, lo, hi, color, z=1):
    return ax.fill_between(x, lo, hi, color=tint(color, 0.72), lw=0, zorder=z)


def end_labels(ax, items, x_pad_pt=4, min_gap_pt=8.5, fontsize=FS_TEXT, ha="left"):
    """Direct labels at line ends with vertical collision avoidance.
    items: list of (x, y, text, color). Labels are spread so neighbors are >= min_gap_pt apart; a thin leader line
    connects a label to its line end when it had to move. Label text uses ink, the marker carries the color."""
    from matplotlib import transforms
    fig = ax.figure
    fig.canvas.draw()
    to_disp = ax.transData.transform
    pts_per_px = 72.0 / fig.dpi
    ys = np.array([to_disp((x, y))[1] for x, y, _, _ in items])
    order = np.argsort(ys)
    placed = ys.copy()
    gap_px = min_gap_pt / pts_per_px
    for _ in range(200):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            if placed[b] - placed[a] < gap_px:
                mid = (placed[a] + placed[b]) / 2
                placed[a], placed[b] = mid - gap_px / 2 - 0.01, mid + gap_px / 2 + 0.01
                moved = True
        if not moved:
            break
    inv = ax.transData.inverted()
    out = []
    for i, (x, y, text, color) in enumerate(items):
        xd, _ = to_disp((x, y))
        yl = inv.transform((xd, placed[i]))[1]
        off = transforms.offset_copy(ax.transData, fig=fig, x=x_pad_pt if ha == "left" else -x_pad_pt, y=0,
                                     units="points")
        if abs(placed[i] - ys[i]) > 1.0:
            ax.annotate("", xy=(x, y), xytext=(x, yl), textcoords=off, xycoords="data",
                        arrowprops=dict(arrowstyle="-", color=tint(color, 0.3), lw=0.6, shrinkA=0, shrinkB=1.5),
                        annotation_clip=False)
        t = ax.text(x, yl, text, transform=off, color=INK, fontsize=fontsize, ha=ha, va="center", clip_on=False)
        out.append(t)
    return out


def swatch_text(ax, x, y, color, text, transform=None, marker="s", ms=5, fontsize=FS_TEXT, gap_pt=3.5, **kw):
    """A colored marker followed by ink text: identity is never carried by text color."""
    from matplotlib import transforms
    tr = transform or ax.transAxes
    ax.plot([x], [y], marker=marker, ms=ms, color=color, mec="white", mew=0.6, transform=tr, clip_on=False,
            linestyle="none", zorder=6)
    off = transforms.offset_copy(tr, fig=ax.figure, x=ms / 2 + gap_pt, y=0, units="points")
    return ax.text(x, y, text, transform=off, color=INK, fontsize=fontsize, ha="left", va="center", **kw)


def fmt_ci(d, digits=2, pct=False):
    if pct:
        return f"{100 * d['est']:.0f}% [{100 * d['lo']:.0f}, {100 * d['hi']:.0f}]"
    return f"{d['est']:.{digits}f} [{d['lo']:.{digits}f}, {d['hi']:.{digits}f}]"


def save(fig, path: Path, audit=True):
    """Save vector PDF (fonts embedded as TrueType) and a 300 dpi PNG preview, then audit the layout."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    issues = audit_layout(fig) if audit else []
    import matplotlib.pyplot as plt
    plt.close(fig)
    return issues


# ---------------------------------------------------------------------------------------------- layout auditor
def _text_artists(fig):
    """All text that is actually drawn. Tick labels are included only for ticks inside the view limits of a visible
    axis (matplotlib keeps label objects for off-view ticks without drawing them)."""
    from matplotlib.text import Text
    all_tick, drawn_tick = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                all_tick.update({id(tk.label1), id(tk.label2)})
            if not (ax.get_visible() and ax.axison and axis.get_visible()):
                continue
            for tk in axis._update_ticks():
                for lab in (tk.label1, tk.label2):
                    if lab.get_visible():
                        drawn_tick.add(id(lab))
    out = []
    for t in fig.findobj(Text):
        if id(t) in all_tick and id(t) not in drawn_tick:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        ax = t.axes
        if ax is not None and not ax.get_visible():
            continue
        out.append(t)
    return out


def _bbox(t, renderer, pad_px=0.0):
    bb = t.get_window_extent(renderer)
    return bb.expanded(1, 1).padded(pad_px)


def _segments_display(line):
    xy = line.get_xydata()
    if xy is None or len(xy) == 0:
        return np.zeros((0, 2))
    xy = np.asarray(xy, float)
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    return line.get_transform().transform(xy)


def _seg_hits_box(p, q, bb):
    """Liang-Barsky clip test: does segment pq intersect the box?"""
    x0, y0, x1, y1 = bb.x0, bb.y0, bb.x1, bb.y1
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pk == 0:
            if qk < 0:
                return False
        else:
            r = qk / pk
            if pk < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                return False
    return True


def audit_layout(fig, text_pad_px=0.5):
    """Return a list of human-readable layout issues:
      - text overlapping text (tick labels, labels, titles, legends, annotations)
      - text overlapping data marks (lines, markers, bars, filled bands) in any axes
      - text extending beyond the figure canvas
      - font size below MIN_FONT_PT at print size
    Artists with gid 'decor' are ignored as data (e.g. background panels)."""
    from matplotlib.collections import PathCollection, PolyCollection, FillBetweenPolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch, Circle, Wedge, PathPatch
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = _text_artists(fig)
    fb = fig.bbox
    issues = []
    boxes = []
    for t in texts:
        bb = _bbox(t, r)
        boxes.append(bb)
        if t.get_fontsize() < MIN_FONT_PT - 1e-6:
            issues.append(f"small font {t.get_fontsize():.1f}pt: {t.get_text()!r}")
        if bb.x0 < fb.x0 - 1 or bb.y0 < fb.y0 - 1 or bb.x1 > fb.x1 + 1 or bb.y1 > fb.y1 + 1:
            issues.append(f"text outside canvas: {t.get_text()!r}")
    for (i, a), (j, b) in itertools.combinations(enumerate(texts), 2):
        if boxes[i].padded(-text_pad_px).overlaps(boxes[j].padded(-text_pad_px)):
            issues.append(f"text/text overlap: {a.get_text()!r} x {b.get_text()!r}")
    # data marks
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        clip = ax.bbox
        marks = []
        for ln in ax.get_lines():
            if not ln.get_visible() or ln.get_gid() in ("decor", "grid") or ln in ax.get_xgridlines() + ax.get_ygridlines():
                continue
            pts = _segments_display(ln)
            if len(pts) == 0:
                continue
            ms = ln.get_markersize() if ln.get_marker() not in (None, "None", "", " ") else 0
            lw = ln.get_linewidth() if ln.get_linestyle() not in ("None", "", " ", "none") else 0
            marks.append(("line", ln, pts, ms * fig.dpi / 72 / 2, lw))
        for c in ax.collections:
            if not c.get_visible() or c.get_gid() == "decor":
                continue
            for p in c.get_paths():
                verts = c.get_transform().transform(p.vertices) if not isinstance(c, PathCollection) else None
                if verts is not None and len(verts):
                    marks.append(("poly", c, verts, 0, 0))
            if isinstance(c, PathCollection):
                offs = c.get_offset_transform().transform(c.get_offsets())
                sizes = c.get_sizes()
                rad = np.sqrt(sizes if len(sizes) else [16]) * fig.dpi / 72 / 2
                if len(rad) == 1:
                    rad = np.repeat(rad, len(offs))
                for (x, y), rr in zip(offs, rad):
                    marks.append(("dot", c, np.array([[x, y]]), rr, 0))
        for p in ax.patches:
            if not p.get_visible() or p.get_gid() == "decor":
                continue
            if isinstance(p, Rectangle):
                marks.append(("box", p, p.get_window_extent(r), 0, 0))
                continue
            if hasattr(p, "_get_path_in_displaycoord"):      # FancyArrowPatch: use the drawn path, not its bbox
                res = p._get_path_in_displaycoord()
                paths = res[0] if isinstance(res, tuple) else res
                paths = paths if isinstance(paths, (list, tuple)) else [paths]
                for pp in paths:
                    for v in pp.to_polygons(closed_only=False):   # honors path codes (no CLOSEPOLY dummy vertex)
                        v = np.asarray(v, float)
                        if len(v) > 1:
                            marks.append(("line", p, v, 0, p.get_linewidth()))
                continue
            v = p.get_transform().transform(p.get_path().vertices)
            if len(v):
                marks.append(("poly", p, v, 0, 0))
        for t, bb0 in zip(texts, boxes):
            if t.get_gid() == "inside":   # text intentionally placed on a mark (e.g. a value inside a circle)
                continue
            for kind, art, geo, rad, lw in marks:
                if art is t:
                    continue
                bb = bb0
                if art.get_clip_on():
                    from matplotlib.transforms import Bbox
                    bb = Bbox.intersection(bb0, clip)
                    if bb is None or bb.width <= 0 or bb.height <= 0:
                        continue
                if kind == "box":
                    if bb.overlaps(geo):
                        issues.append(f"text/mark overlap: {t.get_text()!r} x {type(art).__name__}")
                        break
                elif kind == "dot":
                    x, y = geo[0]
                    if bb.x0 - rad <= x <= bb.x1 + rad and bb.y0 - rad <= y <= bb.y1 + rad and clip.contains(x, y):
                        issues.append(f"text/marker overlap: {t.get_text()!r}")
                        break
                elif kind == "line":
                    hit = False
                    pad = rad + lw * fig.dpi / 72 / 2
                    bbp = bb.padded(pad)
                    if rad > 0:
                        inside = (geo[:, 0] >= bbp.x0) & (geo[:, 0] <= bbp.x1) & (geo[:, 1] >= bbp.y0) & (geo[:, 1] <= bbp.y1)
                        hit = bool(inside.any())
                    if not hit and lw > 0 and len(geo) > 1:
                        for p, q in zip(geo[:-1], geo[1:]):
                            if _seg_hits_box(p, q, bbp):
                                hit = True
                                break
                    if hit:
                        issues.append(f"text/line overlap: {t.get_text()!r} x line {art.get_label()!r}")
                        break
                elif kind == "poly":
                    from matplotlib.path import Path as MPath
                    path = MPath(geo)
                    corners = [(bb.x0, bb.y0), (bb.x1, bb.y0), (bb.x0, bb.y1), (bb.x1, bb.y1),
                               ((bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2)]
                    if any(path.contains_point(c) for c in corners) or any(
                            bb.contains(x, y) for x, y in geo[:: max(1, len(geo) // 200)]):
                        issues.append(f"text/area overlap: {t.get_text()!r} x {type(art).__name__}")
                        break
    # data outside the axes limits (a clipped curve misleads the reader)
    for ax in fig.axes:
        if not ax.get_visible() or not ax.axison:
            continue
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        for ln in ax.get_lines():
            if not ln.get_visible() or ln.get_gid() in ("decor", "grid") or not ln.get_clip_on():
                continue
            if ln.get_transform() != ax.transData:
                continue
            xy = np.asarray(ln.get_xydata(), float)
            xy = xy[np.all(np.isfinite(xy), axis=1)]
            if len(xy) and len(set(map(tuple, xy))) > 1:
                tol = 1e-9 * max(1.0, abs(y1 - y0))
                out = (xy[:, 1] < y0 - tol) | (xy[:, 1] > y1 + tol) | (xy[:, 0] < x0 - 1e-9) | (xy[:, 0] > x1 + 1e-9)
                if out.any():
                    issues.append(f"data outside axes: line {ln.get_label()!r} ({int(out.sum())} points)")
    return sorted(set(issues))
