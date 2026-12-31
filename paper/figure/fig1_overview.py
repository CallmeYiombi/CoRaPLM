#!/usr/bin/env python3
"""Figure 1 — CoRaPLM overview (v2: pictures, minimal text).

v2 (2026-11-30). Renders a vector PDF (for \\includegraphics) and a 300 dpi PNG
preview:

    python3 fig1_overview.py        # -> fig1_overview_ab.pdf / .png

Until 2026-12-02 the script could also draw a "split" layout (model,
substitution and training as three panels); that version is kept, with its
PDF and caption, in old_v2_split/, and the output name keeps its "_ab" suffix.
v1 (2026-11-26) wrote every step as a formula and drew DPLM-150M three times
along an S-shaped path; it is kept in old_v1/. v2 draws the model once, uses
pictures instead of formulas, and keeps the text to names and symbols.
Anything the pictures leave unsaid belongs in the caption (main.tex).
Two full-width panels, top to bottom, each read left -> right:

    a  Model and counterfactual substitution. The x row is drawn once; the
       model runs to its right, and the mask and x~ rows hang below it on the
       same residue positions, so only the selected positions change
       (Y -> ? -> e~):
         row x      input, top-k residues ringed;
                    x -> DPLM-150M -> adapter -> h -> head -> y_hat,
                    h -> selector (branching up) -> s
       1 row mask   selected residues -> <mask>
       2            DPLM guess (dashed box = no gradient) + BLOSUM62 -> p -> e~
       3 row x~     e~ put in at the selected positions
       4            same predictor (same names on the model's columns)
                    -> y~_top / y~_bot / y~_rand
    b  Alternating training, one small computation graph per phase:
         selector -> s (positions swapped) -> x~ -> predictor -> y~ -> losses
       A: selector frozen, bottom-k, L_task + L_stab -> gradient into predictor
       B: predictor frozen, top-k / random-k, L_nec -> gradient through the
          frozen predictor into the selector; L_sp -> selector
       Phase A card above Phase B card on the same columns; loop = every batch

Icons (b only): flame = trained in this phase, snowflake = frozen in this phase.
They are drawn as vector paths (no emoji font needed). They stay out of (a):
every module there is trained in one phase and frozen in the other, and the
step-2 DPLM call reuses the fine-tuned weights under torch.no_grad() (no
gradient, but not frozen weights), so it is a dashed box.
Line styles: dashed box = no gradient (a step 2; in b, stop-gradient values);
dotted arrow = s -> pooling, sequence / pair tasks only (a); thick coloured
arrow = gradient path, ending in the block it updates (b).

Everything the figure states is taken from train_val.py (`original` state) and
model_components.py; see Section3_코드확인결과.md for the line references.
Coordinates are millimetres, origin bottom-left. Edit the content blocks
below, not the primitives. The script ends with a layout check that reports
text or icons overflowing their box, and text, icons or gradient arrows
overlapping each other.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch, PathPatch,
                                Polygon, Rectangle, Wedge)
from matplotlib.path import Path

# ---------------------------------------------------------------------------
# Canvas and style
# ---------------------------------------------------------------------------
W = 160.0  # mm; H is set from the panel stack below

INK, MUTED, LINE = "#1A1D23", "#5B6472", "#3F4654"
PANEL_EC = "#CDD3DB"
BLU, BLU_F = "#2B6CB0", "#EAF1F9"   # predictor  (trained in Phase A)
ORG, ORG_F = "#B2560D", "#FCEFE3"   # selector   (trained in Phase B)
TEA, TEA_F = "#226E6F", "#E4F0F0"   # counterfactual construction
GRY = "#8C8C8C"                     # random-k control (neutral; dE >= 15 vs BLU and ORG)
BAR_IDLE = "#C9CFD8"
BEAD_F, BEAD_E = "#F1F3F6", "#A9B2BE"
RED = "#C0392B"
FIRE_O, FIRE_I = "#E2522B", "#F7BE3F"   # flame icon:     trained in this phase (b)
ICE = "#3E9BD6"                         # snowflake icon: frozen in this phase (b)

S_PANEL, S_HEAD, S_TITLE, S_LABEL, S_TINY, S_MATH = 8.5, 7.0, 6.2, 5.6, 4.9, 7.0

# panel stack (bottom -> top), millimetres: C = panel b, AB = panel a
GAP = 2.5
C_ROW, C_CHIP, C_LANE = 3.9, 3.2, 3.9          # (b): row pitch, chip, gradient lane
C_CARD_A = 3.4 + 1 * C_ROW + C_LANE + 1.5     # Phase A card: two rows
C_CARD_B = 3.4 + 2 * C_ROW + C_LANE + 1.5     # Phase B card: three rows
C = (1.5, 1.5, 158.5, 1.5 + 1.5 + C_CARD_B + 3.0 + C_CARD_A + 6.2)
AB = (1.5, C[3] + GAP, 158.5, C[3] + GAP + 50.4)
H = AB[3] + 1.5

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        # measure text at output resolution without hinting, so the layout
        # check and the PDF agree on text widths
        "text.hinting": "none",
        "text.hinting_factor": 1,
    }
)

fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")
RENDERER = fig.canvas.get_renderer()

_fit: list[tuple] = []
_marks: list[tuple] = []   # icons and gradient paths: (name, bbox, fit box or None)


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
DASHED = (0, (2.2, 1.4))
DOTTED = (0, (0.1, 1.1))


def rbox(x0, y0, x1, y1, *, ec=LINE, fc="white", lw=0.7, ls="solid", r=1.2, z=2):
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
        linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls,
        mutation_aspect=1, zorder=z))
    return (x0, y0, x1, y1)


def text(x, y, s, *, size=S_LABEL, color=INK, weight="normal", ha="center",
         va="center", fit=None, z=8):
    t = ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
                ha=ha, va=va, zorder=z)
    if fit is not None:
        _fit.append((t, fit, s))
    return t


def width_of(t):
    bb = t.get_window_extent(RENDERER)
    inv = ax.transData.inverted()
    return inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]


def arrow(p0, p1, *, color=LINE, lw=0.8, ls="solid", ms=6.0, z=4):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw, color=color,
        linestyle=ls, shrinkA=0, shrinkB=0, joinstyle="round", capstyle="round",
        zorder=z))


def elbow(points, *, color=LINE, lw=0.8, ms=6.0, z=4, r=1.4):
    """Right-angle polyline with rounded corners and an arrowhead at the end."""
    pts = np.asarray(points, dtype=float)
    verts, codes = [tuple(pts[0])], [Path.MOVETO]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        v0, v1 = b - a, c - b
        n0, n1 = np.linalg.norm(v0), np.linalg.norm(v1)
        rr = min(r, n0 / 2, n1 / 2)
        verts += [tuple(b - v0 / n0 * rr), tuple(b), tuple(b + v1 / n1 * rr)]
        codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    verts.append(tuple(pts[-1]))
    codes.append(Path.LINETO)
    ax.add_patch(FancyArrowPatch(
        path=Path(verts, codes), arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
        color=color, joinstyle="round", capstyle="round", zorder=z))


def bead(x, y, letter, *, r=1.15, fc=BEAD_F, ec=BEAD_E, lw=0.45, tc=INK,
         size=S_TINY + 0.4, ls="solid", z=5):
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, lw=lw, linestyle=ls,
                        zorder=z))
    if letter:
        ax.text(x, y - 0.06 * r, letter, fontsize=size, color=tc, fontweight="bold",
                ha="center", va="center", zorder=z + 1)


def chain(x0, y, n, *, pitch, z=4):
    """Thin backbone line behind a row of n beads; returns the bead centres."""
    xs = x0 + pitch * np.arange(n)
    ax.plot([xs[0], xs[-1]], [y, y], color=BEAD_E, lw=0.6, zorder=z,
            solid_capstyle="round")
    return xs


def pie(x, y, fracs, colors, *, r=1.15, ec=TEA, lw=0.6, z=5, start=90.0):
    a = start
    for f, c in zip(fracs, colors):
        sweep = 360.0 * f
        ax.add_patch(Wedge((x, y), r, a - sweep, a, facecolor=c, edgecolor="white",
                           lw=0.2, zorder=z))
        a -= sweep
    ax.add_patch(Circle((x, y), r, facecolor="none", edgecolor=ec, lw=lw, zorder=z + 1))


def layer_stack(x0, y0, x1, y1, *, n=3, off=0.8, ec=BLU, fc=BLU_F, lw=0.7,
                ls="solid", r=1.2, z=2):
    """A few offset cards: reads as 'a deep stack of layers'."""
    for i in reversed(range(n)):
        d = i * off
        rbox(x0 + d, y0 + d, x1 + d, y1 + d, ec=ec, fc=fc, lw=lw, ls=ls, r=r,
             z=z + (n - i))
    return (x0, y0, x1, y1)


def conv_glyph(xc, yc, *, cell=1.2, n=7, color=BLU, z=6):
    """Row of residue cells; filled window = kernel 3, dashed window = kernel 5."""
    x0 = xc - n * cell / 2
    g = 0.1 * cell
    for i in range(n):
        inner = abs(i - n // 2) <= 1
        ax.add_patch(Rectangle((x0 + i * cell + g, yc - cell / 2 + g), cell - 2 * g,
                               cell - 2 * g, facecolor=color if inner else "white",
                               edgecolor=color, lw=0.35, alpha=0.85 if inner else 1,
                               zorder=z))
    pad = 0.38 * cell
    ax.add_patch(Rectangle((xc - 2.5 * cell - 0.05, yc - cell / 2 - pad + g),
                           5 * cell + 0.1, cell + 2 * pad - 2 * g, facecolor="none",
                           edgecolor=color, lw=0.45, linestyle=(0, (1.2, 0.8)),
                           zorder=z + 1))


BLUE_MAP = LinearSegmentedColormap.from_list("b", ["#DCE8F5", "#2B6CB0"])


def emb_grid(x0, y0, vals, *, cw, ch, cmap=BLUE_MAP, z=4):
    nrow, ncol = vals.shape
    for j in range(ncol):
        for i in range(nrow):
            ax.add_patch(Rectangle((x0 + j * cw + 0.12, y0 + i * ch + 0.12),
                                   cw - 0.24, ch - 0.24, facecolor=cmap(vals[i, j]),
                                   edgecolor="none", zorder=z))


def mlp_glyph(x0, y0, x1, y1, layers, *, color, r=0.4, z=6):
    xs = np.linspace(x0, x1, len(layers))
    cols = []
    for x, n in zip(xs, layers):
        ys = [(y0 + y1) / 2] if n == 1 else list(np.linspace(y0, y1, n))
        cols.append([(x, y) for y in ys])
    for a, b in zip(cols[:-1], cols[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=0.22,
                        alpha=0.55, zorder=z)
    for col in cols:
        for (x, y) in col:
            ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=color,
                                lw=0.45, zorder=z + 1))


def funnel(x0, x1, yc, *, h0=3.6, h1=1.1, color=BLU, z=6):
    """Pooling: many residue vectors in (left), one vector out (right)."""
    pts = [(x0, yc - h0 / 2), (x1, yc - h1 / 2), (x1, yc + h1 / 2), (x0, yc + h0 / 2)]
    ax.add_patch(Polygon(pts, closed=True, facecolor="white", edgecolor=color,
                         lw=0.5, zorder=z))
    for k in range(4):
        yy = yc - h0 / 2 + (k + 0.5) * h0 / 4
        ax.plot([x0 - 0.9, x0 - 0.15], [yy, yy], color=color, lw=0.4, zorder=z)


def bars(x0, y0, vals, *, pitch, colors, scale, width=0.62, z=4, base=True):
    xs = x0 + pitch * (np.arange(len(vals)) + 0.5)
    for cx, v, c in zip(xs, vals, colors):
        h = v * scale
        ax.add_patch(Rectangle((cx - width * pitch / 2, min(y0, y0 + h)),
                               width * pitch, abs(h), facecolor=c, edgecolor="none",
                               zorder=z))
    if base:
        ax.plot([x0, x0 + pitch * len(vals)], [y0, y0], lw=0.4, color="#AEB6C2",
                zorder=z - 1)
    return xs


def badge(x, y, n, *, color=INK, r=1.75, z=9):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="white", lw=0.5, zorder=z))
    ax.text(x, y - 0.03, str(n), color="white", fontsize=5.0, fontweight="bold",
            ha="center", va="center", zorder=z + 1)


# flame outline in a unit box: x in [-0.45, 0.50], y in [0, 1] (cubic Beziers)
_FLAME = np.array([
    (0.06, 1.00),
    (0.22, 0.74), (0.50, 0.56), (0.47, 0.30),
    (0.44, 0.08), (0.24, 0.00), (0.00, 0.00),
    (-0.24, 0.00), (-0.45, 0.08), (-0.45, 0.30),
    (-0.45, 0.52), (-0.20, 0.64), (0.06, 1.00),
    (0.00, 0.00),
])
_FLAME_CODES = [Path.MOVETO] + [Path.CURVE4] * 12 + [Path.CLOSEPOLY]
# horizontal extent left / right of the anchor x, per unit glyph height
FLAME_EXT = (0.45 * 0.78, 0.50 * 0.78)
SNOW_EXT = (0.5 * np.cos(np.deg2rad(30)),) * 2


def flame(x, y, *, h=2.3, fit=None, z=7):
    """Trained-in-this-phase icon, anchored at (x, y) = vertical centre."""
    yb = y - h / 2
    for sc, col, lift in ((1.0, FIRE_O, 0.0), (0.55, FIRE_I, 0.04)):
        v = _FLAME * [h * 0.78 * sc, h * sc] + [x, yb + lift * h]
        ax.add_patch(PathPatch(Path(v, _FLAME_CODES), facecolor=col,
                               edgecolor="none", zorder=z))
    _marks.append(("flame", (x - FLAME_EXT[0] * h, yb, x + FLAME_EXT[1] * h, yb + h), fit))


def snowflake(x, y, *, h=2.3, color=ICE, lw=0.55, fit=None, z=7):
    """Frozen-in-this-phase icon. (x, y) is the centre of the glyph."""
    R = h / 2
    for k in range(6):
        a = np.deg2rad(90 + 60 * k)
        u = np.array([np.cos(a), np.sin(a)])
        ax.plot([x, x + R * u[0]], [y, y + R * u[1]], color=color, lw=lw,
                solid_capstyle="round", zorder=z)
        b = np.array([x, y]) + 0.58 * R * u
        for sgn in (1, -1):
            c = a + sgn * np.deg2rad(42)
            ax.plot([b[0], b[0] + 0.36 * R * np.cos(c)], [b[1], b[1] + 0.36 * R * np.sin(c)],
                    color=color, lw=lw * 0.85, solid_capstyle="round", zorder=z)
    _marks.append(("snowflake", (x - SNOW_EXT[0] * h, y - R, x + SNOW_EXT[1] * h, y + R),
                   fit))


ICON_H = 2.3   # flame / snowflake height next to a block name, mm
ICON_DY = 0.18  # text is centred on its line box (with descender room), so the
                # capitals' centre sits this far above the anchor; icons follow


def chip(xc, yc, s, *, w=7.0, h=4.0, ec=LINE, fc="white", lw=0.7, ls="solid",
         size=6.6, z=5):
    rect = rbox(xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2, ec=ec, fc=fc, lw=lw,
                ls=ls, r=0.9, z=z)
    text(xc, yc, s, size=size, fit=rect, z=z + 1)
    return rect


def named_box(x0, x1, yc, name, *, h=6.0, stack=False):
    """Predictor block as in panel a, small: name only."""
    if stack:
        rect = layer_stack(x0, yc - h / 2, x1, yc + h / 2, n=3, off=0.6, lw=0.6, r=0.9)
    else:
        rect = rbox(x0, yc - h / 2, x1, yc + h / 2, ec=BLU, fc=BLU_F, lw=0.6, r=0.9)
    text((x0 + x1) / 2, yc, name, size=S_TITLE - 0.4, weight="bold", color=BLU, fit=rect)
    return x1 + (1.2 if stack else 0.0)


def panel(x0, y0, x1, y1, letter, title, z=0):
    rbox(x0, y0, x1, y1, ec=PANEL_EC, fc="white", lw=0.6, r=2.0, z=z)
    text(x0 + 2.4, y1 - 3.0, letter, size=S_PANEL, weight="bold", ha="left")
    text(x0 + 6.6, y1 - 3.0, title, size=S_HEAD, weight="bold", ha="left",
         fit=(x0, y0, x1, y1))


# ---------------------------------------------------------------------------
# Example data (schematic, not model output)
# ---------------------------------------------------------------------------
SEQ = "MKTAYIAKQRQI"
SCORE = np.array([.20, .31, .27, .24, .86, .38, .22, .29, .12, .71, .33, .15])
TOP, BOT, RAND = [4, 9], [8, 11], [2, 6]          # k = ceil(0.10 * 12) = 2
assert sorted(np.argsort(-SCORE)[:2]) == TOP and sorted(np.argsort(SCORE)[:2]) == BOT

AA = "ACDEFGHIKLMNPQRSTVWY"
B62_Y = np.array([-2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7],
                 dtype=float)  # BLOSUM62 row of Y
PLM_LOGIT = np.array([0.2, 0.1, -0.6, -0.3, 2.4, -0.4, 1.5, 0.9, -0.2, 1.1,
                      0.4, -0.1, -0.8, 0.0, 0.1, 0.2, 0.3, 0.7, 1.6, 3.0])
iY = AA.index("Y")
guess = np.exp(PLM_LOGIT) / np.exp(PLM_LOGIT).sum()
comb = 1.0 * PLM_LOGIT + 0.5 * B62_Y                # logits added, then softmax
comb[iY] = -1e4                                      # original residue excluded
P = np.exp(comb - comb.max())
P /= P.sum()
top3 = list(np.argsort(-P)[:3])                      # F, W, H
PIE_COL = ["#1E6B6C", "#3F9A9B", "#86C5C5", "#D5E9E9"]
pie_fr = [P[i] for i in top3] + [1 - sum(P[i] for i in top3)]
p_col = [PIE_COL[top3.index(i)] if i in top3 else PIE_COL[3] for i in range(20)]

rng = np.random.default_rng(7)
EMB = rng.uniform(0.05, 1.0, size=(5, len(SEQ)))

# ===========================================================================
# (a) Model and counterfactual substitution
# ===========================================================================
def draw_ab():
    """Panel a. The x row is shared: the model runs to its
    right (head in line, selector branching up), and the counterfactual rows
    hang below it on the same residue positions (mask, then x~), with step 2 to
    the right of the mask row and step 4 (same predictor, named as above) on
    the x~ row."""
    panel(*AB, "a", "Model and counterfactual substitution")
    sel_y = AB[3] - 8.0          # selector -> s
    ym = sel_y - 11.0            # x -> DPLM-150M -> adapter -> h -> head -> y_hat
    r2 = ym - 11.5               # masked row + step 2
    r3 = r2 - 12.2               # x~ row + step 4

    # three sequence rows on the same residue positions
    xs = chain(12.0, ym, len(SEQ), pitch=2.5)
    chain(12.0, r2, len(SEQ), pitch=2.5)
    chain(12.0, r3, len(SEQ), pitch=2.5)
    for i, (x, c) in enumerate(zip(xs, SEQ)):
        if i in TOP:
            bead(x, ym, c, fc=ORG_F, ec=ORG, lw=0.9)
            ax.plot([x], [ym + 2.0], marker="^", ms=2.0, color=ORG, zorder=6)
            bead(x, r2, "?", fc="#E3E6EA", ec=TEA, lw=0.8, ls=(0, (1.3, 0.9)), tc=TEA)
            pie(x, r3, pie_fr, PIE_COL, r=1.2, lw=0.8)
            arrow((x, ym - 1.5), (x, r2 + 1.5), color=TEA, lw=0.7, ms=4.5)
            arrow((x, r2 - 1.5), (x, r3 + 1.6), color=TEA, lw=0.7, ms=4.5)
        else:
            for y in (ym, r2, r3):
                bead(x, y, c)
    text(xs[TOP[0]] + 1.2, (r2 + r3) / 2, r"$\tilde{e}$", size=S_MATH - 0.6, color=TEA,
         ha="left", fit=AB)
    text(8.6, ym, "$x$", size=S_MATH, fit=AB)
    text(8.6, r3, r"$\tilde{x}$", size=S_MATH, color=TEA, fit=AB)
    badge(4.4, r2, 1)
    badge(4.4, r3, 3)

    # model: x -> DPLM-150M -> adapter -> h -> head in line, selector branching up
    arrow((xs[-1] + 1.8, ym), (44.6, ym))
    dp = layer_stack(45.2, ym - 5.5, 63.2, ym + 5.5, n=3, off=0.8)
    text(54.2, ym, "DPLM-150M", size=S_TITLE, weight="bold", color=BLU, fit=dp)
    arrow((65.2, ym), (69.4, ym))
    ad = rbox(70.2, ym - 5.0, 86.6, ym + 5.0, ec=BLU, fc=BLU_F)
    text(78.4, ym + 2.3, "Adapter", size=S_TITLE, weight="bold", color=BLU, fit=ad)
    conv_glyph(78.4, ym - 1.9, cell=1.55)
    arrow((86.6, ym), (90.6, ym))
    hx0, hcw, hch = 91.4, 1.3, 1.6
    emb_grid(hx0, ym - 2.5 * hch, EMB, cw=hcw, ch=hch)
    hx1 = hx0 + hcw * len(SEQ)
    text((hx0 + hx1) / 2, ym + 5.6, "$h$", size=S_MATH, fit=AB)

    fork_x, bx0, bx1 = 110.0, 112.6, 131.6
    arrow((hx1 + 0.3, ym), (bx0, ym))
    elbow([(fork_x, ym), (fork_x, sel_y), (bx0, sel_y)])
    hd = rbox(bx0, ym - 4.0, bx1, ym + 4.0, ec=BLU, fc=BLU_F)
    text((bx0 + bx1) / 2, ym + 2.1, "Head", size=S_TITLE, weight="bold", color=BLU, fit=hd)
    funnel(bx0 + 3.6, bx0 + 6.4, ym - 1.7, h0=3.0, h1=1.0)
    mlp_glyph(bx0 + 9.0, ym - 3.1, bx1 - 3.0, ym + 0.3, (3, 4, 1), color=BLU, r=0.36)
    sl = rbox(bx0, sel_y - 4.0, bx1, sel_y + 4.0, ec=ORG, fc=ORG_F)
    text((bx0 + bx1) / 2, sel_y + 2.1, "Selector", size=S_TITLE, weight="bold", color=ORG,
         fit=sl)
    mlp_glyph(bx0 + 4.2, sel_y - 3.1, bx1 - 4.2, sel_y + 0.3, (4, 3, 1), color=ORG, r=0.36)
    # s -> pooling (dotted: sequence / pair tasks only; see caption)
    sx = bx0 + 5.0
    arrow((sx, sel_y - 4.0), (sx, ym + 4.0), color=ORG, lw=0.8, ls=DOTTED, ms=5.0)
    text(sx + 1.4, (sel_y + ym) / 2, "$s$", size=S_MATH - 0.4, color=ORG, ha="left", fit=AB)
    arrow((bx1, ym), (135.8, ym))
    chip(140.8, ym, r"$\hat{y}$", w=9.0, h=5.2, size=8.0)

    sb0, spitch = 136.4, 1.42
    arrow((bx1, sel_y), (sb0 - 0.4, sel_y))
    bar_col = [ORG if i in TOP else BLU if i in BOT else BAR_IDLE for i in range(len(SEQ))]
    sxs = bars(sb0, sel_y - 3.4, SCORE, pitch=spitch, colors=bar_col, scale=7.0, width=0.7)
    text(sb0 + spitch * 6, sel_y + 5.0, "$s$", size=S_MATH - 0.4, color=ORG, fit=AB)
    for i, cx in enumerate(sxs):
        if i in TOP:
            ax.plot([cx], [sel_y - 4.9], marker="^", ms=2.1, color=ORG, zorder=6)
        elif i in BOT:
            ax.plot([cx], [sel_y - 4.9], marker="v", ms=2.1, color=BLU, zorder=6)
        elif i in RAND:
            ax.plot([cx], [sel_y - 4.9], marker="o", ms=1.8, mfc="white", mec=GRY, mew=0.5,
                    zorder=6)

    # 2  DPLM guess (no gradient) + BLOSUM62 -> p -> soft residue e~
    y2b, bp, bs = r2 - 2.4, 1.02, 5.6
    arrow((xs[-1] + 1.7, r2), (46.6, r2), color=TEA)
    dm = layer_stack(47.2, r2 - 3.0, 54.6, r2 + 2.6, n=3, off=0.5, ls=DASHED, r=0.8, lw=0.6)
    text(50.9, r2 - 0.2, "DPLM", size=S_TINY, weight="bold", color=BLU, fit=dm)
    badge(44.6, r2 + 3.4, 2)
    arrow((56.2, r2), (59.0, r2), color=TEA)
    gx = 59.6
    gxs = bars(gx, y2b, guess / guess.max(), pitch=bp, colors=["#7E9CC8"] * 20, scale=bs)
    text(gxs[iY], y2b + bs + 0.9, "Y", size=S_TINY - 0.4, color=MUTED, weight="bold")
    text(gx + 20 * bp + 2.2, r2, "+", size=S_HEAD, weight="bold", color=TEA)
    bx = gx + 20 * bp + 4.4
    b_base = y2b + 1.6
    bxs = bars(bx, b_base, B62_Y / 7.0, pitch=bp,
               colors=["#9AA3AF" if v < 0 else "#5B6472" for v in B62_Y], scale=4.0)
    text(bxs[iY], b_base + 4.0 + 0.9, "Y", size=S_TINY - 0.4, color=MUTED, weight="bold")
    text(bx + 10 * bp, y2b - 2.6, "BLOSUM62", size=S_TINY, fit=AB)
    arrow((bx + 20 * bp + 0.8, r2), (bx + 20 * bp + 3.8, r2), color=TEA)
    px = bx + 20 * bp + 4.6
    pxs = bars(px, y2b, P / P.max(), pitch=bp, colors=p_col, scale=bs)
    text(pxs[iY], y2b - 1.1, "×", size=S_LABEL, color=RED, weight="bold")   # Y excluded
    for i in top3:
        text(pxs[i], y2b + bs * P[i] / P.max() + 1.0, AA[i], size=S_TINY - 0.4, color=TEA,
             weight="bold")
    text(px + 10 * bp, y2b - 2.6, "$p$", size=S_MATH - 0.4, fit=AB)
    arrow((px + 20 * bp + 0.8, r2), (px + 20 * bp + 4.2, r2), color=TEA)
    pie_x = px + 20 * bp + 8.0
    pie(pie_x, r2, pie_fr, PIE_COL, r=3.3, lw=0.8)
    ang = 90.0
    for f, i in zip(pie_fr[:3], top3):
        a = np.deg2rad(ang - 180 * f)
        text(pie_x + 2.0 * np.cos(a), r2 + 2.0 * np.sin(a), AA[i], size=S_TINY,
             color="white" if top3.index(i) < 2 else INK, weight="bold", z=9)
        ang -= 360 * f
    text(pie_x + 4.4, r2, r"$\tilde{e}$", size=S_MATH, color=TEA, ha="left", fit=AB)

    # 4  same predictor (named as above, same columns) -> y~ for each mode
    arrow((xs[-1] + 1.7, r3), (44.6, r3))
    badge(42.6, r3 + 3.8, 4)
    x = named_box(45.2, 63.2, r3, "DPLM-150M", stack=True)
    arrow((x + 0.4, r3), (69.6, r3))
    named_box(70.2, 86.6, r3, "Adapter")
    arrow((86.6, r3), (bx0 - 0.4, r3))
    head_r = named_box(bx0, bx1, r3, "Head")
    modes = ((4.1, r"$\tilde{y}_{\mathrm{top}}$", "^", ORG, ORG, "top-k"),
             (0.0, r"$\tilde{y}_{\mathrm{bot}}$", "v", BLU, BLU, "bottom-k"),
             (-4.1, r"$\tilde{y}_{\mathrm{rand}}$", "o", GRY, "white", "random-k"))
    for dy, lab, mk, col, mfc, name in modes:
        arrow((head_r, r3), (136.4, r3 + dy), color=col, lw=0.7, ms=4.6)
        chip(140.8, r3 + dy, lab, w=7.8, h=3.6, ec=col, size=6.4)
        # selection legend (markers as on s and x), one line per mode
        ax.plot([147.4], [r3 + dy], marker=mk, ms=2.1, color=col, mfc=mfc, mec=col,
                mew=0.5, zorder=6)
        text(148.9, r3 + dy, name, size=S_TINY, ha="left", fit=AB)


draw_ab()

# ===========================================================================
# (b) Alternating training
# ===========================================================================
panel(*C, "b", "Alternating training")
# Phase A card above Phase B card on shared columns, so only what changes
# between the phases differs: which block trains (flame) or is frozen
# (snowflake), which positions are swapped, which losses are computed and
# where their gradient goes (thick coloured arrow, ending in the block it
# updates). Dashed chip = no gradient (stop-gradient), as the dashed box in a.
SB_P = 1.25          # score-bar pitch
GRAD_LW = 1.1        # gradient arrows


class Cols:
    """Column positions shared by every row of one layout."""

    def __init__(self, sel, sb0, inp, prd, out):
        self.sel, self.sb0, self.inp, self.prd, self.out = sel, sb0, inp, prd, out
        self.sb1 = sb0 + SB_P * len(SEQ)


def mid(span):
    return (span[0] + span[1]) / 2


def right_of(t):
    return t.get_position()[0] + width_of(t)


def block(span, yc, name, col, fill, icon, *, h=5.2):
    """Block with its name and its flame / snowflake."""
    rect = rbox(span[0], yc - h / 2, span[1], yc + h / 2, ec=col, fc=fill, lw=0.7,
                r=0.9, z=5)
    t = text(0, yc, name, size=S_LABEL, weight="bold", color=col, ha="left", z=7)
    ext = FLAME_EXT if icon is flame else SNOW_EXT
    x = mid(span) - (width_of(t) + 1.0 + sum(ext) * ICON_H) / 2
    t.set_x(x)
    _fit.append((t, rect, name))
    icon(x + width_of(t) + 1.0 + ext[0] * ICON_H, yc + ICON_DY, h=ICON_H, fit=rect)
    return rect


def scores_used(cols, yc, groups):
    """Selector -> scores s (as in a); only the positions swapped are coloured
    and marked (top-k / bottom-k / random-k markers as in a)."""
    base = yc - 1.3
    colours = [BAR_IDLE] * len(SEQ)
    for idx, c, *_ in groups:
        for i in idx:
            colours[i] = c
    xs = bars(cols.sb0, base, SCORE, pitch=SB_P, colors=colours, scale=3.8, width=0.7)
    for idx, c, mk, mfc in groups:
        for i in idx:
            ax.plot([xs[i]], [base - 0.9], marker=mk, ms=2.0, color=c, mfc=mfc, mec=c,
                    mew=0.5, zorder=6)
    arrow((cols.sel[1], yc), (cols.sb0 - 0.5, yc))
    text(mid((cols.sel[1], cols.sb0)), yc + 1.2, "$s$", size=S_MATH - 0.8, color=ORG)


def swap_arrows(cols, y_from, ys_to):
    """Counterfactual substitution of (a): scores -> x~ rows."""
    for y in ys_to:
        arrow((cols.sb1 + 0.6, y_from), (cols.inp[0] - 0.4, y), color=TEA, lw=0.7, ms=4.6)


def io_rows(cols, rows):
    """x / x~ chip -> predictor -> y_hat / y~ chip, one row each."""
    for y, s_in, e_in, s_out, e_out, ls_out in rows:
        chip(mid(cols.inp), y, s_in, w=cols.inp[1] - cols.inp[0], h=C_CHIP, ec=e_in,
             size=6.2)
        arrow((cols.inp[1], y), (cols.prd[0], y))
        arrow((cols.prd[1], y), (cols.out[0], y))
        chip(mid(cols.out), y, s_out, w=cols.out[1] - cols.out[0], h=C_CHIP, ec=e_out,
             ls=ls_out, size=6.2)


def grad(points, col, *, head=True):
    """Gradient path (thick, phase colour); registered for the layout check."""
    if head:
        elbow(points, color=col, lw=GRAD_LW, ms=6.5)
    else:
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=col, lw=GRAD_LW, solid_capstyle="round", zorder=4)
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        _marks.append(("gradient", (min(x0, x1) - 0.2, min(y0, y1) - 0.2,
                                    max(x0, x1) + 0.2, max(y0, y1) + 0.2), None))


def task_stab(cols, y1, y2, box):
    """[y_hat] ~ [y]  L_task  and  [y~_bot] ~ [y_hat, stop-gradient]  L_stab,
    with the collector that starts Phase A's gradient; returns its x."""
    ends = []
    for y, target, ls, tag in ((y1, "$y$", "solid", r"$\mathcal{L}_{\mathrm{task}}$"),
                               (y2, r"$\hat{y}$", DASHED, r"$\mathcal{L}_{\mathrm{stab}}$")):
        text(cols.out[1] + 1.9, y, r"$\approx$", size=S_MATH)
        chip(cols.out[1] + 7.0, y, target, w=6.4, h=C_CHIP, ls=ls, size=6.2)
        ends.append(right_of(text(cols.out[1] + 11.4, y, tag, size=S_LABEL + 0.8,
                                  color=BLU, ha="left", fit=box)))
    xg = max(ends) + 1.6
    for y, e in zip((y1, y2), ends):
        grad([(e + 0.6, y), (xg, y)], BLU, head=False)
    return xg


def necessity(cols, yc, box):
    """Swapping top-k must change y_hat more than random-k, by margin delta;
    returns the right end of L_nec."""
    LX = cols.out[1] + 2.0
    yb = yc - 2.4
    ax.plot([LX + 0.5, LX + 13.0], [yb, yb], color="#AEB6C2", lw=0.4, zorder=3)
    ax.add_patch(Rectangle((LX + 1.6, yb), 3.2, 4.8, facecolor=ORG, edgecolor="none",
                           zorder=4))
    ax.add_patch(Rectangle((LX + 7.8, yb), 3.2, 1.8, facecolor=GRY, edgecolor="none",
                           zorder=4))
    ax.plot([LX + 7.0, LX + 11.8], [yb + 3.4, yb + 3.4], color=INK, lw=0.45,
            linestyle=(0, (1.2, 0.8)), zorder=5)
    text(LX + 12.3, yb + 3.4, r"$\delta$", size=S_LABEL + 0.4, ha="left")
    text(LX + 3.2, yb - 1.4, r"$\Delta_{\mathrm{top}}$", size=S_LABEL + 0.4, color=ORG)
    text(LX + 9.4, yb - 1.4, r"$\Delta_{\mathrm{rand}}$", size=S_LABEL + 0.4, color=GRY)
    return right_of(text(LX + 15.4, yc, r"$\mathcal{L}_{\mathrm{nec}}$",
                         size=S_LABEL + 0.8, color=ORG, ha="left", fit=box))


def sparsity(cols, y, sel_rect, box):
    """Mean score near rho, straight back into the selector's top."""
    t = text(cols.sb0 + 1.4, y, r"$\mathcal{L}_{\mathrm{sp}}$", size=S_LABEL + 0.8,
             color=ORG, ha="left", fit=box)
    text(right_of(t) + 1.2, y, r"$\bar{s} \approx \rho$", size=S_MATH - 0.6, ha="left",
         fit=box)
    xs = mid((sel_rect[0], sel_rect[2]))
    grad([(cols.sb0 + 0.8, y), (xs, y), (xs, sel_rect[3])], ORG)


X_HAT, Y_HAT = r"$x$", r"$\hat{y}$"
XT = {m: rf"$\tilde{{x}}_{{\mathrm{{{m}}}}}$" for m in ("bot", "top", "rand")}
YT = {m: rf"$\tilde{{y}}_{{\mathrm{{{m}}}}}$" for m in ("bot", "top", "rand")}


def draw_c():
    cols = Cols((21.0, 39.0), 45.0, (68.0, 80.0), (86.0, 110.0), (116.0, 128.0))
    CX0, CX1 = 6.0, 156.4
    card_b = (CX0, C[1] + 1.5, CX1, C[1] + 1.5 + C_CARD_B)
    card_a = (CX0, card_b[3] + 3.0, CX1, card_b[3] + 3.0 + C_CARD_A)
    assert card_a[3] + 6.0 <= C[3] + 1e-9
    CA = rbox(*card_a, ec=BLU, fc="#F5F9FD", lw=0.8, r=1.8)
    CB = rbox(*card_b, ec=ORG, fc="#FDF8F3", lw=0.8, r=1.8)

    # phase names; A then B within a batch, then the next batch (loop, left)
    ya, yb = mid(card_a[1::2]), mid(card_b[1::2])
    t = text(CX0 + 1.8, ya, "Phase A", size=S_TITLE + 0.3, weight="bold", color=BLU,
             ha="left", fit=CA)
    text(CX0 + 1.8, yb, "Phase B", size=S_TITLE + 0.3, weight="bold", color=ORG,
         ha="left", fit=CB)
    xm = CX0 + 1.8 + width_of(t) / 2
    arrow((xm, card_a[1]), (xm, card_b[3]))
    elbow([(CX0, yb), (CX0 - 2.6, yb), (CX0 - 2.6, ya), (CX0, ya)])

    # Phase A: the frozen selector picks bottom-k; the predictor learns the
    # label and to ignore the bottom-k swap
    y1 = card_a[3] - 3.4
    y2 = y1 - C_ROW
    block(cols.sel, y2, "Selector", ORG, ORG_F, snowflake)
    P = block(cols.prd, (y1 + y2) / 2, "Predictor", BLU, BLU_F, flame,
              h=C_ROW + C_CHIP + 1.4)
    scores_used(cols, y2, [(BOT, BLU, "v", BLU)])
    swap_arrows(cols, y2, [y2])
    io_rows(cols, [(y1, X_HAT, LINE, Y_HAT, LINE, "solid"),
                   (y2, XT["bot"], TEA, YT["bot"], BLU, "solid")])
    xg = task_stab(cols, y1, y2, CA)
    grad([(xg, y1), (xg, y2 - C_LANE), (mid(cols.prd), y2 - C_LANE), (mid(cols.prd), P[1])],
         BLU)

    # Phase B: the frozen predictor; the selector learns where a swap matters
    # (top-k vs random-k) and to keep its mean score near rho. No label y.
    y1 = card_b[3] - 3.4
    y2, y3 = y1 - C_ROW, y1 - 2 * C_ROW
    ys = (y2 + y3) / 2
    S = block(cols.sel, ys, "Selector", ORG, ORG_F, flame)
    block(cols.prd, y2, "Predictor", BLU, BLU_F, snowflake, h=2 * C_ROW + C_CHIP + 1.4)
    scores_used(cols, ys, [(TOP, ORG, "^", ORG), (RAND, GRY, "o", "white")])
    swap_arrows(cols, ys, [y2, y3])
    io_rows(cols, [(y1, X_HAT, LINE, Y_HAT, LINE, DASHED),
                   (y2, XT["top"], TEA, YT["top"], ORG, "solid"),
                   (y3, XT["rand"], TEA, YT["rand"], GRY, DASHED)])
    e = necessity(cols, ys, CB)
    grad([(e + 0.6, ys), (e + 1.6, ys), (e + 1.6, y3 - C_LANE), (mid(cols.sel), y3 - C_LANE),
          (mid(cols.sel), S[1])], ORG)
    sparsity(cols, y1, S, CB)


draw_c()

# ---------------------------------------------------------------------------
# layout check and output
# ---------------------------------------------------------------------------
fig.canvas.draw()
inv = ax.transData.inverted()


def data_bbox(t):
    bb = t.get_window_extent(RENDERER)
    (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
    return x0, y0, x1, y1


problems = []
fits = [(data_bbox(t), box, s) for t, box, s in _fit]
fits += [(bbox, box, name) for name, bbox, box in _marks if box is not None]
for (bx0, by0, bx1, by1), (x0, y0, x1, y1), s in fits:
    dx = max(0.0, x0 + 0.3 - bx0) + max(0.0, bx1 - (x1 - 0.3))
    dy = max(0.0, y0 - by0) + max(0.0, by1 - y1)
    if dx > 0.05 or dy > 0.05:
        problems.append(f"  overflow {dx:4.1f} x {dy:4.1f} mm : {s[:60]!r}")
items = [(t.get_text(), data_bbox(t)) for t in ax.texts if t.get_text().strip()]
items += [(name, bbox) for name, bbox, _ in _marks]
for i in range(len(items)):
    for j in range(i + 1, len(items)):
        (na, a), (nb, b) = items[i], items[j]
        if na == nb == "gradient":
            continue
        ox = min(a[2], b[2]) - max(a[0], b[0])
        oy = min(a[3], b[3]) - max(a[1], b[1])
        if ox > 0.15 and oy > 0.15:
            problems.append(f"  overlap {ox:3.1f} x {oy:3.1f} mm : {na[:28]!r} / {nb[:28]!r}")
print(f"canvas {W:.0f} x {H:.1f} mm")
print("layout check:", "OK" if not problems else f"{len(problems)} issue(s)")
print("\n".join(problems))

here = __file__.rsplit("/", 1)[0]
name = "fig1_overview_ab"
fig.savefig(f"{here}/{name}.pdf", format="pdf")
fig.savefig(f"{here}/{name}.png", dpi=300)
print(f"wrote {here}/{name}.pdf  +  .png")
