"""Shared style and data helpers for the results figures (fig_*.py).

Style follows Fig. 1 (fig1_overview.py): DejaVu Sans, Computer Modern maths,
selector / top-k = orange, predictor / bottom-k = blue, random-k = neutral gray,
ground-truth labels = near-black. Orange and blue pass every check of the
dataviz palette validator (CVD and normal-vision separation, contrast). The
gray is used only for the random control and always with its own marker shape;
it clears the CVD and normal-vision floors against both hues (dE 13.6 / 16.3).

Data come straight from the run directories under bignet_v1_0928/ and from
final_dataset/; every number a figure draws is recomputed here, with the same
rules as the aggregation scripts it mirrors (named in each figure script).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # bignet_v1_0928
DATA = ROOT.parent / "final_dataset"
# The manuscript reports the BLOSUM62 rerun (b62/), so that is the default.
# CFR_FIG_RUNS=reported restores the pre-2026-12-14 runs, in which a missing
# biopython made the substitution fall back to a constant matrix.
_REPORTED = {"liberis": "dl_b16sw2", "PDB": "d_base", "IEDB": "d_base"}
RUNS = (_REPORTED if os.environ.get("CFR_FIG_RUNS") == "reported"
        else {"liberis": "b62", "PDB": "b62", "IEDB": "b62"})
# evaluate_masking.py output: selector arm and positive-probability arm
MASK_DIRS = (("mask_abl", "mask_abl_prob") if os.environ.get("CFR_FIG_RUNS") == "reported"
             else ("b62_mask", "b62_mask_prob"))
TASKS = ("liberis", "PDB", "IEDB")
# 2026-12-30: PDB-Jespersen and SAbDab-Liberis were extended to five seeds; IEDB
# stays at three (reaching five there needs real training, ~58 min a seed, and its
# estimates are already tight). Use seeds_for(task), not SEEDS, in anything that
# reads our own runs. SEEDS is what remains valid for comparisons paired against
# the baseline CSVs, which exist for 42--44 only.
SEEDS_BY_TASK = {"liberis": (42, 43, 44, 45, 46),
                 "PDB": (42, 43, 44, 45, 46),
                 "IEDB": (42, 43, 44)}
SEEDS = (42, 43, 44)


def seeds_for(task):
    return SEEDS_BY_TASK.get(task, SEEDS)


RATIO = 0.10                                 # selection ratio rho
# t(0.975, df): ci95 picks the row from the sample size, so a figure that mixes
# seed counts cannot silently use the three-seed critical value.
TCRIT = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764}
T2 = TCRIT[2]                                # kept for callers that pass three seeds
MM = 1 / 25.4

INK, MUTED, LINE = "#1A1D23", "#5B6472", "#3F4654"
ORG, BLU, GRY = "#B2560D", "#2B6CB0", "#8C8C8C"
GRID, SPINE, BAND = "#E6E9EE", "#9AA3AF", "#F3F5F8"

S_TICK, S_LABEL, S_TITLE, S_PANEL, S_NOTE = 6.0, 6.6, 7.0, 8.5, 5.8
S_TICK_B, S_LABEL_B, S_PANEL_B, S_NOTE_B = 7.0, 8.0, 10.0, 6.6   # strong() sizes


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.hinting": "none",
        "text.hinting_factor": 1,
        "font.size": S_LABEL,
        "axes.labelsize": S_LABEL,
        "axes.labelcolor": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": S_TICK,
        "ytick.labelsize": S_TICK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "axes.grid": False,
        "legend.frameon": False,
        "legend.fontsize": S_LABEL,
        "savefig.dpi": 300,
    })


def figure(width_mm, height_mm):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM), dpi=300)


def grid(ax, axis="y", dotted=False):
    """Recessive hairline grid behind the data."""
    ax.grid(True, axis=axis, color=GRID, lw=0.5,
            ls=(0, (1, 2.2)) if dotted else "solid", zorder=0)
    ax.set_axisbelow(True)


def strong():
    """House style of the group's BiG-Net figures, applied on top of setup():
    larger type, bold axis labels, visible dark spines and a boxed legend.
    Colours stay as in Fig. 1 (they are the CVD-checked pair)."""
    plt.rcParams.update({
        "font.size": 7.6,
        "axes.labelsize": 8.0,
        "axes.labelweight": "bold",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.9,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.frameon": True,
        "legend.fontsize": 6.8,
        "legend.edgecolor": SPINE,
        "legend.facecolor": "white",
        "legend.framealpha": 1.0,
        "legend.borderpad": 0.45,
    })


def panel_title(ax, letter, title, *, dx_mm=-9.0, dy_mm=3.2):
    """Bold panel letter and title above the axes' top-left corner (as in Fig. 1)."""
    fig = ax.figure
    w, h = fig.get_size_inches() / MM
    bb = ax.get_position()
    x, y = bb.x0 + dx_mm / w, bb.y1 + dy_mm / h
    fig.text(x, y, letter, fontsize=S_PANEL, fontweight="bold", color=INK,
             ha="left", va="baseline")
    if title:
        fig.text(x + 4.2 / w, y, title, fontsize=S_TITLE, fontweight="bold", color=INK,
                 ha="left", va="baseline")


def ci95(values):
    """Mean and t-based 95% half-width over seeds, df taken from the sample."""
    v = np.asarray(values, float)
    return v.mean(), TCRIT[v.size - 1] * v.std(ddof=1) / math.sqrt(v.size)


def topk(v, k):
    return np.argsort(-v, kind="stable")[:k]


def k_of(n, ratio=RATIO):
    return max(1, int(math.ceil(n * ratio)))


def records(task, seed):
    """Per-residue test records written by cfr_mask_curve.save_records_npz."""
    p = ROOT / RUNS[task] / task / "cf_rationale" / f"seed_{seed}" / "test" / "residue_records.npz"
    return np.load(p, allow_pickle=True)


def proteins(rec):
    """Index arrays of the proteins every aggregation script keeps: at least one
    positive and at least one negative residue."""
    y, g = rec["y"], rec["group"]
    out = []
    for gi in range(int(rec["n_proteins"][0])):
        m = np.where(g == gi)[0]
        npos = int(y[m].sum())
        if 0 < npos < m.size:
            out.append(m)
    return out


def check_layout(fig):
    """Report text that leaves the canvas or overlaps other text (mm)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    w, h = fig.get_size_inches() * fig.dpi
    to_mm = 25.4 / fig.dpi
    hidden = set()                           # tick labels outside the view are not drawn
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps = (hi - lo) * 1e-6
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - eps <= tick.get_loc() <= hi + eps:
                    hidden.update((id(tick.label1), id(tick.label2)))
    texts = [t for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    boxes = [t.get_window_extent(r) for t in texts]
    problems = []
    for t, b in zip(texts, boxes):
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > w + 0.5 or b.y1 > h + 0.5:
            problems.append(f"  off canvas: {t.get_text()[:40]!r}")
    # annotate 는 기본값 annotation_clip=None 이라 앵커가 축 밖이면 라벨을
    # 통째로 숨긴다. 그린 적 없는 글자는 위 검사에 걸리지 않으므로 따로 본다.
    for ax in fig.axes:
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        for t in ax.texts:
            if not (t.get_visible() and t.get_text().strip()):
                continue
            if getattr(t, "xycoords", None) != "data" or t.get_annotation_clip() is False:
                continue
            x, y = t.xy
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                problems.append(f"  clipped by axes: {t.get_text()[:40]!r} "
                                f"at ({x:.4g}, {y:.4g})")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = boxes[i], boxes[j]
            ox = (min(a.x1, b.x1) - max(a.x0, b.x0)) * to_mm
            oy = (min(a.y1, b.y1) - max(a.y0, b.y0)) * to_mm
            if ox > 0.15 and oy > 0.15:
                problems.append(f"  overlap {ox:.1f} x {oy:.1f} mm: "
                                f"{texts[i].get_text()[:24]!r} / {texts[j].get_text()[:24]!r}")
    print("layout check:", "OK" if not problems else f"{len(problems)} issue(s)")
    for p in problems:
        print(p)
    return not problems


def save(fig, name):
    check_layout(fig)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", format=ext)
    print(f"wrote {HERE / name}.pdf  +  .png")


def expect(label, got, want, tol):
    """Guard: the figure must draw the numbers reported in 5_6절_인계_근거자료.md."""
    ok = abs(got - want) <= tol
    print(f"  {'ok ' if ok else 'BAD'} {label:<44} {got:9.4f}  (reported {want})")
    if not ok:
        raise SystemExit(f"{label}: {got:.4f} differs from the reported {want}")
