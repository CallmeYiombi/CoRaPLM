#!/usr/bin/env python3
"""Faithfulness: performance-based masking curve on a common, normalized scale.

Same data as fig_masking_curve.py (mask_performance_curve.json, seeds 42-44),
but the drop is divided by the attainable range (base - no-skill floor), so the
three tasks share one axis and the curves read as a share of what the metric
can lose.  Panel d gives the top - random gap with its t-based 95 % CI.
Numbers match agg_curve.py and Table 3 of the manuscript.

    python3 fig3_faithfulness.py    -> fig3_faithfulness.pdf / .png
"""

from __future__ import annotations

import json

import matplotlib.lines as mlines
import numpy as np

from figcommon import (BLU, GRY, INK, MUTED, ORG, ROOT, RUNS, S_NOTE_B, TCRIT, seeds_for,
                       expect, figure, grid, panel_title, save, setup, strong)

RATIOS = ("0.05", "0.10", "0.20", "0.30")
X = np.array([5.0, 10.0, 20.0, 30.0])
MODES = (("top", "top-$k$", ORG, "^", ORG),
         ("random", "random-$k$", GRY, "o", "white"),
         ("bottom", "bottom-$k$", BLU, "v", BLU))
TITLES = {"PDB": "PDB-Jespersen", "liberis": "SAbDab-Liberis", "IEDB": "IEDB"}
PANELS = ("PDB", "liberis", "IEDB")


def load(task):
    """Normalized drop (%) per seed and ratio, for each selection mode."""
    runs = []
    for seed in seeds_for(task):
        p = ROOT / RUNS[task] / task / "cf_rationale" / f"seed_{seed}" / "test" / "mask_performance_curve.json"
        runs.append(json.loads(p.read_text()))
    rng = np.array([r["base"]["macro_pr_auc"] - r["base"]["macro_pr_floor"] for r in runs])
    out = {}
    for m, *_ in MODES:
        d = np.array([[r["curve"][q][m]["macro_pr_drop_from_base"] for q in RATIOS]
                      for r in runs])
        out[m] = d / rng[:, None] * 100.0                      # seeds x ratios
    base = np.array([r["base"]["macro_pr_auc"] for r in runs]).mean()
    floor = np.array([r["base"]["macro_pr_floor"] for r in runs]).mean()
    return out, base, floor


curves = {t: load(t) for t in PANELS}

print("checks against Table 3 (normalized drop, %)")
# 2026-12-30: PDB-Jespersen and SAbDab-Liberis are now five seeds, IEDB still three.
# Three-seed values were PDB (18.46, 27.72, 35.63, 41.21), liberis (0.22, 1.50, 8.08, 29.87).
# 2026-12-21: BLOSUM62 rerun (b62/). Pre-rerun values were
# PDB (16.2, 27.8, 39.8, 54.4), liberis (0.6, 4.2, 13.3, 46.8), IEDB (3.1, 7.9, 19.1, 34.0).
for t, want in {"PDB": (16.38, 24.57, 34.04, 39.34), "liberis": (0.34, 1.39, 8.03, 28.92),
                "IEDB": (2.09, 6.16, 14.25, 16.83)}.items():
    got = curves[t][0]["top"].mean(axis=0)
    for q, g, w in zip(RATIOS, got, want):
        expect(f"{t} top {q}", g, w, 0.06)

setup()
strong()
fig = figure(160, 70)
W, H, Y = 0.258, 0.640, 0.185
AX = [fig.add_axes([0.085 + i * 0.315, Y, W, H]) for i in range(3)]

for ax, task in zip(AX, PANELS):
    cur, base, floor = curves[task]
    grid(ax, dotted=True)
    for m, label, col, mk, mfc in MODES:
        v = cur[m]
        mean = v.mean(axis=0)
        half = TCRIT[v.shape[0] - 1] * v.std(axis=0, ddof=1) / np.sqrt(v.shape[0])
        ax.fill_between(X, mean - half, mean + half, color=col, alpha=0.15, lw=0, zorder=2)
        ax.plot(X, mean, color=col, lw=1.6, zorder=3)
        ax.plot(X, mean, ls="none", marker=mk, ms=4.2, mfc=mfc, mec=col, mew=1.0, zorder=4)
    ax.set_xlim(2, 33)
    ax.set_ylim(-5, 82)
    ax.set_xticks([5, 10, 20, 30])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Perturbed residues (%)")
    if ax is AX[0]:
        ax.set_ylabel("Normalized PR drop (%)")
    else:
        ax.set_yticklabels([])
    ax.annotate(f"base {base:.3f} / floor {floor:.3f}", (0.5, 0.995),
                xycoords="axes fraction", ha="center", va="top",
                fontsize=S_NOTE_B, color=MUTED)
    top30 = cur["top"].mean(axis=0)[-1]
    ax.annotate(f"{top30:.0f}%", (X[-1], top30), textcoords="offset points",
                xytext=(-1, 6), fontsize=S_NOTE_B, fontweight="bold", color=ORG,
                ha="center")
    i = PANELS.index(task)
    panel_title(ax, "(%s)" % "abc"[i], "", dx_mm=-10.0 if i == 0 else -2.5,
                dy_mm=2.2)

handles = [mlines.Line2D([], [], color=c, marker=mk, ms=4.2, mfc=mfc, mec=c, lw=1.6,
                         label=lab) for _, lab, c, mk, mfc in MODES]
fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.015),
           handlelength=1.8, columnspacing=1.6, handletextpad=0.5, fontsize=S_NOTE_B)

save(fig, "fig3_faithfulness")
