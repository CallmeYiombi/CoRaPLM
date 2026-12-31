#!/usr/bin/env python3
"""The two read-outs of a selection disagree.

For every test protein the same number of residues, ceil(0.10 L), is taken
either by selector score or by the predictor's own positive probability.

a  Overlap with the annotated epitope / paratope labels, as lift over random
   picks of the same size (1 = chance).  The predictor's probability overlaps
   the annotation more, on all three tasks.
b  What the prediction loses when exactly those residues are masked, minus the
   loss for random picks (0 = no dependence).  Here the order reverses: the
   selector's residues are the ones the prediction depends on.

Bars are the mean over seeds 42/43/44, error bars the t-based 95 % CI.  Values
are recomputed from the run directories exactly as agg_epitope_vs_prob.py and
compare_selection_source.py do.

    python3 fig4_dissociation.py    -> fig4_dissociation.pdf / .png
"""

from __future__ import annotations

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from figcommon import (BLU, INK, LINE, MASK_DIRS, MUTED, ORG, ROOT, S_NOTE_B, S_TICK_B, seeds_for,
                       ci95, expect, figure, grid, k_of, panel_title, proteins,
                       records, save, setup, strong, topk)

TASKS3 = ("PDB", "liberis", "IEDB")
SHORT = {"PDB": "PDB-\nJespersen", "liberis": "SAbDab-\nLiberis", "IEDB": "IEDB"}
SRC = (("selector", "selector score", ORG),
       ("prob", "predictor probability", BLU))


def lifts(task):
    out = {k: [] for k, *_ in SRC}
    for seed in seeds_for(task):
        rec = records(task, seed)
        y, prob, score = rec["y"], rec["prob"], rec["score"]
        rng = np.random.default_rng(seed)
        acc, ref = {k: [] for k, *_ in SRC}, []
        for m in proteins(rec):
            yy, k = y[m], k_of(m.size)
            acc["selector"].append(yy[topk(score[m], k)].sum() / k)
            acc["prob"].append(yy[topk(prob[m], k)].sum() / k)
            ref.append(np.mean([yy[rng.choice(yy.size, k, replace=False)].sum()
                                for _ in range(100)]) / k)
        base = np.mean(ref)
        for key in acc:
            out[key].append(np.mean(acc[key]) / base)
    return out


def dependence(task):
    out = {}
    for key, root in zip(("selector", "prob"), MASK_DIRS):
        v = []
        for seed in seeds_for(task):
            # b62_mask* keeps one directory per (task, seed); mask_abl* pooled the seeds
            stem = task if root.startswith("mask_abl") else f"{task}_s{seed}"
            p = ROOT / root / stem / task / f"seed_{seed}" / "condition_metrics.csv"
            g = pd.read_csv(p).groupby("condition")["drop_macro_average_precision"].mean()
            v.append(g["Targeted"] - g["Random"])
        out[key] = v
    return out


lift = {t: lifts(t) for t in TASKS3}
dep = {t: dependence(t) for t in TASKS3}

print("checks against the reported values")
# 2026-12-30: PDB-Jespersen and SAbDab-Liberis are now five seeds, IEDB still three.
# Three-seed values were liberis (5.9797, 9.1751), PDB (2.6972, 3.9176).
# 2026-12-21: BLOSUM62 rerun (b62/). Pre-rerun selector lifts were liberis 3.953,
# PDB 1.184, IEDB 1.000; the predictor-probability column barely moved.
for t, (ls, lp) in {"liberis": (5.5455, 9.1832), "PDB": (2.5623, 3.9156),
                    "IEDB": (1.0549, 1.8745)}.items():
    expect(f"{t} lift selector", np.mean(lift[t]["selector"]), ls, 0.0006)
    expect(f"{t} lift predictor probability", np.mean(lift[t]["prob"]), lp, 0.0006)
# Three-seed values were liberis (0.0180, 0.0006), PDB (0.0682, 0.0375).
# Pre-rerun: liberis (0.0307, 0.0004), PDB (0.0864, 0.0379), IEDB (0.0031, -0.0011).
for t, (ds, dp) in {"liberis": (0.0160, 0.0014), "PDB": (0.0592, 0.0364),
                    "IEDB": (0.0021, 0.0004)}.items():
    expect(f"{t} top-random selector", np.mean(dep[t]["selector"]), ds, 0.0001)
    expect(f"{t} top-random predictor", np.mean(dep[t]["prob"]), dp, 0.0001)

setup()
strong()
fig = figure(160, 68)
A = fig.add_axes([0.075, 0.195, 0.385, 0.620])
B = fig.add_axes([0.590, 0.195, 0.385, 0.620])

BW = 0.30
pos = np.arange(len(TASKS3))
S_VAL = S_NOTE_B - 0.6          # 값 라벨은 막대에 닿지 않도록 한 호수 작게


def bars(ax, data, fmt, dx_pt=0.0):
    top = ax.get_ylim()[1]          # 라벨을 놓기 전에 ylim 이 정해져 있어야 한다
    for j, (key, _, col) in enumerate(SRC):
        off = (j - 0.5) * BW
        mean = np.array([ci95(data[t][key])[0] for t in TASKS3])
        half = np.array([ci95(data[t][key])[1] for t in TASKS3])
        ax.bar(pos + off, mean, BW, color=col, lw=0.6, edgecolor=INK, zorder=3,
               yerr=half, error_kw=dict(ecolor=INK, elinewidth=0.7, capsize=1.4,
                                        capthick=0.7, zorder=4))
        for p, mu, h in zip(pos + off, mean, half):
            y = mu + h if mu >= 0 else max(0.0, mu + h)
            xo, ha = (1 if off > 0 else -1) * dx_pt, "center"
            if y > top:
                # 오차막대가 축 위로 벗어나면 annotate 가 라벨을 통째로 숨긴다.
                # 그럴 때는 막대 머리 옆에 두어 수염과 겹치지 않게 한다.
                y, xo, ha = mu, (1 if off > 0 else -1) * 5.5, ("left" if off > 0 else "right")
            ax.annotate(fmt.format(mu), (p, y), textcoords="offset points",
                        xytext=(xo, 3.0), ha=ha,
                        va="bottom", fontsize=S_VAL, fontweight="bold",
                        color=INK, zorder=5)


# ---- a  overlap with the annotated labels ---------------------------------
grid(A, dotted=True)
A.set_ylim(0, 11.6)
bars(A, lift, "{:.2f}")
A.axhline(1.0, color=LINE, lw=0.8, ls=(0, (3, 2)), zorder=2)
A.annotate("chance", (-0.58, 1.0), textcoords="offset points", xytext=(1, 2.0),
           ha="left", va="bottom", fontsize=S_NOTE_B, color=MUTED)
A.set_yticks([0, 2, 4, 6, 8, 10])
A.set_ylabel("Lift over random ($\\times$)", labelpad=2.0)
panel_title(A, "(a)", "", dx_mm=-11.0, dy_mm=2.2)

# ---- b  dependence of the prediction --------------------------------------
grid(B, dotted=True)
B.set_ylim(-0.022, 0.215)
bars(B, dep, "{:.3f}", dx_pt=4.0)   # 짝을 좌우로 벌려 숫자 겹침 방지
B.axhline(0.0, color=INK, lw=0.8, zorder=2)
B.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
B.set_ylabel("Macro PR drop $-$ random", labelpad=2.0)
panel_title(B, "(b)", "", dx_mm=-11.0, dy_mm=2.2)

for ax in (A, B):
    ax.set_xlim(-0.62, len(TASKS3) - 0.38)
    ax.set_xticks(pos)
    ax.set_xticklabels([SHORT[t] for t in TASKS3], fontsize=S_TICK_B,
                       fontweight="bold", color=INK, linespacing=0.95)
    ax.tick_params(axis="x", length=0, pad=1.5)

handles = [mpatches.Patch(facecolor=c, edgecolor=INK, lw=0.6, label=lab)
           for _, lab, c in SRC]
fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.53, -0.012),
           handlelength=1.3, handleheight=0.8, columnspacing=1.6, handletextpad=0.5,
           fontsize=S_NOTE_B + 0.4)

save(fig, "fig4_dissociation")
