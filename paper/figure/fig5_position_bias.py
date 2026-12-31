#!/usr/bin/env python3
"""Position bias: how much of the residue benchmarks a picker without a model reaches.

a  Share of the test proteins whose top-k contains each absolute position (mean
   of seeds 42-44), for the three residue tasks.  SAbDab-Liberis also carries
   the share of the training antibodies in which that position is annotated
   paratope.  Positions are 1-based.
b  Label lift of three pickers: the selector, a picker that sees only the
   selector's own position counts with the protein left out (LOO), and one that
   sees only the position counts of the training labels.  Pickers that never
   look at a sequence reach the selector's lift.
c  Per-protein macro ROC-AUC of the model against a baseline with no language
   model: position features plus an amino-acid +-7 window, logistic regression.
   The baseline is close on SAbDab-Liberis and IEDB, far behind on
   PDB-Jespersen.

Profiles and lifts are recomputed here, as agg_pos_control.py does; the lifts
are the ones of Table S5.  The no-model ROC values are read from
src/reports/baseline_<task>.json, written by `cfr_eval_ext.py baseline`, and
every number drawn is checked against the reported one.

    python3 fig5_position_bias.py     -> fig5_position_bias.pdf / .png
"""

from __future__ import annotations

import ast
import collections
import json

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from figcommon import (BLU, DATA, GRY, INK, LINE, ORG, ROOT, seeds_for,
                       S_NOTE_B, S_TICK_B, ci95, expect, figure, grid, k_of,
                       panel_title, proteins, records, save, setup, strong, topk)

NPOS = 40000                                   # agg_pos_control.py array size
LOO_ORG = "#E0A060"
BAND = "#EFD9C2"
REPORTS = ROOT.parent / "src" / "reports"      # cfr_eval_ext.py baseline output
TASKS3 = ("PDB", "liberis", "IEDB")
NAMES = {"PDB": "PDB-Jespersen", "liberis": "SAbDab-Liberis", "IEDB": "IEDB"}
SHORT = {"PDB": "PDB-\nJespersen", "liberis": "SAbDab-\nLiberis", "IEDB": "IEDB"}


# ---------------------------------------------------------------- data ----
def label_positions(task, split):
    df = pd.read_csv(DATA / task / f"{split}_{task}_data.csv")
    return df.X.astype(str).tolist(), [np.asarray(ast.literal_eval(v), int) for v in df.Y]


def position_lifts(task):
    """selector, selector-position LOO and train-label-position lifts per seed."""
    seqs, labs = label_positions(task, "train")
    prior = np.zeros(NPOS)
    for seq, idx in zip(seqs, labs):
        if len(idx) == 0 or len(seq) == 0:
            continue
        prior[idx[idx < NPOS]] += 1
    out = {"sel": [], "loo": [], "train": []}
    for seed in seeds_for(task):
        rec = records(task, seed)
        y, score, pos = rec["y"], rec["score"], rec["position"]
        groups, sel_abs = [], np.zeros(NPOS)
        for m in proteins(rec):
            k = k_of(m.size)
            a = topk(score[m], k)
            groups.append((m, k, a))
            pa = pos[m][a]
            sel_abs[pa[pa < NPOS]] += 1
        rng = np.random.default_rng(seed)
        prec, rand = {key: [] for key in out}, []
        for m, k, a in groups:
            yy, p = y[m], pos[m]
            own = np.zeros(NPOS)
            pa = p[a]
            own[pa[pa < NPOS]] += 1
            pc = np.clip(p, 0, NPOS - 1)
            for key, picks in (("sel", a), ("loo", topk((sel_abs - own)[pc], k)),
                               ("train", topk(prior[pc], k))):
                prec[key].append(yy[picks].sum() / k)
            rand.append(np.mean([yy[rng.choice(yy.size, k, replace=False)].sum()
                                 for _ in range(100)]) / k)
        base = np.mean(rand)
        for key in out:
            out[key].append(np.mean(prec[key]) / base)
    return out


def macro_roc(task):
    """Per-protein ROC-AUC of the model, averaged over proteins, per seed."""
    out = []
    for seed in seeds_for(task):
        rec = records(task, seed)
        y, prob = rec["y"], rec["prob"]
        out.append(float(np.mean([roc_auc_score(y[m], prob[m]) for m in proteins(rec)])))
    return out


def cheap_roc(task):
    """Macro ROC-AUC of the no-model position + amino-acid window baseline."""
    d = json.loads((REPORTS / f"baseline_{task}.json").read_text())
    return float(d["pos_plus_window7_logreg"]["macro_roc_auc"])


def profile(task, n):
    """Share of test proteins whose top-k contains each absolute position."""
    out = []
    for seed in seeds_for(task):
        rec = records(task, seed)
        cnt, g = np.zeros(n), proteins(rec)
        for m in g:
            p = rec["position"][m][topk(rec["score"][m], k_of(m.size))]
            cnt[p[p < n]] += 1
        out.append(cnt / len(g))
    return np.mean(out, 0), len(g)


def profile_seed(task, n, seed):
    """profile() for one seed, so the across-seed range can be reported."""
    rec = records(task, seed)
    cnt, g = np.zeros(n), proteins(rec)
    for m in g:
        p = rec["position"][m][topk(rec["score"][m], k_of(m.size))]
        cnt[p[p < n]] += 1
    return cnt / len(g)


def peak_union(task, lo, hi):
    """Share of proteins whose top-k contains at least one position in [lo, hi]
    (0-based, inclusive): the "same absolute positions" claim of Section 4.9."""
    want, out = set(range(lo, hi + 1)), []
    for seed in seeds_for(task):
        rec, hit = records(task, seed), 0
        g = proteins(rec)
        for m in g:
            p = rec["position"][m][topk(rec["score"][m], k_of(m.size))]
            hit += bool(want & set(p.tolist()))
        out.append(hit / len(g))
    return float(np.mean(out)), float(np.min(out)), float(np.max(out))


def train_label_profile(task, n):
    _, labs = label_positions(task, "train")
    f = np.zeros(n)
    for idx in labs:
        f[np.unique(idx[idx < n])] += 1
    return f / len(labs), len(labs)


lift = {t: position_lifts(t) for t in TASKS3}
roc_model = {t: macro_roc(t) for t in TASKS3}
roc_cheap = {t: cheap_roc(t) for t in TASKS3}

print("checks against agg_pos_control.py (= Table S5)")
# 2026-12-21: BLOSUM62 rerun (b62/). Pre-rerun: liberis (3.953, 2.648, 6.448),
# PDB (1.184, 1.112, 1.399), IEDB (1.000, 0.996, 1.026). The train-label control
# uses no model, so only the selector and LOO columns moved.
# 2026-12-30: five seeds for SAbDab-Liberis and PDB-Jespersen, three for IEDB.
# Three-seed values were liberis (5.980, 3.595, 6.448), PDB (2.697, 1.269, 1.399).
for t, want in {"liberis": (5.546, 3.485, 6.455), "PDB": (2.562, 1.248, 1.398),
                "IEDB": (1.055, 0.964, 1.026)}.items():
    for key, w in zip(("sel", "loo", "train"), want):
        expect(f"{t} lift {key}", np.mean(lift[t][key]), w, 0.0006)
print("checks of the macro ROC comparison")
# 2026-12-21: model column from b62/; the no-model baselines are unchanged.
for t, (wm, wc) in {"PDB": (0.8038, 0.6345), "liberis": (0.9991, 0.9870),
                    "IEDB": (0.6273, 0.5926)}.items():
    expect(f"{t} macro ROC model", np.mean(roc_model[t]), wm, 0.0006)
    expect(f"{t} macro ROC no-model baseline", roc_cheap[t], wc, 0.0006)

NL = 130
lib_sel, n_lib_test = profile("liberis", NL)
lib_lab, n_lib_train = train_label_profile("liberis", NL)
NS = 60
iedb_sel, n_iedb = profile("IEDB", NS)
pdb_sel, n_pdb = profile("PDB", NS)
lib_seqs, _ = label_positions("liberis", "test")
print(f"  SAbDab-Liberis {n_lib_test} test / {n_lib_train} train antibodies; peaks "
      + ", ".join(f"{p + 1}:{lib_sel[p]:.0%}" for p in np.argsort(-lib_sel)[:5]))
print(f"  IEDB {n_iedb} proteins, position 1 in {iedb_sel[0]:.0%}; "
      f"PDB-Jespersen {n_pdb} proteins, highest position {pdb_sel.max():.0%}")
lib_union, lib_union_min, lib_union_max = peak_union("liberis", 35, 38)   # 0-based, = 36-39
print(f"  SAbDab-Liberis: one of positions 36-39 selected in {lib_union:.0%} "
      f"of antibodies ({lib_union_min:.0%}-{lib_union_max:.0%} across seeds)")
iedb_per_seed = [float(profile_seed("IEDB", 1, sd)[0]) for sd in seeds_for("IEDB")]
print(f"  IEDB: first residue selected in {np.mean(iedb_per_seed):.0%} of proteins "
      f"({min(iedb_per_seed):.0%}-{max(iedb_per_seed):.0%} across seeds)")
# 2026-12-21: BLOSUM62 rerun. Pre-rerun these were 91% (88-97%) and 88% (78-100%).
assert lib_union_min > 0.70, "Section 4.6 claims most antibodies, measured 75-87%"
assert iedb_sel[0] > 0.70, "IEDB first residue, measured 76%"

# ---------------------------------------------------------------- draw ----
setup()
strong()
fig = figure(160, 93)
TOP_Y, TOP_H = 0.645, 0.290
BOT_Y, BOT_H = 0.113, 0.290
A = fig.add_axes([0.070, TOP_Y, 0.440, TOP_H])         # SAbDab-Liberis profile
B = fig.add_axes([0.605, TOP_Y, 0.355, TOP_H])         # IEDB and PDB-Jespersen
C = fig.add_axes([0.070, BOT_Y, 0.375, BOT_H])         # label lift
D = fig.add_axes([0.605, BOT_Y, 0.375, BOT_H])         # macro ROC-AUC

# ---- a  SAbDab-Liberis: selected positions against labelled positions ----
grid(A, dotted=True)
x = np.arange(1, NL + 1)
A.axvspan(35.5, 39.5, color=BAND, lw=0, zorder=1)
A.bar(x, 100 * lib_sel, width=0.9, color=ORG, lw=0, zorder=3)
A.step(x, 100 * lib_lab, where="mid", color=INK, lw=0.9, zorder=4)
# 2026-12-22: after the BLOSUM62 rerun the most selected single positions are 22
# and 86, outside the 36-39 band, so both are marked (Section 4.6).
for pos in (22, 86):
    A.annotate(str(pos), (pos, 100 * lib_sel[pos - 1]), textcoords="offset points",
               xytext=(0, 1.6), ha="center", va="bottom", color=INK,
               fontsize=S_TICK_B - 0.4, zorder=5)
A.set_xlim(0, NL + 1)
A.set_ylim(0, 104)
A.set_xticks([1, 20, 40, 60, 80, 100, 120])
A.set_yticks([0, 50, 100])
A.set_xlabel("Sequence position", labelpad=2.0)
A.set_ylabel("Antibodies (%)", labelpad=2.0)
A.legend([mpatches.Patch(facecolor=ORG, edgecolor=INK, lw=0.4),
          mlines.Line2D([], [], color=INK, lw=0.9)],
         ["selected (test)", "paratope (train)"], loc="upper right",
         bbox_to_anchor=(1.02, 1.04), handlelength=1.2, handletextpad=0.5,
         fontsize=S_NOTE_B - 0.4, borderpad=0.3, labelspacing=0.3)
panel_title(A, "(a)", "", dx_mm=-9.0, dy_mm=2.4)

# ---- b  IEDB and PDB-Jespersen -------------------------------------------
grid(B, dotted=True)
xs = np.arange(1, NS + 1)
B.plot(xs, 100 * iedb_sel, color=ORG, lw=1.4, zorder=4)
B.plot(xs, 100 * pdb_sel, color=BLU, lw=1.4, zorder=3)
B.set_xlim(0, NS + 1)
B.set_ylim(0, 104)
B.set_xticks([1, 20, 40, 60])
B.set_yticks([0, 50, 100])
B.set_xlabel("Sequence position", labelpad=2.0)
B.set_ylabel("Proteins (%)", labelpad=2.0)
B.legend([mlines.Line2D([], [], color=ORG, lw=1.4),
          mlines.Line2D([], [], color=BLU, lw=1.4)],
         ["IEDB", "PDB-Jespersen"], loc="upper right", bbox_to_anchor=(1.03, 1.04),
         handlelength=1.2, handletextpad=0.5, fontsize=S_NOTE_B - 0.4,
         borderpad=0.3, labelspacing=0.3)
panel_title(B, "(b)", "", dx_mm=-9.0, dy_mm=2.4)

# ---- c  label lift of pickers that never read a sequence -----------------
grid(C, dotted=True)
SER = (("sel", "selector", ORG), ("loo", "selector positions (LOO)", LOO_ORG),
       ("train", "label positions (train)", GRY))
pos3 = np.arange(len(TASKS3))
BW, STEP = 0.23, 0.27
C.set_ylim(0, 7.6)                  # 라벨을 놓기 전에 ylim 이 정해져 있어야 한다
C_TOP = C.get_ylim()[1]
for j, (key, _, col) in enumerate(SER):
    off = (j - 1) * STEP
    mean = np.array([ci95(lift[t][key])[0] for t in TASKS3])
    half = np.array([ci95(lift[t][key])[1] for t in TASKS3])
    C.bar(pos3 + off, mean, BW, color=col, lw=0.5, edgecolor=INK, zorder=3,
          yerr=half, error_kw=dict(ecolor=INK, elinewidth=0.6, capsize=1.2,
                                   capthick=0.6, zorder=4))
    for p, mu, h in zip(pos3 + off, mean, half):
        y, xo, ha = mu + h, (j - 1) * 2.2, "center"
        if y > C_TOP:
            # 오차막대가 축 위로 벗어나면 annotate 가 라벨을 통째로 숨긴다.
            y, xo, ha = mu, -5.5, "right"
        C.annotate(f"{mu:.2f}", (p, y), textcoords="offset points",
                   xytext=(xo, 3.0), ha=ha, va="bottom",
                   fontsize=S_NOTE_B - 0.6, fontweight="bold", color=INK, zorder=5)
C.axhline(1.0, color=LINE, lw=0.8, ls=(0, (3, 2)), zorder=2)
C.set_yticks([0, 2, 4, 6])
C.set_ylabel("Label lift ($\\times$)", labelpad=2.0)
C.legend([mpatches.Patch(facecolor=c, edgecolor=INK, lw=0.5) for _, _, c in SER]
         + [mlines.Line2D([], [], color=LINE, lw=0.8, ls=(0, (3, 2)))],
         [lab for _, lab, _ in SER] + ["chance (lift 1)"],
         loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, columnspacing=1.0,
         handlelength=1.2, handleheight=0.8, handletextpad=0.5, labelspacing=0.3,
         fontsize=S_NOTE_B - 0.8, borderpad=0.3)
panel_title(C, "(c)", "", dx_mm=-9.0, dy_mm=2.4)

# ---- d  the same benchmarks without a language model ---------------------
grid(D, dotted=True)
BW2, STEP2 = 0.30, 0.34
m_mean = np.array([ci95(roc_model[t])[0] for t in TASKS3])
m_half = np.array([ci95(roc_model[t])[1] for t in TASKS3])
c_val = np.array([roc_cheap[t] for t in TASKS3])
D.bar(pos3 - STEP2 / 2, m_mean, BW2, color=ORG, lw=0.5, edgecolor=INK, zorder=3,
      yerr=m_half, error_kw=dict(ecolor=INK, elinewidth=0.6, capsize=1.2,
                                 capthick=0.6, zorder=4))
D.bar(pos3 + STEP2 / 2, c_val, BW2, color=GRY, lw=0.5, edgecolor=INK, zorder=3)
for p, v in zip(pos3 - STEP2 / 2, m_mean):
    D.annotate(f"{v:.3f}", (p, v), textcoords="offset points", xytext=(-2.2, 3.4),
               ha="center", va="bottom", fontsize=S_NOTE_B - 0.6, fontweight="bold",
               color=INK, zorder=5)
for p, v in zip(pos3 + STEP2 / 2, c_val):
    D.annotate(f"{v:.3f}", (p, v), textcoords="offset points", xytext=(2.2, 3.0),
               ha="center", va="bottom", fontsize=S_NOTE_B - 0.6, fontweight="bold",
               color=INK, zorder=5)
D.axhline(0.5, color=LINE, lw=0.8, ls=(0, (3, 2)), zorder=2)
D.set_ylim(0, 1.30)
D.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
D.set_ylabel("Macro ROC-AUC", labelpad=2.0)
D.legend([mpatches.Patch(facecolor=ORG, edgecolor=INK, lw=0.5),
          mpatches.Patch(facecolor=GRY, edgecolor=INK, lw=0.5),
          mlines.Line2D([], [], color=LINE, lw=0.8, ls=(0, (3, 2)))],
         ["CoRaPLM", "position $+$ $\\pm$7 window (no PLM)", "chance"],
         loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, columnspacing=1.0,
         handlelength=1.2, handleheight=0.8, handletextpad=0.5, labelspacing=0.3,
         fontsize=S_NOTE_B - 0.8, borderpad=0.3)
panel_title(D, "(d)", "", dx_mm=-9.0, dy_mm=2.4)

for ax in (C, D):
    ax.set_xlim(-0.52, len(TASKS3) - 0.48)
    ax.set_xticks(pos3)
    ax.set_xticklabels([SHORT[t] for t in TASKS3], fontsize=S_TICK_B - 1.0,
                       fontweight="bold", color=INK, linespacing=0.95)
    ax.tick_params(axis="x", length=0, pad=1.5)

save(fig, "fig5_position_bias")
