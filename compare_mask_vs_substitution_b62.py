#!/usr/bin/env python3
"""Perturbation methods compared, on the BLOSUM62 runs

Tests the Section 3.1 claim that deleting or masking a selected residue leaves the
distribution. Same checkpoint and positions, only the perturbation differs, at ratio 0.10.

  substitution : <run>/{ds}/cf_rationale/seed_*/test/mask_performance_curve.json (ratio 0.10)
  mask token   : b62_mask/{ds}_s{seed}/{ds}/seed_*/condition_metrics.csv (evaluate_masking.py)

Usage: python compare_mask_vs_substitution_b62.py
"""
import json, math, os
import numpy as np
import pandas as pd

# The seed count differs by task (SEEDS_BY_TASK below). ci() takes the degrees of freedom
# from the sample, so a three-seed critical value is never used silently.
TCRIT = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764}
SEEDS_BY_TASK = {"liberis": (42, 43, 44, 45, 46),
                 "PDB": (42, 43, 44, 45, 46),
                 "IEDB": (42, 43, 44)}
RUNS = {"liberis": "b62", "PDB": "b62", "IEDB": "b62"}


def ci(v):
    a = np.asarray([x for x in v if x is not None], float)
    if a.size < 2:
        return (a[0] if a.size else np.nan), np.nan
    return a.mean(), TCRIT[a.size - 1] * a.std(ddof=1) / math.sqrt(a.size)


def subst(ds, sd):
    """Ours: the macro PR drop at ratio 0.10."""
    p = f"{RUNS[ds]}/{ds}/cf_rationale/seed_{sd}/test/mask_performance_curve.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    row = d["curve"]["0.10"]
    return {m: row[m]["macro_pr_drop_from_base"] for m in ("top", "random", "bottom")}


def masked(ds, sd):
    """Mask token: the macro AP drop at the same 10%."""
    p = f"b62_mask/{ds}_s{sd}/{ds}/seed_{sd}/condition_metrics.csv"
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    g = d.groupby("condition")["drop_macro_average_precision"].mean()
    return {"top": g.get("Targeted"), "random": g.get("Random"), "bottom": g.get("Bottom")}


print(f"\n{'':10}{'perturbation':<12}{'top drop':>12}{'random':>11}{'bottom':>11}{'top-random':>14}")
print("-" * 72)
summary = {}
for ds in RUNS:
    for label, fn in (("substitution", subst), ("mask token", masked)):
        rows = [fn(ds, sd) for sd in SEEDS_BY_TASK[ds]]
        rows = [r for r in rows if r]
        if not rows:
            print(f"{ds:<10}{label:<12}{'(none)':>12}")
            continue
        t, tc = ci([r["top"] for r in rows])
        r_, rc = ci([r["random"] for r in rows])
        b, bc = ci([r["bottom"] for r in rows])
        sep = [r["top"] - r["random"] for r in rows]
        s, sc = ci(sep)
        summary[(ds, label)] = (s, sc)
        print(f"{ds:<10}{label:<12}{t:>12.4f}{r_:>11.4f}{b:>11.4f}{s:>9.4f}±{sc:<.4f}")
    key_s, key_m = (ds, "substitution"), (ds, "mask token")
    if key_s in summary and key_m in summary:
        a, b = summary[key_s][0], summary[key_m][0]
        ratio = a / b if b not in (0, None) and abs(b) > 1e-12 else float("inf")
        verdict = ("substitution separates better" if ratio > 1.15 else
                   "mask separates better" if ratio < 0.87 else "effectively equal")
        print(f"{'':10}{'-> gap ratio substitution/mask = ' + f'{ratio:.2f}':<40}{verdict}")
    print()

print("Reading: a gap ratio well above 1 supports the Section 3.1 substitution design on the")
print("         performance axis too. Near 1, its advantage is in-distribution plausibility only.")
