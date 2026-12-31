#!/usr/bin/env python3
"""Apply the Holm-Bonferroni correction to the comparisons in Section 4.1, Section 5 and Table 3.

The uncorrected verdicts use **the same statistics** as agg_paper_numbers_b62.py and
make_tab_ablation_b62.py. Whether their 95% CI spans 0 is exactly the same verdict as a
two-sided p < 0.05 on the same t statistic, so this script asserts that equivalence first
and then applies Holm to the p values.

Families corrected within:
  - the tasks against one control  (DPLM-150M / ESM-2 150M / ESM-C 300M)
  - the tasks against the best control per task
  - the 16 loss-ablation comparisons of Table 3
Correction runs inside each family only. Merging them into one would enter the same
measurement several times and make the correction far too conservative.

The 17-task comparisons have three seeds (df 2), Table 3 has five (df 4).
Power is low either way, so the corrected verdicts do not replace the uncorrected CIs in
the text; both are reported.

    python3 agg_holm_b62.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import agg_backbone_compare as A

A.TASK_DIR = {k: ("d_base" if k == "Crispr" else "b62") for k in A.TASK_DIR}
# Families 1-4 (performance) drop SAbDab-Liberis. Family 5 (Table 3) uses its own local
# TASKS and is unaffected; the task stays in the ablation analysis.
A.TASKS = {k: v for k, v in A.TASKS.items() if k not in A.PERF_EXCLUDE}

ALPHA = 0.05
SEEDS = A.SEEDS
SHOW = {"Betalactamase": "beta-lactamase", "fluorescence": "Fluorescence",
        "Solubility": "Solubility", "subcellular": "Subcellular",
        "BinarySubcellular": "Subcellular (bin.)", "secondary_structure": "Secondary struct.",
        "PPIAffinity": "PPI affinity", "YeastPPI": "Yeast PPI", "HumanPPI": "Human PPI",
        "PDB": "PDB-Jespersen", "liberis": "SAbDab-Liberis", "tap": "TAP",
        "chen": "SAbDab-Chen", "Crispr": "CRISPR-Leenay", "Stability": "Stability",
        "IEDB": "IEDB", "Fold": "Fold"}


# ──────────────────────────────────────────────────────── statistics ----
def betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function (Numerical Recipes)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < tiny:
            d = tiny
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < tiny:
            d = tiny
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lead = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                    + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return lead * betacf(a, b, x) / a
    return 1.0 - lead * betacf(b, a, 1.0 - x) / b


def p_two_sided(t: float, df: int) -> float:
    """Two-sided p value of a t statistic with df degrees of freedom."""
    if df <= 0 or not math.isfinite(t):
        return float("nan")
    return betainc(df / 2.0, 0.5, df / (df + t * t))


# df 2 has the closed form p = 1 - |t|/sqrt(2+t^2); the implementation is checked against it.
for _t in (0.0, 0.3, 1.0, 4.3027, 12.0, 500.0):
    _closed = 1.0 - abs(_t) / math.sqrt(2.0 + _t * _t)
    assert abs(p_two_sided(_t, 2) - _closed) < 1e-12, (_t, p_two_sided(_t, 2), _closed)
# the two-sided 5% critical value at df 2 is 4.3027, as used in the text
assert abs(p_two_sided(4.3027, 2) - 0.05) < 1e-5
# Table 3 has five seeds, so df 4 and a critical value of 2.7764
assert abs(p_two_sided(2.7764, 4) - 0.05) < 1e-5


def paired_p(diffs: list[float]) -> tuple[int, float, float, float]:
    """(n, mean difference, 95% CI half-width, p). A + sign means our model is ahead."""
    n = len(diffs)
    mean = sum(diffs) / n
    if n < 2:
        return n, mean, float("nan"), float("nan")
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    hw = A.TCRIT.get(n - 1, 1.96) * se
    p = 1.0 if se == 0 and mean == 0 else p_two_sided(mean / se, n - 1) if se > 0 else 0.0
    return n, mean, hw, p


def holm(items: list[tuple[str, float, float]]) -> list[tuple[str, float, float, bool]]:
    """[(name, mean difference, p)] -> Holm over ascending p, with the rejection flag added."""
    order = sorted(items, key=lambda r: r[2])
    m = len(order)
    out, still = [], True
    for i, (name, mean, p) in enumerate(order):
        still = still and p <= ALPHA / (m - i)
        out.append((name, mean, p, still))
    return out


def report(title: str, items: list[tuple[str, float, float]]) -> None:
    res = holm(items)
    raw_b = sum(1 for _, mn, p, _ in res if p <= ALPHA and mn > 0)
    raw_w = sum(1 for _, mn, p, _ in res if p <= ALPHA and mn < 0)
    hb = [n for n, mn, _, r in res if r and mn > 0]
    hw_ = [n for n, mn, _, r in res if r and mn < 0]
    m = len(res)
    print(f"\n{title}   {m} comparisons")
    print(f"  uncorrected  {raw_b}/{m - raw_b - raw_w}/{raw_w}")
    print(f"  after Holm   {len(hb)}/{m - len(hb) - len(hw_)}/{len(hw_)}")
    if hb:
        print(f"      ahead: {', '.join(hb)}")
    if hw_:
        print(f"      behind: {', '.join(hw_)}")
    print("      by ascending p: " + ", ".join(
        f"{n} {p:.4f}{'*' if r else ''}" for n, _, p, r in res[:6]))


def main() -> None:
    ours, ext = A.load_ours(), A.load_external()
    print("=" * 78)
    print("Holm-Bonferroni correction (alpha = 0.05), from the b62 runs")
    print("format: significantly ahead / indistinguishable / significantly behind")
    print("=" * 78)

    # ---- families 1-3: against one control ------------------------------
    for backbone in A.BACKBONES:
        items = []
        for task, (_, hib) in A.TASKS.items():
            mine, got = ours.get(task, {}), ext.get((backbone, task), {})
            diffs = [(mine[s] - got[s]) if hib else (got[s] - mine[s])
                     for s in SEEDS if s in mine and s in got]
            if len(diffs) < 2:
                continue
            n, mean, hw, p = paired_p(diffs)
            # the CI verdict and the p verdict must agree (same t statistic)
            assert (p <= ALPHA) == (mean - hw > 0 or mean + hw < 0), (task, backbone, p, mean, hw)
            items.append((SHOW[task], mean, p))
        report(f"vs {backbone}", items)

    # ---- family 4: against the best control per task --------------------
    items = []
    for task, (_, hib) in A.TASKS.items():
        mine = ours.get(task, {})
        best, best_name = None, ""
        for backbone in A.BACKBONES:
            got = ext.get((backbone, task), {})
            if not got:
                continue
            mean = sum(got.values()) / len(got)
            if best is None or (mean > best if hib else mean < best):
                best, best_name = mean, backbone
        if not best_name:
            continue
        got = ext[(best_name, task)]
        diffs = [(mine[s] - got[s]) if hib else (got[s] - mine[s])
                 for s in SEEDS if s in mine and s in got]
        if len(diffs) < 2:
            continue
        n, mean, hw, p = paired_p(diffs)
        assert (p <= ALPHA) == (mean - hw > 0 or mean + hw < 0), (task, p, mean, hw)
        items.append((SHOW[task], mean, p))
    report("vs best control per task", items)

    # ---- family 5: the 16 loss ablations of Table 3 ---------------------
    # Only this family has five seeds. The 17-task families above take their control values
    # from a fixed CSV with no seed 45/46 to pair against, so they stay at three.
    # The "no BLOSUM" column also comes from b62_noblosum/ rather than the reported run;
    # the two columns share the same substitution distribution but ran different code.
    SEEDS5 = (42, 43, 44, 45, 46)
    DF5 = len(SEEDS5) - 1
    T5 = {2: 4.3027, 4: 2.7764}[DF5]
    ARMS = (("full", "b62"), ("no BLOSUM", "b62_noblosum"), ("no stab.", "b62_nostab"))
    METRICS = (("macro_pr", "macro PR-AUC"), ("aopc_top", "MPD top-k"),
               ("tmr", "top-random"), ("lift", "label lift"))
    TASKS = ("PDB", "liberis")
    HERE = os.path.dirname(os.path.abspath(__file__))

    def load(task, arm, seed, name):
        p = os.path.join(HERE, arm, task, "cf_rationale", f"seed_{seed}", "test", name)
        if not os.path.exists(p):
            raise SystemExit(f"missing file: {p}")
        return json.load(open(p))

    def values(task, arm):
        tm = [load(task, arm, s, "test_metrics.json") for s in SEEDS5]
        fa = [load(task, arm, s, "faithfulness.json") for s in SEEDS5]
        mc = [load(task, arm, s, "mask_performance_curve.json") for s in SEEDS5]
        ep = [load(task, arm, s, "rationale_epitope_overlap.json") for s in SEEDS5]
        return {"macro_pr": np.asarray([t["macro_pr_auc"] for t in tm], float),
                "tmr": np.asarray([f["top_minus_random_mean"] for f in fa], float),
                "aopc_top": np.asarray([m["aopc"]["top"]["macro_pr"] for m in mc], float),
                "lift": np.asarray([e["lift_over_random"] for e in ep], float)}

    # check from run_config that each run was actually trained as that arm.
    # blosum_source only records the --blosum-source argument, so it still prints
    # "blosum62" under --blosum-weight 0. The weight is what separates the arms.
    for name, arm in ARMS:
        for task in TASKS:
            for s in SEEDS5:
                cfg = json.load(open(os.path.join(
                    HERE, arm, task, "cf_rationale", f"seed_{s}", "run_config.json")))
                w = float(cfg.get("blosum_weight", -1))
                want = 0.0 if arm == "b62_noblosum" else 0.5
                assert w == want, (arm, task, s, "blosum_weight", w, want)
                if arm == "b62_nostab":
                    assert float(cfg.get("stability_weight", -1)) == 0.0, (arm, task, s)

    data = {t: {name: values(t, arm) for name, arm in ARMS} for t in TASKS}
    items = []
    for task in TASKS:
        for key, label in METRICS:
            base = data[task]["full"][key]
            for name, _ in ARMS[1:]:
                a = data[task][name][key]
                d = a.mean() - base.mean()
                se = math.sqrt(a.var(ddof=1) / a.size + base.var(ddof=1) / base.size)
                sig_ci = (d - T5 * se > 0) or (d + T5 * se < 0)
                p = p_two_sided(d / se, DF5) if se > 0 else (1.0 if d == 0 else 0.0)
                assert (p <= ALPHA) == sig_ci, (task, label, name, p, d, se)
                items.append((f"{SHOW[task]} {label} / {name}", d, p))
    report(f"Table 3 loss ablations ({len(SEEDS5)} seeds, df {DF5})", items)

    print("\n" + "=" * 78)
    print("Note: the 17-task comparisons have three seeds (df 2), Table 3 has five (df 4).")
    print("      Power is low either way, so 'no difference' is not evidence of equivalence.")


if __name__ == "__main__":
    main()
