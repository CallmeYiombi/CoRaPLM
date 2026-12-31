#!/usr/bin/env python3
"""Recompute every number printed in Section 4.1 and Section 5 (Discussion) from the b62 runs.

The loading and CI logic is reused unchanged from agg_backbone_compare.py; only our run
directories change to b62/. CRISPR-Leenay is guide DNA, so the BLOSUM term was off from the
start there and its reported d_base values are used as they are.

    python3 agg_paper_numbers_b62.py
"""
from __future__ import annotations

import statistics

import agg_backbone_compare as A

# only our side switches to b62; Crispr is not part of that set
A.TASK_DIR = {k: ("d_base" if k == "Crispr" else "b62") for k in A.TASK_DIR}
# Drop SAbDab-Liberis from the performance comparison (see the note on A.PERF_EXCLUDE).
# This script makes only the Section 4.1 and Discussion performance numbers, so filtering
# here affects nothing else. Table 2 still prints the row, so a pre-filter copy is kept.
ALL_TASKS = dict(A.TASKS)
A.TASKS = {k: v for k, v in A.TASKS.items() if k not in A.PERF_EXCLUDE}

# values reported in the literature for Table 2 (fixed). None = not reported / not comparable
LIT = {                       # task: (BiG-Net, DeepProtein)
    "Betalactamase":       (0.8010, 0.8740),
    "Stability":           (0.7710, 0.7670),
    "fluorescence":        (0.6890, 0.6800),
    "Solubility":          (0.8309, 0.7886),
    "subcellular":         (0.6569, 0.8085),
    "BinarySubcellular":   (0.9328, 0.9695),
    "Fold":                (None,   0.7000),
    "secondary_structure": (None,   0.9993),
    "PPIAffinity":         (0.2920, 0.2280),
    "YeastPPI":            (0.6015, 0.6974),
    "HumanPPI":            (0.7779, 0.9596),
    "IEDB":                (0.7810, 0.5979),
    "PDB":                 (0.7962, 0.7446),
    "liberis":             (0.9976, 0.9675),
    "tap":                 (2.9280, 0.7120),
    "chen":                (0.1760, 0.1860),
    "Crispr":              (0.1150, 0.0745),
}
# tasks not compared with the literature: output definition or evaluation unit differs
LIT_EXCLUDE = {"tap", "secondary_structure", "Fold"}
SHOW = {
    "Betalactamase": "beta-lactamase", "Stability": "Stability",
    "fluorescence": "Fluorescence", "Solubility": "Solubility",
    "subcellular": "Subcellular", "BinarySubcellular": "Subcellular (bin.)",
    "Fold": "Fold", "secondary_structure": "Secondary struct.",
    "PPIAffinity": "PPI affinity", "YeastPPI": "Yeast PPI",
    "HumanPPI": "Human PPI", "IEDB": "IEDB", "PDB": "PDB-Jespersen",
    "liberis": "SAbDab-Liberis", "tap": "TAP", "chen": "SAbDab-Chen",
    "Crispr": "CRISPR-Leenay",
}
ORDER_DISPLAY = list(SHOW)                 # print order for Table 2 (excluded task included)
ORDER = [t for t in SHOW if t not in A.PERF_EXCLUDE]   # order every statistic runs over
BACKBONES = list(A.BACKBONES)


def better(x: float, y: float, hib: bool) -> bool:
    return x > y if hib else x < y


def main() -> None:
    ours, ext = A.load_ours(), A.load_external()
    mean_ours, mean_ext = {}, {}
    for task in ORDER:
        if task in ours:
            mean_ours[task] = A.ci([ours[task][s] for s in sorted(ours[task])])[1]
        for b in BACKBONES:
            got = ext.get((b, task), {})
            if got:
                mean_ext[(b, task)] = A.ci([got[s] for s in sorted(got)])[1]

    # ── Table 2 ─────────────────────────────────────────────────────────────────
    print("=" * 112)
    print("[Table 2] from the b62 runs -- * marks the cell set in bold")
    print(f"{'Task':<20}{'metric':<10}{'CoRaPLM':>10}{'DPLM':>10}{'ESM-2':>10}"
          f"{'ESM-C':>10}{'BiG-Net':>10}{'DeepProt':>10}   bold")
    print("-" * 112)
    bold_ours = []
    for task in ORDER_DISPLAY:
        key, hib = ALL_TASKS[task]
        excluded = task in A.PERF_EXCLUDE
        cells = {"CoRaPLM": mean_ours.get(task)}
        for b in BACKBONES:
            cells[b] = mean_ext.get((b, task))
        cells["BiG-Net"], cells["DeepProtein"] = LIT[task]
        valid = {k: v for k, v in cells.items() if v is not None}
        best = max(valid.values()) if hib else min(valid.values())
        winners = [k for k, v in valid.items() if abs(v - best) < 5e-7]
        if "CoRaPLM" in winners and not excluded:
            bold_ours.append(task)
        line = f"{SHOW[task]:<20}{key:<10}"
        for k in ("CoRaPLM", *BACKBONES, "BiG-Net", "DeepProtein"):
            v = cells[k]
            line += ("     ---  " if v is None else
                     f"{v:>9.4f}{'*' if k in winners else ' '}")
        print(line + "   " + (",".join(winners) if not excluded
                              else "[excluded from the performance comparison -- saturated]"))
    print(f"\nTasks where our model is first overall, literature included: {len(bold_ours)} -- "
          + ", ".join(SHOW[t] for t in bold_ours))

    # ── first-by-mean tally ──────────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("[Section 4.1] first-by-mean tally")
    for label, group in (("three at the same scale (CoRaPLM/DPLM/ESM-2)", ["CoRaPLM", "DPLM-150M", "ESM-2 150M"]),
                         ("all four evaluated (ESM-C included)", ["CoRaPLM", *BACKBONES])):
        wins = {g: 0 for g in group}
        for task in ORDER:
            _, hib = A.TASKS[task]
            vals = {}
            for g in group:
                v = mean_ours.get(task) if g == "CoRaPLM" else mean_ext.get((g, task))
                if v is not None:
                    vals[g] = v
            if not vals:
                continue
            best = max(vals.values()) if hib else min(vals.values())
            for g, v in vals.items():
                if abs(v - best) < 5e-7:
                    wins[g] += 1
        print(f"  {label}: " + ", ".join(f"{g} {wins[g]}" for g in group))

    # ── paired 95% CI ────────────────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("[Section 4.1] paired 95% CI (ahead / indistinguishable / behind)")
    for b in BACKBONES:
        tal = {"O": [], "~": [], "X": []}
        for task in ORDER:
            _, hib = A.TASKS[task]
            mine, got = ours.get(task, {}), ext.get((b, task), {})
            seeds = [s for s in A.SEEDS if s in mine and s in got]
            if len(seeds) < 2:
                continue
            diffs = [(mine[s] - got[s]) if hib else (got[s] - mine[s]) for s in seeds]
            _, m, _, hw = A.ci(diffs)
            tal["O" if m - hw > 0 else "X" if m + hw < 0 else "~"].append(task)
        n = sum(len(v) for v in tal.values())
        print(f"  vs {b:<12} {len(tal['O'])}/{len(tal['~'])}/{len(tal['X'])}  ({n} tasks)")
        for k, name in (("O", "ahead"), ("X", "behind")):
            if tal[k]:
                print(f"      {name}: " + ", ".join(SHOW[t] for t in tal[k]))

    # against the best control per task
    tal = {"O": [], "~": [], "X": []}
    skipped = []
    for task in ORDER:
        _, hib = A.TASKS[task]
        mine = ours.get(task, {})
        cand = {b: mean_ext[(b, task)] for b in BACKBONES if (b, task) in mean_ext}
        if not mine or not cand:
            continue
        bn = (max if hib else min)(cand, key=cand.get)
        got = ext[(bn, task)]
        seeds = [s for s in A.SEEDS if s in mine and s in got]
        if len(seeds) < 2:
            skipped.append(task)
            continue
        diffs = [(mine[s] - got[s]) if hib else (got[s] - mine[s]) for s in seeds]
        _, m, _, hw = A.ci(diffs)
        tal["O" if m - hw > 0 else "X" if m + hw < 0 else "~"].append(task)
    n = sum(len(v) for v in tal.values())
    print(f"  vs best control per task  {len(tal['O'])}/{len(tal['~'])}/{len(tal['X'])}  ({n} tasks)")
    for k, name in (("O", "ahead"), ("X", "behind")):
        if tal[k]:
            print(f"      {name}: " + ", ".join(SHOW[t] for t in tal[k]))
    if skipped:
        print(f"      excluded (one seed): " + ", ".join(SHOW[t] for t in skipped))

    # tasks whose mean improved but whose CI spans 0
    gained = []
    for task in tal["~"]:
        _, hib = A.TASKS[task]
        cand = {b: mean_ext[(b, task)] for b in BACKBONES if (b, task) in mean_ext}
        bn = (max if hib else min)(cand, key=cand.get)
        if better(mean_ours[task], cand[bn], hib):
            gained.append(task)
    print("      ahead by mean but CI includes 0: " + ", ".join(SHOW[t] for t in gained))

    # ── Section 5, Discussion ────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("[Section 5] tasks ahead by mean, and the median relative improvement")
    for b in BACKBONES:
        wins, rels = [], []
        for task in ORDER:
            _, hib = A.TASKS[task]
            mine, got = ours.get(task, {}), ext.get((b, task), {})
            if not mine or not got:
                continue
            if b == "ESM-C 300M" and len(got) < 3:
                continue              # skip one-seed tasks (HumanPPI, IEDB)
            mo, me = mean_ours[task], mean_ext[(b, task)]
            if better(mo, me, hib):
                wins.append(task)
            rels.append(((mo - me) / me if hib else (me - mo) / me) * 100)
        print(f"  vs {b:<12} ahead by mean {len(wins)}/{len(rels)}  "
              f"median relative improvement {statistics.median(rels):+.1f}%")
        print(f"      ahead: " + ", ".join(SHOW[t] for t in wins))

    # Count the tasks rather than hardcoding. A hardcoded 14 survived the removal of
    # SAbDab-Liberis from the performance comparison and put a wrong count in the text once.
    n_lit = sum(1 for t in ORDER if t not in LIT_EXCLUDE and LIT[t][0] is not None)
    print(f"\n[Section 5] against the literature ({n_lit} tasks with the same output definition)")
    for i, name in ((0, "BiG-Net"), (1, "DeepProtein")):
        for who, src in (("CoRaPLM", mean_ours),
                         ("DPLM-150M", {t: mean_ext.get(("DPLM-150M", t)) for t in ORDER})):
            wins, rels, loses = [], [], []
            for task in ORDER:
                if task in LIT_EXCLUDE or LIT[task][i] is None:
                    continue
                _, hib = A.TASKS[task]
                mo, lit = src.get(task), LIT[task][i]
                if mo is None:
                    continue
                (wins if better(mo, lit, hib) else loses).append(task)
                rels.append(((mo - lit) / lit if hib else (lit - mo) / lit) * 100)
            print(f"  {who:<11} vs {name:<12} ahead by mean {len(wins)}/{len(rels)}  "
                  f"median {statistics.median(rels):+.1f}%")
            if who == "CoRaPLM":
                print(f"      {name} ahead: " + ", ".join(SHOW[t] for t in loses))

    print("\n[Section 5] individual numbers")
    for task in ("Fold", "secondary_structure", "subcellular", "Crispr", "IEDB"):
        _, hib = A.TASKS[task]
        mo = mean_ours.get(task)
        parts = [f"CoRaPLM {mo:.4f}"] if mo is not None else []
        for b in BACKBONES:
            v = mean_ext.get((b, task))
            if v is not None:
                d = (mo - v) if hib else (v - mo)
                parts.append(f"{b} {v:.4f} (Δ{d:+.4f})")
        print(f"  {SHOW[task]:<20}" + "   ".join(parts))


if __name__ == "__main__":
    main()
