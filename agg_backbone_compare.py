#!/usr/bin/env python3
"""Compare the three backbone controls in externaldata/ with CoRaPLM, task by task.

externaldata/ holds the backbone comparison runs carried out by the co-authors. The code
that produced them is in baselines/: `train_val_plm_compare.py` and `test_plm_compare.py`,
run on the same splits as ours.

A control model is nothing but **a backbone and a shared MLP head** (`PLMTaskModel`):
  - masked mean pooling for sequence tasks, a per-token head for residue tasks
  - **no** local adapter, selector, hybrid pooling or counterfactual path
So the gap this comparison shows is not the rationale module's own contribution but the
difference of **the whole architecture and training setup**. Section 5 says exactly that.

The training settings are not fully matched either (control / ours):
  epoch 50 / 100,  batch 8 (no accumulation) / 16x4,  backbone lr 2e-5 / 1e-5,
  head lr 2e-4 / 1e-4,  patience 10 / 10,  max 1022 residues, overlap 128 (same)

IEDB correction: the controls score after de-duplicating chunk overlap into protein
coordinates (`aggregate_chunk_predictions`, n=415450), while our pooled path keeps the
duplicates (n=439386). Our residue tasks therefore read `ext_pooled_*` (de-duplicated)
from `test_metrics.json`. PDB and liberis have no overlap, so their values are unchanged.

Usage:
    python3 agg_backbone_compare.py              # print the table, write backbone_compare.csv
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE / "externaldata"
OUT = HERE / "backbone_compare.csv"

# (metric key, higher is better)
TASKS: dict[str, tuple[str, bool]] = {
    "Betalactamase": ("spearman", True),
    "Stability": ("spearman", True),
    "fluorescence": ("spearman", True),
    "Solubility": ("pr_auc", True),
    "IEDB": ("roc_auc", True),
    "PDB": ("roc_auc", True),
    "liberis": ("roc_auc", True),
    "subcellular": ("accuracy", True),
    "BinarySubcellular": ("pr_auc", True),
    "PPIAffinity": ("r2", True),
    "YeastPPI": ("pr_auc", True),
    "HumanPPI": ("pr_auc", True),
    "tap": ("mean_mae", False),
    "chen": ("mae", False),
    "Crispr": ("mae", False),
    "secondary_structure": ("accuracy", True),
    "Fold": ("accuracy", True),
}
# our run directories
TASK_DIR = {
    "Betalactamase": "d_base", "Stability": "d_base", "fluorescence": "df_b16",
    "Solubility": "ds_sw2", "IEDB": "d_base", "PDB": "d_base",
    "liberis": "dl_b16sw2", "subcellular": "d_base", "BinarySubcellular": "d_base",
    "PPIAffinity": "d_base", "YeastPPI": "dy_b16", "HumanPPI": "d_base",
    "tap": "dt_b16sw1", "chen": "dc_lr3_sw6", "Crispr": "d_base",
    "secondary_structure": "d_base", "Fold": "d_base",
}
# SAbDab-Liberis is excluded from **the performance comparison only**. All four models sit
# at 0.9984-0.9999, and a +-7 window logistic regression that uses no language model
# reaches macro ROC-AUC 0.987, so the task does not separate models. It is still used for
# the faithfulness and position-bias analyses and for the loss ablation (Table 3), so TASKS
# itself is left alone; each script that builds a performance table filters with this set.
PERF_EXCLUDE = {"liberis"}

BACKBONES = {
    "DPLM-150M": "dplm_150m_test_summary.csv",
    "ESM-2 150M": "esm2_150m_test_summary.csv",
    "ESM-C 300M": "esmc_300m_test_summary.csv",
}
SEEDS = (42, 43, 44)
TCRIT = {1: 12.7062, 2: 4.3027, 3: 3.1824}
# keys that take the de-duplicated value on residue tasks (pooled metrics only)
DEDUP_KEY = {"roc_auc": "ext_pooled_roc_auc", "pr_auc": "ext_pooled_pr_auc"}


def ci(xs: list[float]) -> tuple[int, float, float, float]:
    """(n, mean, sample sd, t-based 95% half-width). sd and half-width are nan when n<2."""
    n = len(xs)
    mean = sum(xs) / n
    if n < 2:
        return n, mean, float("nan"), float("nan")
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
    return n, mean, sd, TCRIT.get(n - 1, 1.96) * sd / math.sqrt(n)


def load_ours() -> dict[str, dict[int, float]]:
    """{task: {seed: value}} -- residue tasks use the de-duplicated pooled value."""
    out: dict[str, dict[int, float]] = {}
    for task, (key, _) in TASKS.items():
        folder = TASK_DIR[task]
        for seed in SEEDS:
            path = HERE / folder / task / "cf_rationale" / f"seed_{seed}" / "test" / "test_metrics.json"
            if not path.exists():
                continue
            m = json.loads(path.read_text(encoding="utf-8"))
            value = m.get(key)
            dedup = m.get(DEDUP_KEY.get(key, ""))
            if isinstance(dedup, (int, float)) and m.get("ext_n_duplicates_merged"):
                value = dedup          # chunk-deduplicated (IEDB only)
            if isinstance(value, (int, float)):
                out.setdefault(task, {})[seed] = float(value)
    return out


def load_external() -> dict[tuple[str, str], dict[int, float]]:
    """{(backbone, task): {seed: value}} -- only rows whose status is ok."""
    out: dict[tuple[str, str], dict[int, float]] = {}
    for backbone, filename in BACKBONES.items():
        path = EXT / filename
        if not path.exists():
            raise SystemExit(f"missing file: {path}")
        for row in csv.DictReader(path.open(encoding="utf-8")):
            task = row["dataset"]
            if task not in TASKS or row.get("status") != "ok":
                continue
            raw = row.get(TASKS[task][0], "")
            if raw in ("", None):
                continue
            out.setdefault((backbone, task), {})[int(row["seed"])] = float(raw)
    return out


def main() -> None:
    ours, ext = load_ours(), load_external()
    rows = []
    print("=" * 100)
    print(f"{'Task':<20}{'Metric':<11}{'CoRaPLM':>9}", end="")
    for b in BACKBONES:
        print(f"{b:>12}", end="")
    print(f"  {'vs best control (paired difference, + = ours ahead)':<20}")
    print("=" * 100)
    tally: dict[str, int] = {}
    for task, (key, hib) in TASKS.items():
        mine = ours.get(task, {})
        if not mine:
            print(f"{task:<20}(no run of ours)")
            continue
        _, mine_mean, _, _ = ci([mine[s] for s in sorted(mine)])
        line = f"{task:<20}{key:<11}{mine_mean:>9.4f}"
        best, best_name = None, ""
        per_backbone = {}
        for backbone in BACKBONES:
            got = ext.get((backbone, task), {})
            if not got:
                line += f"{'-':>12}"
                continue
            n, mean, sd, _ = ci([got[s] for s in sorted(got)])
            per_backbone[backbone] = (n, mean, sd, got)
            line += f"{mean:>11.4f}{'*' if n < len(SEEDS) else ' '}"
            if best is None or (mean > best if hib else mean < best):
                best, best_name = mean, backbone
        # paired with the best control, seed by seed
        verdict, text = "-", "-"
        if best_name:
            got = per_backbone[best_name][3]
            diffs = [(mine[s] - got[s]) if hib else (got[s] - mine[s])
                     for s in SEEDS if s in mine and s in got]
            if diffs:
                n, mean, _, hw = ci(diffs)
                if n < 2:
                    text, verdict = f"{mean:+.4f} (n=1)", "n=1"
                else:
                    text = f"{mean:+.4f} [{mean - hw:+.4f}, {mean + hw:+.4f}]"
                    verdict = "O" if mean - hw > 0 else ("X" if mean + hw < 0 else "~")
                text += f"  vs {best_name}"
        tally[verdict] = tally.get(verdict, 0) + 1
        print(f"{line}  {text}")
        row = {"task": task, "metric": key, "higher_is_better": hib,
               "cfr_n": len(mine), "cfr_mean": round(mine_mean, 6),
               "cfr_seeds": "/".join(f"{mine[s]:.4f}" for s in sorted(mine))}
        for backbone in BACKBONES:
            got = per_backbone.get(backbone)
            tag = backbone.replace(" ", "_")
            if got:
                n, mean, sd, raw = got
                row[f"{tag}_n"] = n
                row[f"{tag}_mean"] = round(mean, 6)
                row[f"{tag}_sd"] = None if n < 2 else round(sd, 6)
                row[f"{tag}_seeds"] = "/".join(f"{raw[s]:.4f}" for s in sorted(raw))
            else:
                row.update({f"{tag}_n": 0, f"{tag}_mean": None,
                            f"{tag}_sd": None, f"{tag}_seeds": ""})
        row["best_external"] = best_name
        row["paired_diff_vs_best"] = text
        row["verdict"] = verdict
        rows.append(row)
    print("-" * 100)
    print("Verdict (paired difference against the best control): "
          + "   ".join(f"{k} {v}" for k, v in sorted(tally.items())))
    print("O = ahead, X = behind, ~ = indistinguishable (95% CI spans 0), n=1 = one seed, no CI")
    print("* = fewer than three seeds for that backbone (ESM-C 300M on HumanPPI and IEDB: seed 42 only)")
    if rows:
        with OUT.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n{OUT.name} written")


if __name__ == "__main__":
    main()
