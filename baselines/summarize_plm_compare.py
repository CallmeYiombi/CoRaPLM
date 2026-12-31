#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect PLM comparison train/validation/test metrics into readable tables.

Expected layout (as produced by train_val_plm_compare.py/test_plm_compare.py):
outputs_plm_compare/<model>/<dataset>/seed_<seed>/{test_metrics.json,...}
outputs_plm_compare/<model>_training_summary.csv
outputs_plm_compare/test_summaries/<model>_test_summary.csv

Examples:
  python summarize_plm_compare.py --output-dir outputs_plm_compare
  python summarize_plm_compare.py --output-dir outputs_plm_compare --seed 42
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ["esm2_150m", "esmc_300m", "dplm_150m", "protmamba"]
PRIMARY = {
    "fluorescence": "spearman", "Stability": "spearman", "Betalactamase": "spearman",
    "Solubility": "pr_auc", "IEDB": "roc_auc", "PDB": "roc_auc", "liberis": "roc_auc",
    "subcellular": "accuracy", "BinarySubcellular": "pr_auc", "PPIAffinity": "r2",
    "YeastPPI": "pr_auc", "HumanPPI": "pr_auc", "tap": "mean_mae", "chen": "mae",
    "Crispr": "mae", "secondary_structure": "accuracy", "Fold": "accuracy",
}
LOWER_IS_BETTER = {"mae", "mean_mae", "rmse", "mean_rmse", "mse"}

def read_json(path):
    try:
        with path.open() as f: obj = json.load(f)
        return obj.get("metrics", obj) if isinstance(obj, dict) else {}
    except Exception as exc:
        print(f"[WARN] Cannot read {path}: {exc}"); return {}

def discover_test_rows(root: Path):
    rows=[]
    for model in MODELS:
        summary = root / "test_summaries" / f"{model}_test_summary.csv"
        if summary.exists():
            try:
                df=pd.read_csv(summary)
                for row in df.to_dict("records"):
                    row.setdefault("model", model); row["result_source"]="test_summary_csv"; rows.append(row)
            except Exception as exc: print(f"[WARN] Cannot read {summary}: {exc}")
        # JSONs are the fallback and preserve full test metric fields.
        for p in (root/model).glob("*/seed_*/test_metrics.json"):
            d=read_json(p)
            if not d: continue
            metrics=d.get("metrics", d)
            rows.append({"model":d.get("model",model),"dataset":d.get("dataset",p.parent.parent.name),
                         "seed":d.get("seed",p.parent.name.replace("seed_","")),
                         "test_checkpoint_epoch":d.get("checkpoint_epoch",d.get("epoch")),
                         "threshold_from_validation":d.get("threshold_from_validation",d.get("threshold")),
                         **metrics,"result_source":"test_metrics.json"})
    # Prefer consolidated test summary rows when duplicates exist.
    unique={}
    for r in rows:
        key=(str(r.get("model")),str(r.get("dataset")),str(r.get("seed",42)))
        if key not in unique or r.get("result_source")=="test_metrics.json": unique[key]=r
    return list(unique.values())

def discover_train_rows(root: Path):
    rows=[]
    for model in MODELS:
        p=root/f"{model}_training_summary.csv"
        if not p.exists(): continue
        try:
            for r in pd.read_csv(p).to_dict("records"):
                r.setdefault("model",model); rows.append(r)
        except Exception as exc: print(f"[WARN] Cannot read {p}: {exc}")
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir",type=Path,default=Path("outputs_plm_compare"))
    ap.add_argument("--seed",type=int,default=None)
    ap.add_argument("--models",nargs="+",default=MODELS)
    ap.add_argument("--save-dir",type=Path,default=None)
    args=ap.parse_args(); root=args.output_dir
    chosen=set(args.models)
    test=[r for r in discover_test_rows(root) if str(r.get("model")) in chosen]
    train=[r for r in discover_train_rows(root) if str(r.get("model")) in chosen]
    if args.seed is not None:
        test=[r for r in test if str(r.get("seed",42))==str(args.seed)]
        train=[r for r in train if str(r.get("seed",42))==str(args.seed)]
    if not test and not train:
        print(f"No summaries found under {root}. Check output path and CSV/JSON filenames."); return
    tdf=pd.DataFrame(test); trdf=pd.DataFrame(train)
    if not tdf.empty:
        tdf["primary_metric"] = tdf["dataset"].map(PRIMARY).fillna("")
        tdf["primary_value"] = [r.get(r.get("primary_metric"),np.nan) if r.get("primary_metric") else np.nan for r in tdf.to_dict("records")]
        print("\n"+"="*100+"\nTEST RESULTS (one row per model × dataset × seed)\n"+"="*100)
        preferred=["model","dataset","seed","primary_metric","primary_value","accuracy","balanced_accuracy","f1","macro_f1","roc_auc","pr_auc","spearman","mae","mean_mae","r2","mean_r2","threshold","error"]
        cols=[c for c in preferred if c in tdf.columns]+[c for c in tdf.columns if c not in preferred and c not in {"result_source"}]
        print(tdf[cols].to_string(index=False,max_rows=1000))
        # Pivot makes model comparison per task immediately visible.
        pivot=tdf.pivot_table(index=["dataset","primary_metric"],columns="model",values="primary_value",aggfunc="first").reset_index()
        print("\n"+"="*100+"\nPRIMARY-METRIC MODEL COMPARISON\n"+"="*100)
        print(pivot.to_string(index=False,max_rows=1000))
    if not trdf.empty:
        print("\n"+"="*100+"\nTRAINING / VALIDATION SUMMARY FILES\n"+"="*100)
        print(trdf.to_string(index=False,max_rows=1000))
    out=args.save_dir or (root/"combined_summary")
    out.mkdir(parents=True,exist_ok=True)
    if not tdf.empty:
        tdf.to_csv(out/"all_test_metrics.csv",index=False)
        pivot.to_csv(out/"primary_metric_comparison.csv",index=False)
    if not trdf.empty: trdf.to_csv(out/"all_training_summaries.csv",index=False)
    print(f"\nSaved summary files to: {out.resolve()}")

if __name__=="__main__": main()
