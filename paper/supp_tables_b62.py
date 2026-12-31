#!/usr/bin/env python3
"""보충 자료 표 S3~S6 과 5절 머리글 두 단락의 수치를 b62 실행으로 만든다 (2026-12-21).

본문 쪽 생성기(agg_paper_numbers_b62.py, make_tab_ablation_b62.py)와 같은 데이터·같은
통계를 쓴다. 출력은 supplementary.tex 에 그대로 붙일 수 있는 LaTeX 행이다.

    python3 supp_tables_b62.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                       # bignet_v1_0928
sys.path.insert(0, str(ROOT))

# 2026-12-30: PDB-Jespersen 과 SAbDab-Liberis 만 시드 5개다. 나머지 과제는 3개이고,
# 표 S6 은 대조군 CSV 와 짝지으므로 시드 45/46 짝이 없어 3개로 남는다.
TCRIT = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764}
SEEDS = (42, 43, 44)                     # 대조군과 짝짓는 비교(표 S6)에서 쓴다
SEEDS_BY_TASK = {"liberis": (42, 43, 44, 45, 46), "PDB": (42, 43, 44, 45, 46)}


def seeds_for(task):
    return SEEDS_BY_TASK.get(task, SEEDS)
RATIOS = ("0.05", "0.10", "0.20", "0.30")
RES = (("PDB", "PDB-Jespersen"), ("liberis", "SAbDab-Liberis"), ("IEDB", "IEDB"))


def ci(v):
    """자유도는 표본 크기에서 가져온다 (과제마다 시드 수가 다르다)."""
    a = np.asarray(v, float)
    return a.mean(), TCRIT[a.size - 1] * a.std(ddof=1) / math.sqrt(a.size)


def curve(task, seed):
    p = ROOT / "b62" / task / "cf_rationale" / f"seed_{seed}" / "test" / "mask_performance_curve.json"
    return json.loads(p.read_text())


# ── 표 S3: 마스킹 곡선 ───────────────────────────────────────────────────────
print(r"% ---------- Table S3 (tab:curve) ----------")
for task, show in RES:
    runs = [curve(task, s) for s in seeds_for(task)]
    rng = np.array([r["base"]["macro_pr_auc"] - r["base"]["macro_pr_floor"] for r in runs])
    base = np.mean([r["base"]["macro_pr_auc"] for r in runs])
    floor = np.mean([r["base"]["macro_pr_floor"] for r in runs])
    print(rf"    \multicolumn{{6}}{{l}}{{\textit{{{show}}} \quad baseline macro PR "
          rf"{base:.4f}, floor {floor:.4f}, range {base - floor:.4f}}} \\")
    for r in RATIOS:
        n = {m: np.array([run["curve"][r][m]["macro_pr_drop_from_base"] for run in runs]) / rng * 100
             for m in ("top", "random", "bottom")}
        g, h = ci(n["top"] - n["random"])
        pct = f"{float(r) * 100:.0f}\\%"
        print(rf"    \quad {pct:<6} & {n['top'].mean():4.1f} & {n['random'].mean():4.1f} & "
              rf"{n['bottom'].mean():4.1f} & ${g:+.1f}$ & $[{g - h:+.1f},\ {g + h:+.1f}]$ \\")
    if task != "IEDB":
        print(r"    \addlinespace")

# ── 표 S4: 선택 기준 대조군 ──────────────────────────────────────────────────
print()
print(r"% ---------- Table S4 (tab:source) ----------")
for task, show in (("liberis", "SAbDab-Liberis"), ("PDB", "PDB-Jespersen"), ("IEDB", "IEDB")):
    for i, (crit, root) in enumerate((("Selector", "b62_mask"),
                                      ("Predictor prob.", "b62_mask_prob"))):
        rows = []
        for sd in seeds_for(task):
            f = ROOT / root / f"{task}_s{sd}" / task / f"seed_{sd}" / "condition_metrics.csv"
            g = pd.read_csv(f).groupby("condition")["drop_macro_average_precision"].mean()
            rows.append((g["Targeted"], g["Random"], g["Bottom"]))
        a = np.asarray(rows, float)
        gap, h = ci(a[:, 0] - a[:, 1])
        head = show if i == 0 else ""
        crit_tex = "Selector      " if crit == "Selector" else "Predictor prob."
        print(rf"    {head:<14} & {crit_tex} & {a[:, 0].mean():.4f} & {a[:, 1].mean():.4f} & "
              rf"${a[:, 2].mean():.4f}$ & ${gap:.4f} \pm {h:.4f}$ \\")
    if task != "IEDB":
        print(r"    \addlinespace")

# ── 표 S5: 라벨 겹침 lift ────────────────────────────────────────────────────
print()
print(r"% ---------- Table S5 (tab:lift) ----------")
os.environ.pop("CFR_FIG_RUNS", None)          # figcommon 기본값 = b62
sys.path.insert(0, str(HERE / "figure"))
from figcommon import k_of, proteins, records, topk  # noqa: E402

lift = {}
for task, _ in RES:
    per = {"sel": [], "prob": []}
    for seed in seeds_for(task):
        rec = records(task, seed)
        y, prob, score = rec["y"], rec["prob"], rec["score"]
        rng = np.random.default_rng(seed)
        acc, ref = {"sel": [], "prob": []}, []
        for m in proteins(rec):
            yy, k = y[m], k_of(m.size)
            acc["sel"].append(yy[topk(score[m], k)].sum() / k)
            acc["prob"].append(yy[topk(prob[m], k)].sum() / k)
            ref.append(np.mean([yy[rng.choice(yy.size, k, replace=False)].sum()
                                for _ in range(100)]) / k)
        b = np.mean(ref)
        for kk in per:
            per[kk].append(np.mean(acc[kk]) / b)
    lift[task] = per

ORD = ("liberis", "PDB", "IEDB")
def cell(vals):
    a = np.asarray(vals, float)
    return rf"${a.mean():.2f} \pm {a.std(ddof=1):.2f}$"

print(r"    Selector                        & "
      + " & ".join(cell(lift[t]["sel"]) for t in ORD) + r" \\")
print(r"    Predictor prob.\ top-$k$       & "
      + " & ".join(cell(lift[t]["prob"]) for t in ORD) + r" \\")
# 모델을 쓰지 않는 두 행은 agg_pos_control_b62.py 가 센다. 여기 값은 손으로 옮긴
# 것이므로 그 스크립트를 다시 돌리면 반드시 같이 고쳐야 한다.
# 2026-12-30 실행값 (liberis/PDB 는 시드 5개, IEDB 는 3개).
# 세 시드 값: train liberis (6.448, 0.043), PDB (1.399, 0.004);
#             loo   liberis (3.595, 1.063), PDB (1.269, 0.006).
POS = {"train": {"liberis": (6.455, 0.035), "PDB": (1.398, 0.009), "IEDB": (1.026, 0.005)},
       "loo":   {"liberis": (3.485, 0.915), "PDB": (1.248, 0.121), "IEDB": (0.964, 0.011)}}
print(r"    Train-set position freq.\ (no model) & "
      + " & ".join(rf"${POS['train'][t][0]:.2f} \pm {POS['train'][t][1]:.2f}$" for t in ORD) + r" \\")
print(r"    Selector position freq.\ (LOO) & "
      + " & ".join(rf"${POS['loo'][t][0]:.2f} \pm {POS['loo'][t][1]:.2f}$" for t in ORD) + r" \\")

# ── 표 S6: 과제별 최고 대조군 대비 짝지은 차이 ───────────────────────────────
print()
print(r"% ---------- Table S6 (tab:paired) ----------")
import agg_backbone_compare as A  # noqa: E402
A.TASK_DIR = {k: ("d_base" if k == "Crispr" else "b62") for k in A.TASK_DIR}
ours, ext = A.load_ours(), A.load_external()
SHOW = {"Betalactamase": "beta-lactamase", "Stability": "Stability",
        "fluorescence": "Fluorescence", "Solubility": "Solubility",
        "subcellular": "Subcellular", "BinarySubcellular": "Subcellular (bin.)",
        "Fold": "Fold", "secondary_structure": "Secondary struct.",
        "PPIAffinity": "PPI affinity", "YeastPPI": "Yeast PPI", "HumanPPI": "Human PPI",
        "IEDB": "IEDB", "PDB": "PDB-Jespersen", "liberis": "SAbDab-Liberis",
        "tap": "TAP", "chen": "SAbDab-Chen", "Crispr": "CRISPR-Leenay"}
groups = {"win": [], "loss": [], "up": [], "down": [], "single": []}
# 표 S6 은 성능 비교이므로 SAbDab-Liberis 를 뺀다. 아래 보조 충실도 단락은 성능
# 비교가 아니라 17개 과제의 충실성 지표이므로 그대로 둔다.
for task in SHOW:
    if task in A.PERF_EXCLUDE:
        continue
    key, hib = A.TASKS[task]
    mine = ours.get(task, {})
    cand = {b: A.ci([v[s] for s in sorted(v)])[1]
            for b in A.BACKBONES if (v := ext.get((b, task), {}))}
    if not mine or not cand:
        continue
    bn = (max if hib else min)(cand, key=cand.get)
    got = ext[(bn, task)]
    seeds = [s for s in SEEDS if s in mine and s in got]
    diffs = [(mine[s] - got[s]) if hib else (got[s] - mine[s]) for s in seeds]
    if len(seeds) < 2:
        groups["single"].append((task, diffs[0], None, None, bn))
        continue
    m, h = A.ci(diffs)[1], A.ci(diffs)[3]
    g = "win" if m - h > 0 else "loss" if m + h < 0 else ("up" if m > 0 else "down")
    groups[g].append((task, m, m - h, m + h, bn))
# 표 S6 은 원고(영어)에 그대로 붙여 넣으므로 라벨도 영어여야 한다. 한국어로 두면
# kotex 없이 조판이 깨지고, 12-21 판에서 손으로 번역하던 것을 되풀이하게 된다.
TITLE = {"win": r"Significant advantage (CI excludes zero)",
         "loss": r"Significant disadvantage (CI excludes zero)",
         "up": r"Mean improved, CI includes zero",
         "down": r"Mean lower, CI includes zero",
         "single": r"Single-seed comparison"}
for g in ("win", "loss", "up", "down", "single"):
    if not groups[g]:
        continue
    print(rf"    \multicolumn{{3}}{{l}}{{\textit{{{TITLE[g]}}}}} \\")
    for task, m, lo, hi, bn in sorted(groups[g], key=lambda r: r[1], reverse=True):
        rng = "---" if lo is None else (rf"$[{lo:+.4f},\ {hi:+.4f}]$" if g in ("win", "loss")
                                       else "includes 0")
        print(rf"    \quad {SHOW[task]:<20} & ${m:+.4f}$ & {rng} \\")
    if g != "single":
        print(r"    \addlinespace")

# ── 머리글 단락 ─────────────────────────────────────────────────────────────
print()
print(r"% ---------- 보조 충실도 지표 단락 ----------")
sep = {}
for task in SHOW:
    folder = "d_base" if task == "Crispr" else "b62"
    vals = []
    for s in seeds_for(task):
        p = ROOT / folder / task / "cf_rationale" / f"seed_{s}" / "test" / "faithfulness.json"
        if p.exists():
            v = json.loads(p.read_text()).get("top_minus_random_mean")
            if isinstance(v, (int, float)) and not math.isnan(v):
                vals.append(v)
    if len(vals) >= 2:
        m, h = ci(vals)
        sep[task] = (len(vals), m, m - h)
pos = [t for t, (n, m, lo) in sep.items() if lo > 0]
print(f"  17과제 중 CI 하한이 0 초과: {len(pos)}개 / 집계된 과제 {len(sep)}개")
print("  해당 과제: " + ", ".join(SHOW[t] for t in pos))
print("  구분 안 됨: " + ", ".join(SHOW[t] for t in sep if t not in pos))
for t in ("IEDB",):
    if t in sep:
        print(f"  {SHOW[t]} 평균 차이 {sep[t][1]:+.4f} (시드 {sep[t][0]}개)")
for t, (n, m, lo) in sep.items():
    if n < 3:
        print(f"  * 시드 {n}개뿐: {SHOW[t]}")

print()
print(r"% ---------- 문헌 격차 단락 ----------")
LIT = {"Betalactamase": (0.8010, 0.8740), "Stability": (0.7710, 0.7670),
       "fluorescence": (0.6890, 0.6800), "Solubility": (0.8309, 0.7886),
       "subcellular": (0.6569, 0.8085), "BinarySubcellular": (0.9328, 0.9695),
       "PPIAffinity": (0.2920, 0.2280), "YeastPPI": (0.6015, 0.6974),
       "HumanPPI": (0.7779, 0.9596), "IEDB": (0.7810, 0.5979),
       "PDB": (0.7962, 0.7446), "liberis": (0.9976, 0.9675),
       "chen": (0.1760, 0.1860), "Crispr": (0.1150, 0.0745)}
for i, name in ((0, "BiG-Net"), (1, "DeepProtein")):
    worse = []
    for task, pair in LIT.items():
        key, hib = A.TASKS[task]
        mo = A.ci([ours[task][s] for s in sorted(ours[task])])[1]
        lit = pair[i]
        if (mo < lit) if hib else (mo > lit):
            d = (mo - lit) if hib else (mo - lit)
            worse.append(f"{SHOW[task]}({d:+.4f})")
    print(f"  {name} 보고값보다 낮은 과제: " + ", ".join(worse))
