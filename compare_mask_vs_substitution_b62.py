#!/usr/bin/env python3
"""교란 방식 비교 — BLOSUM62 재실행 기준 (2026-12-21)

3.1절 주장("선택 잔기를 지우거나 마스크하면 분포를 벗어나므로 치환한다")을 검증한다.
같은 체크포인트·같은 선택 위치에서 교란 방식만 바꿔 10% 비율의 성능 하락을 비교한다.

  치환  : dl_b16sw2|d_base/*/test/mask_performance_curve.json (ratio 0.10)
  마스크: mask_abl/*/{ds}/seed_*/condition_metrics.csv (evaluate_masking.py)

실행: python compare_mask_vs_substitution.py
"""
import json, math, os
import numpy as np
import pandas as pd

# 2026-12-30: 과제별 시드 수가 다르다 (아래 SEEDS_BY_TASK). ci() 는 자유도를
# 표본에서 가져오므로 세 시드용 임계값이 조용히 쓰이는 일이 없다.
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
    """우리 방식: ratio 0.10 의 macro PR 하락."""
    p = f"{RUNS[ds]}/{ds}/cf_rationale/seed_{sd}/test/mask_performance_curve.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    row = d["curve"]["0.10"]
    return {m: row[m]["macro_pr_drop_from_base"] for m in ("top", "random", "bottom")}


def masked(ds, sd):
    """마스크 토큰: 같은 10% 의 macro AP 하락."""
    p = f"b62_mask/{ds}_s{sd}/{ds}/seed_{sd}/condition_metrics.csv"
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    g = d.groupby("condition")["drop_macro_average_precision"].mean()
    return {"top": g.get("Targeted"), "random": g.get("Random"), "bottom": g.get("Bottom")}


print(f"\n{'':10}{'교란 방식':<12}{'top 하락':>12}{'random':>11}{'bottom':>11}{'top−random':>14}")
print("-" * 72)
summary = {}
for ds in RUNS:
    for label, fn in (("치환(우리)", subst), ("마스크토큰", masked)):
        rows = [fn(ds, sd) for sd in SEEDS_BY_TASK[ds]]
        rows = [r for r in rows if r]
        if not rows:
            print(f"{ds:<10}{label:<12}{'(없음)':>12}")
            continue
        t, tc = ci([r["top"] for r in rows])
        r_, rc = ci([r["random"] for r in rows])
        b, bc = ci([r["bottom"] for r in rows])
        sep = [r["top"] - r["random"] for r in rows]
        s, sc = ci(sep)
        summary[(ds, label)] = (s, sc)
        print(f"{ds:<10}{label:<12}{t:>12.4f}{r_:>11.4f}{b:>11.4f}{s:>9.4f}±{sc:<.4f}")
    key_s, key_m = (ds, "치환(우리)"), (ds, "마스크토큰")
    if key_s in summary and key_m in summary:
        a, b = summary[key_s][0], summary[key_m][0]
        ratio = a / b if b not in (0, None) and abs(b) > 1e-12 else float("inf")
        verdict = ("치환이 더 잘 구분" if ratio > 1.15 else
                   "마스크가 더 잘 구분" if ratio < 0.87 else "사실상 동등")
        print(f"{'':10}{'→ 격차비 치환/마스크 = ' + f'{ratio:.2f}':<40}{verdict}")
    print()

print("판정 — 격차비가 1보다 충분히 크면 3.1절의 치환 설계 주장이 성능 축에서도 지지된다.")
print("       1 근처면 치환의 이점은 '분포 내 해석 가능성'으로만 주장해야 한다.")
