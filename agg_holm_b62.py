#!/usr/bin/env python3
"""4.1절·5절·표 3 의 비교에 Holm-Bonferroni 보정을 적용한다 (2026-12-22, 검토 의견 5).

보정 없는 판정은 agg_paper_numbers_b62.py / make_tab_ablation_b62.py 와 **같은 통계**를
쓴다. 거기서 쓰는 95% CI 가 0 을 걸치는지 여부는 같은 t 통계량의 양측 p < 0.05 와
정확히 같은 판정이므로, 이 스크립트는 그 등가성을 먼저 확인(assert)한 뒤 p 값에
Holm 을 적용한다.

보정 단위(가족):
  - 대조군 1종 대비 과제들  (DPLM-150M / ESM-2 150M / ESM-C 300M)
  - 과제별 최고 대조군 대비 과제들
  - 표 3 의 손실항 제거 비교 16 개
각 가족 안에서만 보정한다. 가족을 하나로 합치면 같은 측정값이 여러 번 들어가
보정이 지나치게 보수적이 된다.

17개 과제 비교는 시드 3개(자유도 2), 표 3 은 시드 5개(자유도 4, 2026-12-29 추가)다.
어느 쪽이든 검정력이 낮아 보정 후 판정은 본문의 보정 없는 CI 를 대체하지 않고
함께 보고한다.

    python3 agg_holm_b62.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import agg_backbone_compare as A

A.TASK_DIR = {k: ("d_base" if k == "Crispr" else "b62") for k in A.TASK_DIR}
# 가족 1-4(성능 비교)에서 SAbDab-Liberis 를 뺀다. 가족 5(표 3)는 지역 TASKS 를
# 쓰므로 영향받지 않으며, 그 과제는 절제 분석에 그대로 남는다.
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


# ---------------------------------------------------------------- 통계 ----
def betacf(a: float, b: float, x: float) -> float:
    """정규화 불완전 베타 함수의 연분수 (Numerical Recipes)."""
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
    """자유도 df 인 t 통계량의 양측 p 값."""
    if df <= 0 or not math.isfinite(t):
        return float("nan")
    return betainc(df / 2.0, 0.5, df / (df + t * t))


# 자유도 2 는 닫힌 형태 p = 1 - |t|/sqrt(2+t^2) 가 있다. 구현을 이것으로 검증한다.
for _t in (0.0, 0.3, 1.0, 4.3027, 12.0, 500.0):
    _closed = 1.0 - abs(_t) / math.sqrt(2.0 + _t * _t)
    assert abs(p_two_sided(_t, 2) - _closed) < 1e-12, (_t, p_two_sided(_t, 2), _closed)
# 자유도 2 의 양측 5% 임계값은 본문이 쓰는 4.3027 이다.
assert abs(p_two_sided(4.3027, 2) - 0.05) < 1e-5
# 표 3 은 시드 5개이므로 자유도 4, 임계값 2.7764 를 쓴다.
assert abs(p_two_sided(2.7764, 4) - 0.05) < 1e-5


def paired_p(diffs: list[float]) -> tuple[int, float, float, float]:
    """(n, 평균차, 95% CI 반폭, p). 부호는 + 가 우리 모델 우위."""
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
    """[(이름, 평균차, p)] -> p 오름차순으로 Holm 적용, 기각 여부를 덧붙인다."""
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
    print(f"\n{title}   비교 {m}개")
    print(f"  보정 전   {raw_b}/{m - raw_b - raw_w}/{raw_w}")
    print(f"  Holm 후   {len(hb)}/{m - len(hb) - len(hw_)}/{len(hw_)}")
    if hb:
        print(f"      우위: {', '.join(hb)}")
    if hw_:
        print(f"      열위: {', '.join(hw_)}")
    print("      p 작은 순: " + ", ".join(
        f"{n} {p:.4f}{'*' if r else ''}" for n, _, p, r in res[:6]))


def main() -> None:
    ours, ext = A.load_ours(), A.load_external()
    print("=" * 78)
    print("Holm-Bonferroni 보정 (alpha = 0.05), b62 실행 기준")
    print("형식: 유의 우위 / 구분 불가 / 유의 열위")
    print("=" * 78)

    # ---- 가족 1-3: 대조군 1종 대비 -------------------------------------
    for backbone in A.BACKBONES:
        items = []
        for task, (_, hib) in A.TASKS.items():
            mine, got = ours.get(task, {}), ext.get((backbone, task), {})
            diffs = [(mine[s] - got[s]) if hib else (got[s] - mine[s])
                     for s in SEEDS if s in mine and s in got]
            if len(diffs) < 2:
                continue
            n, mean, hw, p = paired_p(diffs)
            # CI 판정과 p 판정이 같은지 확인한다 (같은 t 통계량)
            assert (p <= ALPHA) == (mean - hw > 0 or mean + hw < 0), (task, backbone, p, mean, hw)
            items.append((SHOW[task], mean, p))
        report(f"vs {backbone}", items)

    # ---- 가족 4: 과제별 최고 대조군 대비 --------------------------------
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
    report("vs 과제별 최고 대조군", items)

    # ---- 가족 5: 표 3 의 손실항 제거 16 개 ------------------------------
    # 이 가족만 시드 5개다 (2026-12-29, 검토 2차 의견 2번). 위의 17개 과제 가족은
    # 대조군 값이 고정된 CSV 로 와서 시드 45/46 의 짝이 없으므로 3개로 남는다.
    # "no BLOSUM" 열도 reported run (d_base / dl_b16sw2) 이 아니라 b62_noblosum/
    # 에서 온다. 두 열의 치환 분포는 수학적으로 같지만 코드 버전이 달랐다.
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
            raise SystemExit(f"없는 파일: {p}")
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

    # 각 런이 실제로 해당 arm 으로 학습됐는지 run_config 로 확인한다.
    # blosum_source 는 --blosum-source 인자 기록이라 --blosum-weight 0 에서도
    # "blosum62" 로 찍힌다. arm 을 가르는 것은 가중치다.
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
    report(f"표 3 손실항 제거 (시드 {len(SEEDS5)}개, 자유도 {DF5})", items)

    print("\n" + "=" * 78)
    print("주의: 17개 과제 비교는 시드 3개(자유도 2), 표 3 은 시드 5개(자유도 4)다.")
    print("      어느 쪽이든 검정력이 낮아 '차이 없음'은 동등성의 근거가 못 된다.")


if __name__ == "__main__":
    main()
