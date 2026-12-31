#!/usr/bin/env python3
"""논문 4.1절·5절(Discussion)에 인쇄되는 모든 수치를 b62 실행으로 다시 계산한다 (2026-12-21).

agg_backbone_compare.py 의 적재·CI 로직을 그대로 재사용하고 우리 쪽 실행 폴더만
b62/ 로 바꾼다. CRISPR-Leenay 는 가이드 DNA 라 BLOSUM 항이 처음부터 꺼져 있어
재실행 대상이 아니므로 보고된 d_base 값을 그대로 쓴다.

    python3 agg_paper_numbers_b62.py
"""
from __future__ import annotations

import statistics

import agg_backbone_compare as A

# 우리 쪽만 b62 로 교체. Crispr 는 재실행 대상이 아니다.
A.TASK_DIR = {k: ("d_base" if k == "Crispr" else "b62") for k in A.TASK_DIR}
# 성능 비교에서 SAbDab-Liberis 를 뺀다 (A.PERF_EXCLUDE 의 주석 참고). 이 스크립트는
# 4.1절과 Discussion 의 성능 수치만 만들므로 여기서 걸러도 다른 분석에 영향이 없다.
# 표 2 에는 행을 그대로 싣되 통계에서만 빼므로, 거르기 전의 사본을 남겨 둔다.
ALL_TASKS = dict(A.TASKS)
A.TASKS = {k: v for k, v in A.TASKS.items() if k not in A.PERF_EXCLUDE}

# 표 2 의 문헌 보고값 (변하지 않는다). None = 미보고/비교 불가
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
# 출력 정의·평가 단위가 달라 문헌과 직접 비교하지 않는 과제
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
ORDER_DISPLAY = list(SHOW)                 # 표 2 에 인쇄하는 순서 (제외 과제 포함)
ORDER = [t for t in SHOW if t not in A.PERF_EXCLUDE]   # 모든 통계가 도는 순서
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

    # ── 표 2 ────────────────────────────────────────────────────────────────
    print("=" * 112)
    print("[표 2] b62 기준 — 굵게 표시할 칸은 *")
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
                              else "[성능 비교에서 제외 — 포화]"))
    print(f"\n우리 모델이 전체(문헌 포함) 1위인 과제 {len(bold_ours)}개: "
          + ", ".join(SHOW[t] for t in bold_ours))

    # ── 평균 1위 집계 ────────────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("[4.1절] 평균 1위 집계")
    for label, group in (("동일 규모 3종 (CoRaPLM/DPLM/ESM-2)", ["CoRaPLM", "DPLM-150M", "ESM-2 150M"]),
                         ("평가 4종 (ESM-C 포함)", ["CoRaPLM", *BACKBONES])):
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

    # ── 짝지은 95% CI ────────────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("[4.1절] 짝지은 95% CI (우위 / 구분 불가 / 열위)")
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
        print(f"  vs {b:<12} {len(tal['O'])}/{len(tal['~'])}/{len(tal['X'])}  (과제 {n}개)")
        for k, name in (("O", "우위"), ("X", "열위")):
            if tal[k]:
                print(f"      {name}: " + ", ".join(SHOW[t] for t in tal[k]))

    # 과제별 최고 대조군 대비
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
    print(f"  vs 과제별 최고 대조군  {len(tal['O'])}/{len(tal['~'])}/{len(tal['X'])}  (과제 {n}개)")
    for k, name in (("O", "우위"), ("X", "열위")):
        if tal[k]:
            print(f"      {name}: " + ", ".join(SHOW[t] for t in tal[k]))
    if skipped:
        print(f"      제외(시드 1개): " + ", ".join(SHOW[t] for t in skipped))

    # 평균은 좋아졌지만 CI 가 0 을 걸치는 과제
    gained = []
    for task in tal["~"]:
        _, hib = A.TASKS[task]
        cand = {b: mean_ext[(b, task)] for b in BACKBONES if (b, task) in mean_ext}
        bn = (max if hib else min)(cand, key=cand.get)
        if better(mean_ours[task], cand[bn], hib):
            gained.append(task)
    print("      평균은 우위지만 CI 가 0 포함: " + ", ".join(SHOW[t] for t in gained))

    # ── 5절 Discussion ──────────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("[5절] 평균 우위 과제 수와 상대개선 중앙값")
    for b in BACKBONES:
        wins, rels = [], []
        for task in ORDER:
            _, hib = A.TASKS[task]
            mine, got = ours.get(task, {}), ext.get((b, task), {})
            if not mine or not got:
                continue
            if b == "ESM-C 300M" and len(got) < 3:
                continue              # 시드 1개 과제는 제외 (HumanPPI·IEDB)
            mo, me = mean_ours[task], mean_ext[(b, task)]
            if better(mo, me, hib):
                wins.append(task)
            rels.append(((mo - me) / me if hib else (me - mo) / me) * 100)
        print(f"  vs {b:<12} 평균 우위 {len(wins)}/{len(rels)}  "
              f"상대개선 중앙값 {statistics.median(rels):+.1f}%")
        print(f"      우위: " + ", ".join(SHOW[t] for t in wins))

    # 과제 수는 세어서 쓴다. 14 로 박아 두었더니 SAbDab-Liberis 를 성능 비교에서
    # 뺀 뒤에도 그대로 남아 본문에 잘못된 수가 한 번 더 들어갔다 (2026-12-30).
    n_lit = sum(1 for t in ORDER if t not in LIT_EXCLUDE and LIT[t][0] is not None)
    print(f"\n[5절] 문헌 비교 (출력 정의가 같은 {n_lit}과제)")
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
            print(f"  {who:<11} vs {name:<12} 평균 우위 {len(wins)}/{len(rels)}  "
                  f"중앙값 {statistics.median(rels):+.1f}%")
            if who == "CoRaPLM":
                print(f"      {name} 쪽이 우위: " + ", ".join(SHOW[t] for t in loses))

    print("\n[5절] 개별 수치")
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
